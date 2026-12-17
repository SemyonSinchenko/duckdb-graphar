// GraphAr v2 POC functions for DuckDB.
//
//   COPY (SELECT id, name FROM ...) TO '/data/g' (FORMAT graphar_v2, VERTEX_TYPE 'person');
//   COPY (SELECT src_id, dst_id, since FROM ...) TO '/data/g'
//        (FORMAT graphar_v2, SRC 'person', EDGE 'knows', DST 'person');
//   SELECT * FROM graphar_v2_vertices('/data/g', 'person', snapshot := 3);
//   SELECT * FROM graphar_v2_edges('/data/g', 'person', 'knows', 'person');
//   SELECT * FROM graphar_v2_snapshots('/data/g');
//   SELECT * FROM graphar_v2_compact('/data/g');
//
// Each COPY is one v2 commit (one new snapshot). Types are created on the fly
// from the query's columns. Reads go through libgraphar's merge-on-read.
// Happy-path only: everything is materialized in memory.

#include "v2/graphar_v2.hpp"

#include <duckdb/common/types/date.hpp>
#include <duckdb/common/types/timestamp.hpp>
#include <duckdb/function/copy_function.hpp>
#include <duckdb/function/table_function.hpp>
#include <duckdb/parser/parsed_data/copy_info.hpp>

#include <arrow/api.h>
#include <graphar/graph_info.h>
#include <graphar/types.h>
#include <graphar/v2/v2.h>

#include <filesystem>
#include <mutex>

namespace duckdb {

namespace gv2 = graphar::v2;

namespace {

// ---------------------------------------------------------------------------
// type conversion
// ---------------------------------------------------------------------------

std::shared_ptr<graphar::DataType> DuckToGarType(const LogicalType& t) {
    switch (t.id()) {
    case LogicalTypeId::BOOLEAN:
        return graphar::boolean();
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
        return graphar::int32();
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::HUGEINT:
        return graphar::int64();
    case LogicalTypeId::FLOAT:
        return graphar::float32();
    case LogicalTypeId::DOUBLE:
    case LogicalTypeId::DECIMAL:
        return graphar::float64();
    case LogicalTypeId::DATE:
        return graphar::date();
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_NS:
        return graphar::timestamp();
    default:
        return graphar::string();
    }
}

LogicalType ArrowToDuckType(const arrow::DataType& t) {
    switch (t.id()) {
    case arrow::Type::BOOL:
        return LogicalType::BOOLEAN;
    case arrow::Type::INT32:
        return LogicalType::INTEGER;
    case arrow::Type::INT64:
        return LogicalType::BIGINT;
    case arrow::Type::FLOAT:
        return LogicalType::FLOAT;
    case arrow::Type::DOUBLE:
        return LogicalType::DOUBLE;
    case arrow::Type::DATE32:
        return LogicalType::DATE;
    case arrow::Type::TIMESTAMP:
        return LogicalType::TIMESTAMP;
    default:
        return LogicalType::VARCHAR;
    }
}

// One arrow builder per DuckDB column.
struct ColumnBuilder {
    LogicalType type;
    std::shared_ptr<arrow::DataType> arrow_type;
    std::unique_ptr<arrow::ArrayBuilder> builder;

    explicit ColumnBuilder(const LogicalType& t) : type(t) {
        auto gt = DuckToGarType(t);
        arrow_type = graphar::DataType::DataTypeToArrowDataType(gt);
        auto st = arrow::MakeBuilder(arrow::default_memory_pool(), arrow_type, &builder);
        if (!st.ok()) {
            throw IOException("graphar_v2: %s", st.ToString());
        }
    }

    void Append(const Value& v) {
        arrow::Status st;
        if (v.IsNull()) {
            st = builder->AppendNull();
        } else {
            switch (arrow_type->id()) {
            case arrow::Type::BOOL:
                st = static_cast<arrow::BooleanBuilder&>(*builder).Append(v.GetValue<bool>());
                break;
            case arrow::Type::INT32:
                st = static_cast<arrow::Int32Builder&>(*builder).Append(v.DefaultCastAs(LogicalType::INTEGER).GetValue<int32_t>());
                break;
            case arrow::Type::INT64:
                st = static_cast<arrow::Int64Builder&>(*builder).Append(v.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>());
                break;
            case arrow::Type::FLOAT:
                st = static_cast<arrow::FloatBuilder&>(*builder).Append(v.GetValue<float>());
                break;
            case arrow::Type::DOUBLE:
                st = static_cast<arrow::DoubleBuilder&>(*builder).Append(v.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>());
                break;
            case arrow::Type::DATE32:
                st = static_cast<arrow::Date32Builder&>(*builder).Append(v.GetValue<date_t>().days);
                break;
            case arrow::Type::TIMESTAMP: {
                auto ts = v.DefaultCastAs(LogicalType::TIMESTAMP).GetValue<timestamp_t>();
                st = static_cast<arrow::TimestampBuilder&>(*builder).Append(Timestamp::GetEpochMs(ts));
                break;
            }
            case arrow::Type::LARGE_STRING:
                st = static_cast<arrow::LargeStringBuilder&>(*builder).Append(v.ToString());
                break;
            default:
                st = static_cast<arrow::StringBuilder&>(*builder).Append(v.ToString());
                break;
            }
        }
        if (!st.ok()) {
            throw IOException("graphar_v2: %s", st.ToString());
        }
    }
};

Value ArrowCell(const arrow::Array& a, int64_t i) {
    if (a.IsNull(i)) {
        return Value(ArrowToDuckType(*a.type()));
    }
    switch (a.type_id()) {
    case arrow::Type::BOOL:
        return Value::BOOLEAN(static_cast<const arrow::BooleanArray&>(a).Value(i));
    case arrow::Type::INT32:
        return Value::INTEGER(static_cast<const arrow::Int32Array&>(a).Value(i));
    case arrow::Type::INT64:
        return Value::BIGINT(static_cast<const arrow::Int64Array&>(a).Value(i));
    case arrow::Type::FLOAT:
        return Value::FLOAT(static_cast<const arrow::FloatArray&>(a).Value(i));
    case arrow::Type::DOUBLE:
        return Value::DOUBLE(static_cast<const arrow::DoubleArray&>(a).Value(i));
    case arrow::Type::DATE32:
        return Value::DATE(date_t(static_cast<const arrow::Date32Array&>(a).Value(i)));
    case arrow::Type::TIMESTAMP: {
        auto& ta = static_cast<const arrow::TimestampArray&>(a);
        auto unit = static_cast<const arrow::TimestampType&>(*a.type()).unit();
        int64_t v = ta.Value(i);
        int64_t ms = unit == arrow::TimeUnit::SECOND  ? v * 1000
                     : unit == arrow::TimeUnit::MILLI ? v
                     : unit == arrow::TimeUnit::MICRO ? v / 1000
                                                      : v / 1000000;
        return Value::TIMESTAMP(Timestamp::FromEpochMs(ms));
    }
    case arrow::Type::STRING:
        return Value(static_cast<const arrow::StringArray&>(a).GetString(i));
    case arrow::Type::LARGE_STRING:
        return Value(static_cast<const arrow::LargeStringArray&>(a).GetString(i));
    default: {
        auto s = a.GetScalar(i);
        return s.ok() ? Value((*s)->ToString()) : Value();
    }
    }
}

std::string OptString(const CopyInfo& info, const std::string& name, const std::string& def = "") {
    for (auto& [k, v] : info.options) {
        if (StringUtil::Lower(k.GetIdentifierName()) == name && !v.empty()) {
            return v[0].ToString();
        }
    }
    return def;
}

std::string PrimaryKeyOf(const graphar::VertexInfo& vi) {
    std::string first;
    for (auto& pg : vi.GetPropertyGroups()) {
        for (auto& p : pg->GetProperties()) {
            if (p.is_primary) {
                return p.name;
            }
            if (first.empty()) {
                first = p.name;
            }
        }
    }
    return first;
}

std::shared_ptr<gv2::Dataset> OpenDataset(const std::string& path) {
    try {
        return gv2::Dataset::Open(path);
    } catch (std::exception& e) {
        throw IOException("graphar_v2: cannot open dataset '%s': %s", path, e.what());
    }
}

// ---------------------------------------------------------------------------
// COPY TO ... (FORMAT graphar_v2)
// ---------------------------------------------------------------------------

struct V2CopyBindData : public TableFunctionData {
    std::vector<std::string> names;
    vector<LogicalType> types;
    std::string vertex_type, primary_key, src, edge, dst;
    int64_t chunk_size = 0;
};

struct V2CopyGlobal : public GlobalFunctionData {
    std::mutex lock;
    std::string path;
    std::vector<ColumnBuilder> columns;
    int64_t rows = 0;
};

struct V2CopyLocal : public LocalFunctionData {};

void V2CopyOptions(ClientContext&, CopyOptionsInput& input) {
    for (auto name : {"vertex_type", "primary_key", "src", "edge", "dst"}) {
        input.options[name] = CopyOption(LogicalType::VARCHAR, CopyOptionMode::WRITE_ONLY);
    }
    input.options["chunk_size"] = CopyOption(LogicalType::BIGINT, CopyOptionMode::WRITE_ONLY);
}

unique_ptr<FunctionData> V2CopyBind(ClientContext&, CopyFunctionBindInput& input, const vector<Identifier>& names,
                                    const vector<LogicalType>& types) {
    auto bd = make_uniq<V2CopyBindData>();
    for (auto& n : names) {
        bd->names.push_back(n.GetIdentifierName());
    }
    bd->types = types;
    bd->vertex_type = OptString(input.info, "vertex_type");
    bd->primary_key = OptString(input.info, "primary_key");
    bd->src = OptString(input.info, "src");
    bd->edge = OptString(input.info, "edge");
    bd->dst = OptString(input.info, "dst");
    auto cs = OptString(input.info, "chunk_size");
    bd->chunk_size = cs.empty() ? 0 : std::stoll(cs);
    bool is_vertex = !bd->vertex_type.empty();
    bool is_edge = !bd->edge.empty();
    if (is_vertex == is_edge) {
        throw BinderException("graphar_v2: specify either VERTEX_TYPE or SRC/EDGE/DST");
    }
    if (is_edge && (bd->src.empty() || bd->dst.empty() || names.size() < 2)) {
        throw BinderException("graphar_v2: edges need SRC, EDGE, DST and at least two columns (src key, dst key)");
    }
    return std::move(bd);
}

unique_ptr<GlobalFunctionData> V2CopyInitGlobal(ClientContext&, FunctionData& bind_data, const string& file_path) {
    auto& bd = bind_data.Cast<V2CopyBindData>();
    auto g = make_uniq<V2CopyGlobal>();
    g->path = file_path;
    for (auto& t : bd.types) {
        g->columns.emplace_back(t);
    }
    return std::move(g);
}

unique_ptr<LocalFunctionData> V2CopyInitLocal(ExecutionContext&, FunctionData&) { return make_uniq<V2CopyLocal>(); }

void V2CopySink(ExecutionContext&, FunctionData&, GlobalFunctionData& gstate, LocalFunctionData&, DataChunk& input) {
    auto& g = gstate.Cast<V2CopyGlobal>();
    std::lock_guard<std::mutex> guard(g.lock);
    for (idx_t c = 0; c < input.ColumnCount(); c++) {
        for (idx_t r = 0; r < input.size(); r++) {
            g.columns[c].Append(input.data[c].GetValue(r));
        }
    }
    g.rows += input.size();
}

void V2CopyCombine(ExecutionContext&, FunctionData&, GlobalFunctionData&, LocalFunctionData&) {}

void V2CopyFinalize(ClientContext&, FunctionData& bind_data, GlobalFunctionData& gstate) {
    auto& bd = bind_data.Cast<V2CopyBindData>();
    auto& g = gstate.Cast<V2CopyGlobal>();
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> arrays;
    for (size_t i = 0; i < g.columns.size(); i++) {
        std::shared_ptr<arrow::Array> arr;
        auto st = g.columns[i].builder->Finish(&arr);
        if (!st.ok()) {
            throw IOException("graphar_v2: %s", st.ToString());
        }
        fields.push_back(arrow::field(bd.names[i], g.columns[i].arrow_type));
        arrays.push_back(arr);
    }
    auto table = arrow::Table::Make(arrow::schema(fields), arrays);

    try {
        std::filesystem::path root(g.path);
        auto ds = gv2::Dataset::OpenOrCreate(root.string(), root.filename().string());
        auto txn = ds->Begin();
        auto& st = txn->state();
        if (!bd.vertex_type.empty()) {
            if (!st.info->GetVertexInfo(bd.vertex_type)) {
                std::string pk = bd.primary_key.empty() ? bd.names[0] : bd.primary_key;
                std::vector<graphar::Property> props;
                for (size_t i = 0; i < bd.names.size(); i++) {
                    bool is_pk = bd.names[i] == pk;
                    props.emplace_back(bd.names[i], DuckToGarType(bd.types[i]), is_pk, !is_pk);
                }
                txn->CreateVertexType(bd.vertex_type, props, bd.chunk_size > 0 ? bd.chunk_size : 1024);
            }
            txn->AppendVertices(bd.vertex_type, table);
        } else {
            auto key = gv2::EdgeKey(bd.src, bd.edge, bd.dst);
            if (!st.edges.count(key)) {
                std::vector<graphar::Property> props;
                for (size_t i = 2; i < bd.names.size(); i++) {
                    props.emplace_back(bd.names[i], DuckToGarType(bd.types[i]), false, true);
                }
                txn->CreateEdgeType(bd.src, bd.edge, bd.dst, props, bd.chunk_size > 0 ? bd.chunk_size : 4096);
            }
            txn->AppendEdgesByKey(key, table);
        }
        txn->Commit("append", "duckdb");
    } catch (std::exception& e) {
        throw IOException("graphar_v2 COPY failed: %s", e.what());
    }
}

// ---------------------------------------------------------------------------
// table functions over a materialized arrow table
// ---------------------------------------------------------------------------

struct V2TableBindData : public TableFunctionData {
    std::shared_ptr<arrow::Table> table;  // combined chunks
};

struct V2TableState : public GlobalTableFunctionState {
    int64_t offset = 0;
};

unique_ptr<GlobalTableFunctionState> V2TableInit(ClientContext&, TableFunctionInitInput&) {
    return make_uniq<V2TableState>();
}

void V2TableScan(ClientContext&, TableFunctionInput& input, DataChunk& output) {
    auto& bd = input.bind_data->Cast<V2TableBindData>();
    auto& state = input.global_state->Cast<V2TableState>();
    auto n = bd.table->num_rows();
    if (state.offset >= n) {
        return;
    }
    auto count = std::min<int64_t>(STANDARD_VECTOR_SIZE, n - state.offset);
    for (int c = 0; c < bd.table->num_columns(); c++) {
        auto& arr = *bd.table->column(c)->chunk(0);
        for (int64_t r = 0; r < count; r++) {
            output.data[c].SetValue(r, ArrowCell(arr, state.offset + r));
        }
    }
    output.SetChildCardinality(count);
    state.offset += count;
}

unique_ptr<FunctionData> FinishTableBind(std::shared_ptr<arrow::Table> table, vector<LogicalType>& types,
                                         vector<Identifier>& names) {
    auto combined = table->CombineChunks();
    if (!combined.ok()) {
        throw IOException("graphar_v2: %s", combined.status().ToString());
    }
    table = *combined;
    // CombineChunks keeps zero chunks for empty columns; make every column have exactly one chunk.
    std::vector<std::shared_ptr<arrow::ChunkedArray>> cols;
    for (int c = 0; c < table->num_columns(); c++) {
        auto col = table->column(c);
        if (col->num_chunks() == 0) {
            auto empty = arrow::MakeEmptyArray(col->type());
            col = std::make_shared<arrow::ChunkedArray>(arrow::ArrayVector{*empty});
        }
        cols.push_back(col);
    }
    table = arrow::Table::Make(table->schema(), cols, table->num_rows());
    for (auto& f : table->schema()->fields()) {
        names.emplace_back(f->name());
        types.push_back(ArrowToDuckType(*f->type()));
    }
    auto bd = make_uniq<V2TableBindData>();
    bd->table = table;
    return std::move(bd);
}

int64_t SnapshotParam(TableFunctionBindInput& input) {
    for (auto& [k, v] : input.named_parameters) {
        if (StringUtil::Lower(k.GetIdentifierName()) == "snapshot" && !v.IsNull()) {
            return v.GetValue<int64_t>();
        }
    }
    return -1;
}

std::shared_ptr<const gv2::Snapshot> LoadSnapshot(gv2::Dataset& ds, int64_t id) {
    try {
        return ds.Load(id);
    } catch (std::exception& e) {
        throw IOException("graphar_v2: cannot load snapshot %lld: %s", (long long)id, e.what());
    }
}

unique_ptr<FunctionData> VerticesBind(ClientContext&, TableFunctionBindInput& input, vector<LogicalType>& types,
                                      vector<Identifier>& names) {
    auto path = input.inputs[0].ToString();
    auto type = input.inputs[1].ToString();
    auto ds = OpenDataset(path);
    auto snap = LoadSnapshot(*ds, SnapshotParam(input));
    if (!snap->info->GetVertexInfo(type)) {
        throw BinderException("graphar_v2: no vertex type '%s' in snapshot %lld", type, (long long)snap->id);
    }
    return FinishTableBind(gv2::ReadVertices(*ds, *snap, type), types, names);
}

unique_ptr<FunctionData> EdgesBind(ClientContext&, TableFunctionBindInput& input, vector<LogicalType>& types,
                                   vector<Identifier>& names) {
    auto path = input.inputs[0].ToString();
    auto src = input.inputs[1].ToString();
    auto edge = input.inputs[2].ToString();
    auto dst = input.inputs[3].ToString();
    auto ds = OpenDataset(path);
    auto snap = LoadSnapshot(*ds, SnapshotParam(input));
    auto key = gv2::EdgeKey(src, edge, dst);
    if (!snap->edges.count(key)) {
        throw BinderException("graphar_v2: no edge type '%s' in snapshot %lld", key, (long long)snap->id);
    }
    auto edges = gv2::ReadEdges(*ds, *snap, key);
    // Resolve internal ids to primary keys of the endpoint types.
    auto key_column = [&](const std::string& vtype, const std::string& idcol) {
        auto vi = snap->GetVertexInfo(vtype);
        auto pk = PrimaryKeyOf(*vi);
        auto all = gv2::ReadVertices(*ds, *snap, vtype, /*include_deleted=*/true);
        auto pkcol = all->GetColumnByName(pk);
        auto ids = edges->GetColumnByName(idcol);
        auto pkarr = *arrow::Concatenate(pkcol->chunks());
        auto idarr = *arrow::Concatenate(ids->chunks());
        auto& id64 = static_cast<const arrow::Int64Array&>(*idarr);
        std::unique_ptr<arrow::ArrayBuilder> b;
        (void)arrow::MakeBuilder(arrow::default_memory_pool(), pkarr->type(), &b);
        for (int64_t i = 0; i < id64.length(); i++) {
            (void)b->AppendArraySlice(*pkarr->data(), id64.Value(i), 1);
        }
        std::shared_ptr<arrow::Array> out;
        (void)b->Finish(&out);
        return std::make_pair(pk, out);
    };
    auto [spk, scol] = key_column(src, gv2::kSrcCol);
    auto [dpk, dcol] = key_column(dst, gv2::kDstCol);
    std::vector<std::shared_ptr<arrow::Field>> fields{arrow::field("src_" + spk, scol->type()),
                                                      arrow::field("dst_" + dpk, dcol->type())};
    std::vector<std::shared_ptr<arrow::ChunkedArray>> cols{std::make_shared<arrow::ChunkedArray>(scol),
                                                           std::make_shared<arrow::ChunkedArray>(dcol)};
    for (int c = 0; c < edges->num_columns(); c++) {
        fields.push_back(edges->schema()->field(c));
        cols.push_back(edges->column(c));
    }
    auto table = arrow::Table::Make(arrow::schema(fields), cols, edges->num_rows());
    return FinishTableBind(table, types, names);
}

unique_ptr<FunctionData> SnapshotsBind(ClientContext&, TableFunctionBindInput& input, vector<LogicalType>& types,
                                       vector<Identifier>& names) {
    auto ds = OpenDataset(input.inputs[0].ToString());
    arrow::Int64Builder id, parent;
    arrow::TimestampBuilder ts(arrow::timestamp(arrow::TimeUnit::MILLI), arrow::default_memory_pool());
    arrow::StringBuilder op, writer, changed, counts, summary;
    for (auto& s : ds->History()) {
        (void)id.Append(s->id);
        (void)(s->parent < 0 ? parent.AppendNull() : parent.Append(s->parent));
        (void)ts.Append(s->timestamp_ms);
        (void)op.Append(s->operation);
        (void)writer.Append(s->writer);
        std::string ch;
        for (auto& c : s->changed) {
            ch += (ch.empty() ? "" : ",") + c;
        }
        if (s->schema_changed) {
            ch += (ch.empty() ? "" : ",") + std::string("<schema>");
        }
        (void)changed.Append(ch);
        std::string cnt;
        for (auto& [t, v] : s->vertices) {
            cnt += (cnt.empty() ? "" : " ") + t + "=" + std::to_string(v.LiveCount());
        }
        for (auto& [t, e] : s->edges) {
            cnt += (cnt.empty() ? "" : " ") + t + "=" + std::to_string(e.LiveCount());
        }
        (void)counts.Append(cnt);
        std::string sm;
        for (auto& [k, v] : s->summary) {
            sm += (sm.empty() ? "" : " ") + k + "=" + v;
        }
        (void)summary.Append(sm);
    }
    std::vector<std::shared_ptr<arrow::Array>> arrays(8);
    (void)id.Finish(&arrays[0]);
    (void)parent.Finish(&arrays[1]);
    (void)ts.Finish(&arrays[2]);
    (void)op.Finish(&arrays[3]);
    (void)writer.Finish(&arrays[4]);
    (void)changed.Finish(&arrays[5]);
    (void)counts.Finish(&arrays[6]);
    (void)summary.Finish(&arrays[7]);
    auto schema = arrow::schema({arrow::field("snapshot", arrow::int64()), arrow::field("parent", arrow::int64()),
                                 arrow::field("committed_at", arrow::timestamp(arrow::TimeUnit::MILLI)),
                                 arrow::field("operation", arrow::utf8()), arrow::field("writer", arrow::utf8()),
                                 arrow::field("changed_types", arrow::utf8()), arrow::field("live_counts", arrow::utf8()),
                                 arrow::field("summary", arrow::utf8())});
    return FinishTableBind(arrow::Table::Make(schema, arrays), types, names);
}

unique_ptr<FunctionData> CompactBind(ClientContext&, TableFunctionBindInput& input, vector<LogicalType>& types,
                                     vector<Identifier>& names) {
    auto ds = OpenDataset(input.inputs[0].ToString());
    int64_t before = ds->Latest();
    int64_t after;
    try {
        after = ds->Compact("duckdb");
    } catch (std::exception& e) {
        throw IOException("graphar_v2 compact failed: %s", e.what());
    }
    arrow::Int64Builder b0, b1;
    (void)b0.Append(before);
    (void)b1.Append(after);
    std::vector<std::shared_ptr<arrow::Array>> arrays(2);
    (void)b0.Finish(&arrays[0]);
    (void)b1.Finish(&arrays[1]);
    auto schema = arrow::schema({arrow::field("snapshot_before", arrow::int64()),
                                 arrow::field("snapshot_after", arrow::int64())});
    return FinishTableBind(arrow::Table::Make(schema, arrays), types, names);
}

}  // namespace

void RegisterGraphArV2(ExtensionLoader& loader) {
    CopyFunction copy("graphar_v2");
    copy.copy_options = V2CopyOptions;
    copy.copy_to_bind = V2CopyBind;
    copy.copy_to_initialize_global = V2CopyInitGlobal;
    copy.copy_to_initialize_local = V2CopyInitLocal;
    copy.copy_to_sink = V2CopySink;
    copy.copy_to_combine = V2CopyCombine;
    copy.copy_to_finalize = V2CopyFinalize;
    copy.extension = "graphar_v2";
    loader.RegisterFunction(copy);

    TableFunction vertices("graphar_v2_vertices", {LogicalType::VARCHAR, LogicalType::VARCHAR}, V2TableScan,
                           VerticesBind, V2TableInit);
    vertices.GetSignature().AddKeywordOnly("snapshot", LogicalType::BIGINT, Value::BIGINT(-1));
    loader.RegisterFunction(vertices);

    TableFunction edges("graphar_v2_edges",
                        {LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::VARCHAR},
                        V2TableScan, EdgesBind, V2TableInit);
    edges.GetSignature().AddKeywordOnly("snapshot", LogicalType::BIGINT, Value::BIGINT(-1));
    loader.RegisterFunction(edges);

    loader.RegisterFunction(
        TableFunction("graphar_v2_snapshots", {LogicalType::VARCHAR}, V2TableScan, SnapshotsBind, V2TableInit));
    loader.RegisterFunction(
        TableFunction("graphar_v2_compact", {LogicalType::VARCHAR}, V2TableScan, CompactBind, V2TableInit));
}

}  // namespace duckdb
