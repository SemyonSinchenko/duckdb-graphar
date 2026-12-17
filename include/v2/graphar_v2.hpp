#pragma once

#include <duckdb.hpp>
#include <duckdb/main/extension/extension_loader.hpp>

namespace duckdb {

// GraphAr v2 (transactional layout, POC): COPY TO ... (FORMAT graphar_v2),
// graphar_v2_vertices / graphar_v2_edges / graphar_v2_snapshots / graphar_v2_compact.
void RegisterGraphArV2(ExtensionLoader& loader);

}  // namespace duckdb
