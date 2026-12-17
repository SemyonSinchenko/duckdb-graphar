#include "usage_analytics/system_info.h"

namespace analytics::usage_analytics {

// Built without DUCKDB_GRAPHAR_SYSTEM_INFO: usage events carry no system information.
void AddSystemInfo(boost::json::object& /*payload*/) {}

}  // namespace analytics::usage_analytics
