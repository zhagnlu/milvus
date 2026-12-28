// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "VeloxExecutionBridge.h"

#include <atomic>
#include <cstdlib>
#include <cstring>

#include "MilvusTaskRunner.h"
#include "common/EasyAssert.h"
#include "velox/common/base/VeloxException.h"

namespace milvus::velox_backend {
namespace {

bool
InitVeloxSearchFlagFromEnv() {
    const char* env = std::getenv("MILVUS_ENABLE_VELOX_SEARCH");
    return env != nullptr &&
           (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 ||
            std::strcmp(env, "ON") == 0);
}

std::atomic<bool> g_velox_vector_search_enabled{InitVeloxSearchFlagFromEnv()};
std::atomic<int64_t> g_velox_executed{0};
std::atomic<int64_t> g_velox_fast_path{0};
std::atomic<int64_t> g_velox_index_only_scan{0};
std::atomic<int64_t> g_velox_pushed_index_predicates{0};
std::atomic<int64_t> g_velox_residual_predicates{0};
std::atomic<int64_t> g_velox_fallback_to_native{0};

}  // namespace

bool
IsVeloxVectorSearchEnabled() {
    return g_velox_vector_search_enabled.load(std::memory_order_relaxed);
}

void
SetVeloxVectorSearchEnabled(bool enabled) {
    g_velox_vector_search_enabled.store(enabled, std::memory_order_relaxed);
}

VeloxBridgeStats
GetVeloxBridgeStats() {
    return {
        g_velox_executed.load(std::memory_order_relaxed),
        g_velox_fast_path.load(std::memory_order_relaxed),
        g_velox_index_only_scan.load(std::memory_order_relaxed),
        g_velox_pushed_index_predicates.load(std::memory_order_relaxed),
        g_velox_residual_predicates.load(std::memory_order_relaxed),
        g_velox_fallback_to_native.load(std::memory_order_relaxed),
    };
}

void
ResetVeloxBridgeStats() {
    g_velox_executed.store(0, std::memory_order_relaxed);
    g_velox_fast_path.store(0, std::memory_order_relaxed);
    g_velox_index_only_scan.store(0, std::memory_order_relaxed);
    g_velox_pushed_index_predicates.store(0, std::memory_order_relaxed);
    g_velox_residual_predicates.store(0, std::memory_order_relaxed);
    g_velox_fallback_to_native.store(0, std::memory_order_relaxed);
}

std::optional<SearchResult>
TryExecuteVectorPlanWithVelox(const query::VectorPlanNode& node,
                              const segcore::SegmentInternalInterface* segment,
                              const SchemaPtr& read_schema,
                              const query::PlaceholderGroup* placeholder_group,
                              Timestamp query_timestamp,
                              Timestamp collection_ttl_timestamp,
                              const folly::CancellationToken& cancel_token,
                              const milvus::tracer::SpanPtr& trace_span,
                              const tracer::TraceContext* trace_ctx) {
    if (segment == nullptr || placeholder_group == nullptr ||
        placeholder_group->empty()) {
        g_velox_fallback_to_native.fetch_add(1, std::memory_order_relaxed);
        return std::nullopt;
    }

    try {
        RunVectorSearchOptions opts;
        opts.translator.enable_index_pushdown = true;
        opts.translator.use_route_a = true;
        opts.translator.enable_simd_fast_path = true;
        // Pure VectorSearch via ExecPlanNodeVisitor consumes SearchResult
        // directly; skip packing and copying an unused RowVector.
        opts.translator.emit_search_row_vector = false;
        opts.read_schema = read_schema;
        opts.trace_span = trace_span;
        opts.trace_ctx = trace_ctx;
        auto run = RunVectorSearchWithVelox(node,
                                            segment,
                                            placeholder_group,
                                            query_timestamp,
                                            collection_ttl_timestamp,
                                            cancel_token,
                                            opts);
        if (!run.has_value()) {
            g_velox_fallback_to_native.fetch_add(1, std::memory_order_relaxed);
            return std::nullopt;
        }

        g_velox_executed.fetch_add(1, std::memory_order_relaxed);
        if (run->used_fast_path) {
            g_velox_fast_path.fetch_add(1, std::memory_order_relaxed);
        }
        if (run->used_index_only_scan) {
            g_velox_index_only_scan.fetch_add(1, std::memory_order_relaxed);
        }
        g_velox_pushed_index_predicates.fetch_add(
            static_cast<int64_t>(run->pushed_index_predicates),
            std::memory_order_relaxed);
        g_velox_residual_predicates.fetch_add(
            static_cast<int64_t>(run->residual_predicates),
            std::memory_order_relaxed);

        SearchResult out = std::move(run->search_result);
        out.read_snapshot_ = std::move(run->read_snapshot);
        out.search_storage_cost_.scanned_remote_bytes = run->scanned_cold_bytes;
        out.search_storage_cost_.scanned_total_bytes = run->scanned_total_bytes;
        return out;
    } catch (const milvus::SegcoreError&) {
        // Preserve original Milvus error codes (FollyCancel, InvalidParameter,
        // S3Error, etc.) without collapsing them at the Velox boundary.
        throw;
    } catch (const facebook::velox::VeloxUserError& e) {
        ThrowInfo(ErrorCode::InvalidParameter,
                  "velox user error: {}",
                  e.message());
    } catch (const facebook::velox::VeloxRuntimeError& e) {
        ThrowInfo(ErrorCode::UnexpectedError,
                  "velox runtime error: {}",
                  e.message());
    }
}

}  // namespace milvus::velox_backend
