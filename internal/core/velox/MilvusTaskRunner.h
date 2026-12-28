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

#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "MilvusVeloxPlanTranslator.h"
#include "SegmentExecution.h"
#include "query/PlanImpl.h"
#include "query/PlanNode.h"
#include "velox/common/memory/MemoryPool.h"
#include "velox/core/PlanNode.h"
#include "velox/vector/ComplexVector.h"

namespace milvus::velox_backend {

struct RunVectorSearchOptions {
    TranslatorOptions translator;
    // Optional custom split ranges (start, count). Empty means single full
    // segment split [0, active_count).
    std::vector<std::pair<int64_t, int64_t>> split_ranges;
    // Optional post-search plan wrapper (e.g. attach a Velox MilvusLookupNode /
    // FilterNode / ProjectNode / AggregationNode / OrderByNode on top of
    // MilvusVectorSearchNode).
    std::function<facebook::velox::core::PlanNodePtr(
        facebook::velox::core::PlanNodePtr,
        const std::shared_ptr<SegmentExecution>&)>
        post_search_transform_with_exec;
    std::function<facebook::velox::core::PlanNodePtr(
        facebook::velox::core::PlanNodePtr)>
        post_search_transform;
    // Preferred batch size for Velox TableScan.
    int32_t max_output_batch_rows{4096};
    // Populate VectorSearchRunResult::plan_string via PlanNode::toString().
    // Disabled by default on the hot path to avoid formatting overhead.
    bool include_plan_string{false};
    // Optional caller-pinned read schema, trace span & trace context
    // (forwarded from ExecPlanNodeVisitor).
    SchemaPtr read_schema;
    milvus::tracer::SpanPtr trace_span;
    const tracer::TraceContext* trace_ctx{nullptr};
};

struct VectorSearchRunResult {
    // Declared BEFORE output_batches so C++ reverse destruction frees all
    // RowVectors before destroying the MemoryPool that owns their buffers.
    std::shared_ptr<facebook::velox::memory::MemoryPool> result_pool;
    SearchResult search_result;
    std::vector<facebook::velox::RowVectorPtr> output_batches;
    std::shared_ptr<const segcore::SegmentReadSnapshot> read_snapshot;
    int64_t scanned_cold_bytes{0};
    int64_t scanned_total_bytes{0};
    bool used_fast_path{false};
    bool used_index_only_scan{false};
    bool used_dense_scan{false};
    bool is_single_split{true};
    bool used_zero_copy_index_bitmap{false};
    bool used_zero_copy_bitmap_handoff{false};
    std::vector<std::pair<int64_t, int64_t>> planned_splits;
    size_t pushed_index_predicates{0};
    size_t residual_predicates{0};
    std::vector<FieldId> scanned_physical_fields;
    int64_t vector_search_invocations{0};
    int64_t index_eval_invocations{0};
    int64_t scanned_rows{0};
    int64_t lookup_rows{0};
    std::string plan_string;
};

struct RunRetrieveOptions {
    TranslatorOptions translator;
    std::vector<std::pair<int64_t, int64_t>> split_ranges;
    int32_t max_output_batch_rows{4096};
    bool include_plan_string{false};
};

struct RetrieveRunResult {
    // Declared BEFORE output_batches so C++ reverse destruction frees all
    // RowVectors before destroying the MemoryPool that owns their buffers.
    std::shared_ptr<facebook::velox::memory::MemoryPool> result_pool;
    std::vector<facebook::velox::RowVectorPtr> output_batches;
    bool used_late_materialization{false};
    bool used_mvcc_operator{false};
    bool used_dense_scan{false};
    bool is_single_split{true};
    std::vector<std::pair<int64_t, int64_t>> planned_splits;
    bool has_aggregation{false};
    bool has_order_by{false};
    bool used_top_n{false};
    size_t pushed_index_predicates{0};
    size_t residual_predicates{0};
    std::vector<FieldId> scanned_physical_fields;
    std::vector<FieldId> lookup_physical_fields;
    int64_t index_eval_invocations{0};
    int64_t scanned_rows{0};
    int64_t lookup_rows{0};
    int64_t mvcc_filtered_rows{0};
    std::string plan_string;
};

// Synchronously executes a Milvus VectorPlanNode via a serial Velox Task
// (zero thread-pool handoff). Returns std::nullopt when the Capability Gate
// rejects the plan (caller falls back to native ExecuteTask).
std::optional<VectorSearchRunResult>
RunVectorSearchWithVelox(
    const query::VectorPlanNode& plan,
    std::shared_ptr<const SegmentExecutionBackend> segment,
    const query::PlaceholderGroup* ph_group,
    Timestamp query_ts,
    Timestamp collection_ttl_ts = 0,
    const folly::CancellationToken& cancel_token = {},
    const RunVectorSearchOptions& options = {});

std::optional<VectorSearchRunResult>
RunVectorSearchWithVelox(const query::VectorPlanNode& plan,
                         const segcore::SegmentInternalInterface* segment,
                         const query::PlaceholderGroup* ph_group,
                         Timestamp query_ts,
                         Timestamp collection_ttl_ts = 0,
                         const folly::CancellationToken& cancel_token = {},
                         const RunVectorSearchOptions& options = {});

// Synchronously executes a Milvus RetrievePlanNode
// ([Filter] -> Mvcc -> Project -> [Aggregation] -> [OrderBy/TopN]) via a
// serial Velox Task with optional late materialization (MilvusLookupNode).
std::optional<RetrieveRunResult>
RunRetrieveWithVelox(const query::RetrievePlanNode& plan,
                     std::shared_ptr<const SegmentExecutionBackend> segment,
                     Timestamp query_ts,
                     Timestamp collection_ttl_ts = 0,
                     const folly::CancellationToken& cancel_token = {},
                     const RunRetrieveOptions& options = {});

std::optional<RetrieveRunResult>
RunRetrieveWithVelox(const query::RetrievePlanNode& plan,
                     const segcore::SegmentInternalInterface* segment,
                     Timestamp query_ts,
                     Timestamp collection_ttl_ts = 0,
                     const folly::CancellationToken& cancel_token = {},
                     const RunRetrieveOptions& options = {});

}  // namespace milvus::velox_backend
