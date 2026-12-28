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
#include <vector>

#include "MilvusLookupNode.h"
#include "SegmentExecution.h"
#include "expr/ITypeExpr.h"
#include "query/PlanNode.h"
#include "velox/core/PlanNode.h"

namespace milvus::velox_backend {

// Idempotent one-time process initialization:
// - Velox MemoryManager (if not initialized)
// - Special forms (and / or / if / coalesce / cast)
// - Core comparison, arithmetic, logical, null, aggregate (count/sum/min/max),
//   and Milvus custom functions
// - MilvusConnector and Milvus custom operator translators
void
EnsureVeloxRuntimeInitialized();

enum class SplitPolicy {
    // Automatically pick single-split vs 64-row-aligned multi-split at plan
    // time based on access path and segment size:
    // - W2 (kIndexOnlyBitmap): always single full-segment split [0, active_count)
    // - W3/W4 serial or below threshold: single split [0, active_count)
    // - Large segment with target_split_count > 1 and active_count >= threshold:
    //   64-row-aligned multi-splits (for parallel SQL / heavy scan)
    kAuto,
    // Always emit a single full-segment split [0, active_count).
    kSingle,
    // Emit multiple 64-row-aligned splits (up to target_split_count) when
    // supported by the query access path.
    kMulti,
};

struct SplitPlanConfig {
    SplitPolicy policy{SplitPolicy::kAuto};
    // Desired split count when kMulti or kAuto above threshold.
    int32_t target_split_count{1};
    // Minimum active_count required for kAuto to switch to multi-split.
    int64_t auto_multi_split_min_rows{1LL << 20};
    // Optional explicit split ranges (start, count); overrides policy when
    // non-empty (preserves custom/unaligned caller overrides and tests).
    std::vector<std::pair<int64_t, int64_t>> explicit_ranges;
};

// Computes planned [start, count) split ranges at plan time.
// When force_single_split is true and explicit_ranges is empty (e.g. W2
// IndexOnlyBitmap), always emits a single full-segment split [0, active_count).
std::vector<std::pair<int64_t, int64_t>>
ComputePlannedSplits(int64_t active_count,
                     bool force_single_split,
                     const SplitPlanConfig& config);

struct TranslatorOptions {
    bool enable_index_pushdown{true};
    bool enable_late_materialization{true};
    bool emit_search_row_vector{true};
    // Route A + Method 1 (default enabled):
    // - Plan translation is strictly pure metadata classification (ZERO index
    //   evaluation, ZERO MVCC bitmap computation, ZERO storage I/O).
    // - W2 (pure Bucket-A scalar index): TableScan[kIndexOnlyBitmap] ->
    //   MilvusVectorSearchNode (evaluates index at execution time in
    //   MilvusDataSource and emits 1 whole-split bitmap batch).
    // - W3 (residual filter): TableScan[kBitmapSlices] -> MilvusVectorSearchNode
    //   (zero __segment_offset construction).
    // - W4 (SQL retrieve/agg/topn): TableScan[kPushedDownRows] -> HashAgg/TopN
    //   (inline filter + 64-bit MVCC + batched late-mat Take).
    // Setting use_route_a=false preserves Legacy Option B for A/B comparison.
    bool use_route_a{true};
    // Optional Granularity-B SIMD fast path inside MilvusDataSource for simple
    // single-column numeric range predicates (bypasses Velox ExprCompiler).
    bool enable_simd_fast_path{true};
    // When true in Route A W2/W3, defer MVCC merge to MilvusVectorSearchNode
    // barrier so pure pre-MVCC filter bitset can be cached in ExprResCache.
    bool preserve_pre_mvcc_for_cache{false};
    // Plan-time split strategy (single-split by default for low-latency serial
    // search & W2 IndexOnly; supports 64-row-aligned multi-split for SQL/large
    // segments).
    SplitPlanConfig split_plan;
    IndexPredicateEvaluator index_evaluator;
};

struct TranslatedVectorPlan {
    facebook::velox::core::PlanNodePtr root;
    // Present for W2 (TableScan[kIndexOnlyBitmap] -> MilvusVectorSearch) and
    // W3 (TableScan[kBitmapSlices|kLegacyRows] -> ... -> MilvusVectorSearch).
    // Empty only for W1 (no scalar filter -> MilvusSearchSourceNode).
    std::optional<facebook::velox::core::PlanNodeId> table_scan_node_id;
    // Plan-time decided split ranges for TableScan (empty for W1).
    std::vector<std::pair<int64_t, int64_t>> planned_splits;
    bool is_single_split{true};
    // True for W1 (no scalar filter -> MilvusSearchSourceNode fast path).
    bool used_fast_path{false};
    // True for W2 (Method 1: pure Bucket-A scalar index -> TableScan[IndexOnly]
    // -> MilvusVectorSearchNode).
    bool used_index_only_scan{false};
    size_t pushed_index_predicates{0};
    size_t residual_predicates{0};
    std::vector<FieldId> scanned_physical_fields;
};

struct TranslatedRetrievePlan {
    facebook::velox::core::PlanNodePtr root;
    facebook::velox::core::PlanNodeId table_scan_node_id;
    // Plan-time decided split ranges for TableScan.
    std::vector<std::pair<int64_t, int64_t>> planned_splits;
    bool is_single_split{true};
    bool used_late_materialization{false};
    bool used_mvcc_operator{false};
    bool has_aggregation{false};
    bool has_order_by{false};
    bool used_top_n{false};
    size_t pushed_index_predicates{0};
    size_t residual_predicates{0};
    std::vector<FieldId> scanned_physical_fields;
    std::vector<FieldId> lookup_physical_fields;
};

// Translates a Milvus VectorPlanNode ([FilterBitsNode] -> MvccNode ->
// VectorSearchNode) directly into a Velox core::PlanNode DAG without an
// intermediate Substrait layer and without executing any scalar index or
// storage I/O during plan construction.
// Returns std::nullopt if any node, expression, or option is unsupported
// (Capability Gate -> caller falls back to native ExecuteTask).
std::optional<TranslatedVectorPlan>
TranslateVectorPlan(const query::VectorPlanNode& plan,
                    const std::shared_ptr<SegmentExecution>& execution,
                    const TranslatorOptions& options = {});

// Translates a Milvus RetrievePlanNode
// ([FilterBitsNode] -> MvccNode -> ProjectNode -> [AggregationNode] -> [OrderByNode])
// directly into a Velox core::PlanNode DAG.
std::optional<TranslatedRetrievePlan>
TranslateRetrievePlan(const query::RetrievePlanNode& plan,
                      const std::shared_ptr<SegmentExecution>& execution,
                      const TranslatorOptions& options = {});

// Helper to attach a MilvusLookupNode on top of any plan node that outputs
// `__segment_offset` (e.g. MilvusVectorSearchNode / MilvusSearchSourceNode),
// forwarding all existing upstream columns plus lazily materializing the
// requested segment fields via MilvusSegmentReader::Take.
facebook::velox::core::PlanNodePtr
AttachLookupFields(const facebook::velox::core::PlanNodeId& id,
                   facebook::velox::core::PlanNodePtr source,
                   const std::shared_ptr<SegmentExecution>& execution,
                   const std::vector<FieldId>& lookup_fields);

}  // namespace milvus::velox_backend
