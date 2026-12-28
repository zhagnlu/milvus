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

#include "MilvusTaskRunner.h"

#include <atomic>
#include <unordered_map>

#include "MilvusConnector.h"
#include "velox/common/memory/Memory.h"
#include "velox/core/QueryConfig.h"
#include "velox/core/QueryCtx.h"
#include "velox/exec/Split.h"
#include "velox/exec/Task.h"
#include "velox/vector/BaseVector.h"

namespace milvus::velox_backend {
namespace v = facebook::velox;

namespace {
std::atomic<uint64_t> g_task_seq{0};

// Reuse one QueryCtx + root MemoryPool per thread & batch-size config for
// serial single-thread execution, avoiding per-query QueryConfig map building
// and global MemoryManager::addRootPool lock contention. Each serial Task
// still gets its own isolated aggregate child pool that is released on
// task.reset().
std::shared_ptr<v::core::QueryCtx>
GetThreadLocalSerialQueryCtx(int32_t max_output_batch_rows) {
    thread_local std::unordered_map<int32_t, std::shared_ptr<v::core::QueryCtx>>
        tls_ctx_cache;
    auto it = tls_ctx_cache.find(max_output_batch_rows);
    if (it != tls_ctx_cache.end()) {
        return it->second;
    }
    std::unordered_map<std::string, std::string> cfg;
    cfg[v::core::QueryConfig::kPreferredOutputBatchRows] =
        std::to_string(max_output_batch_rows);
    cfg[v::core::QueryConfig::kMaxOutputBatchRows] =
        std::to_string(max_output_batch_rows);
    auto ctx = v::core::QueryCtx::create(
        /*executor=*/nullptr, v::core::QueryConfig(std::move(cfg)));
    tls_ctx_cache.emplace(max_output_batch_rows, ctx);
    return ctx;
}

void
FeedTableScanSplits(
    const std::shared_ptr<v::exec::Task>& task,
    const v::core::PlanNodeId& scan_id,
    int64_t seg_id,
    int64_t active_count,
    const std::vector<std::pair<int64_t, int64_t>>& split_ranges) {
    if (split_ranges.empty()) {
        task->addSplit(
            scan_id,
            v::exec::Split(
                std::make_shared<MilvusSplit>(seg_id, 0, active_count)));
    } else {
        for (const auto& [start, count] : split_ranges) {
            task->addSplit(
                scan_id,
                v::exec::Split(
                    std::make_shared<MilvusSplit>(seg_id, start, count)));
        }
    }
    task->noMoreSplits(scan_id);
}

std::vector<v::RowVectorPtr>
PullSerialTaskBatches(std::shared_ptr<v::exec::Task>& task,
                      SegmentExecution& execution,
                      v::memory::MemoryPool* result_pool) {
    std::vector<v::RowVectorPtr> batches;
    // Synchronous single-thread pull loop (zero executor thread handoff).
    // Detach each output batch into result_pool so Task/QueryCtx pools drop to
    // 0 reserved bytes before teardown.
    try {
        while (auto batch = task->next()) {
            if (batch->size() > 0 && result_pool != nullptr) {
                auto owned = std::static_pointer_cast<v::RowVector>(
                    v::BaseVector::create(
                        batch->type(), batch->size(), result_pool));
                owned->copy(batch.get(), 0, 0, batch->size());
                batches.push_back(std::move(owned));
            }
        }
    } catch (...) {
        task.reset();
        if (execution.captured_milvus_exception) {
            std::rethrow_exception(execution.captured_milvus_exception);
        }
        throw;
    }
    return batches;
}

}  // namespace

std::optional<VectorSearchRunResult>
RunVectorSearchWithVelox(
    const query::VectorPlanNode& plan,
    std::shared_ptr<const SegmentExecutionBackend> segment,
    const query::PlaceholderGroup* ph_group,
    Timestamp query_ts,
    Timestamp collection_ttl_ts,
    const folly::CancellationToken& cancel_token,
    const RunVectorSearchOptions& options) {
    EnsureVeloxRuntimeInitialized();
    if (!segment || ph_group == nullptr || ph_group->empty()) {
        return std::nullopt;
    }

    const int64_t active_count = segment->get_active_count(query_ts);
    const int64_t seg_id = segment->get_segment_id();
    auto read_schema = options.read_schema ? options.read_schema
                                           : segment->get_schema_snapshot();
    auto execution = std::make_shared<SegmentExecution>(std::move(segment),
                                                        std::move(read_schema),
                                                        active_count,
                                                        query_ts,
                                                        collection_ttl_ts,
                                                        cancel_token);
    execution->search_info = plan.search_info_;
    if (options.trace_ctx != nullptr) {
        execution->search_info.trace_ctx_ = *options.trace_ctx;
    }
    execution->placeholder_group = ph_group;
    execution->op_context.runtime_load_priority =
        milvus::proto::common::LoadPriority::HIGH;
    execution->op_context.trace_span = options.trace_span;

    TranslatorOptions effective_translator = options.translator;
    if (!options.split_ranges.empty() &&
        effective_translator.split_plan.explicit_ranges.empty()) {
        effective_translator.split_plan.explicit_ranges = options.split_ranges;
    }
    const bool has_post_search =
        static_cast<bool>(options.post_search_transform_with_exec) ||
        static_cast<bool>(options.post_search_transform);
    if (has_post_search) {
        effective_translator.emit_search_row_vector = true;
    }

    auto translated =
        TranslateVectorPlan(plan, execution, effective_translator);
    if (!translated.has_value()) {
        return std::nullopt;
    }

    auto root = translated->root;
    if (options.post_search_transform_with_exec) {
        root = options.post_search_transform_with_exec(std::move(root),
                                                       execution);
    } else if (options.post_search_transform) {
        root = options.post_search_transform(std::move(root));
    }

    auto query_ctx =
        GetThreadLocalSerialQueryCtx(options.max_output_batch_rows);
    const std::string task_id =
        "milvus_velox_search_" + std::to_string(g_task_seq.fetch_add(1));

    auto task = v::exec::Task::create(task_id,
                                      v::core::PlanFragment{root},
                                      /*destination=*/0,
                                      query_ctx,
                                      v::exec::Task::ExecutionMode::kSerial);

    if (translated->table_scan_node_id.has_value()) {
        FeedTableScanSplits(task,
                            *translated->table_scan_node_id,
                            seg_id,
                            active_count,
                            translated->planned_splits);
    }

    VectorSearchRunResult out;
    if (effective_translator.emit_search_row_vector) {
        out.result_pool = v::memory::memoryManager()->addLeafPool();
    }
    out.used_fast_path = translated->used_fast_path;
    out.used_index_only_scan = translated->used_index_only_scan;
    out.is_single_split = translated->is_single_split;
    out.planned_splits = translated->planned_splits;
    out.pushed_index_predicates = translated->pushed_index_predicates;
    out.residual_predicates = translated->residual_predicates;
    out.scanned_physical_fields = translated->scanned_physical_fields;
    if (options.include_plan_string) {
        out.plan_string = root->toString(/*detailed=*/true, /*recursive=*/true);
    }

    out.output_batches =
        PullSerialTaskBatches(task, *execution, out.result_pool.get());

    out.vector_search_invocations = execution->vector_search_invocations;
    out.index_eval_invocations = execution->index_eval_invocations;
    out.scanned_rows = execution->scanned_rows;
    out.lookup_rows = execution->lookup_rows;
    out.used_dense_scan = execution->used_dense_scan;
    out.used_zero_copy_index_bitmap = execution->used_zero_copy_index_bitmap;
    out.used_zero_copy_bitmap_handoff =
        execution->used_zero_copy_bitmap_handoff;
    out.read_snapshot = execution->snapshot;
    out.scanned_cold_bytes =
        execution->op_context.storage_usage.scanned_cold_bytes.load();
    out.scanned_total_bytes =
        execution->op_context.storage_usage.scanned_total_bytes.load();
    if (execution->search_result.has_value()) {
        out.search_result = std::move(*execution->search_result);
    }

    // Tear down Velox Task before returning so SegmentExecution outlives every
    // operator and vector owned by the task.
    task.reset();
    return out;
}

std::optional<VectorSearchRunResult>
RunVectorSearchWithVelox(const query::VectorPlanNode& plan,
                         const segcore::SegmentInternalInterface* segment,
                         const query::PlaceholderGroup* ph_group,
                         Timestamp query_ts,
                         Timestamp collection_ttl_ts,
                         const folly::CancellationToken& cancel_token,
                         const RunVectorSearchOptions& options) {
    if (segment == nullptr) {
        return std::nullopt;
    }
    return RunVectorSearchWithVelox(
        plan,
        std::make_shared<MilvusSegmentBackend>(segment),
        ph_group,
        query_ts,
        collection_ttl_ts,
        cancel_token,
        options);
}

std::optional<RetrieveRunResult>
RunRetrieveWithVelox(const query::RetrievePlanNode& plan,
                     std::shared_ptr<const SegmentExecutionBackend> segment,
                     Timestamp query_ts,
                     Timestamp collection_ttl_ts,
                     const folly::CancellationToken& cancel_token,
                     const RunRetrieveOptions& options) {
    EnsureVeloxRuntimeInitialized();
    if (!segment) {
        return std::nullopt;
    }

    const int64_t active_count = segment->get_active_count(query_ts);
    const int64_t seg_id = segment->get_segment_id();
    auto read_schema = segment->get_schema_snapshot();
    auto execution = std::make_shared<SegmentExecution>(std::move(segment),
                                                        std::move(read_schema),
                                                        active_count,
                                                        query_ts,
                                                        collection_ttl_ts,
                                                        cancel_token);
    execution->op_context.runtime_load_priority =
        milvus::proto::common::LoadPriority::HIGH;

    TranslatorOptions effective_translator = options.translator;
    if (!options.split_ranges.empty() &&
        effective_translator.split_plan.explicit_ranges.empty()) {
        effective_translator.split_plan.explicit_ranges = options.split_ranges;
    }

    auto translated =
        TranslateRetrievePlan(plan, execution, effective_translator);
    if (!translated.has_value()) {
        return std::nullopt;
    }

    auto query_ctx =
        GetThreadLocalSerialQueryCtx(options.max_output_batch_rows);
    const std::string task_id =
        "milvus_velox_retrieve_" + std::to_string(g_task_seq.fetch_add(1));

    auto task = v::exec::Task::create(task_id,
                                      v::core::PlanFragment{translated->root},
                                      /*destination=*/0,
                                      query_ctx,
                                      v::exec::Task::ExecutionMode::kSerial);

    FeedTableScanSplits(task,
                        translated->table_scan_node_id,
                        seg_id,
                        active_count,
                        translated->planned_splits);

    RetrieveRunResult out;
    out.result_pool = v::memory::memoryManager()->addLeafPool();
    out.is_single_split = translated->is_single_split;
    out.planned_splits = translated->planned_splits;
    out.used_late_materialization = translated->used_late_materialization;
    out.used_mvcc_operator = translated->used_mvcc_operator;
    out.has_aggregation = translated->has_aggregation;
    out.has_order_by = translated->has_order_by;
    out.used_top_n = translated->used_top_n;
    out.pushed_index_predicates = translated->pushed_index_predicates;
    out.residual_predicates = translated->residual_predicates;
    out.scanned_physical_fields = translated->scanned_physical_fields;
    out.lookup_physical_fields = translated->lookup_physical_fields;
    if (options.include_plan_string) {
        out.plan_string =
            translated->root->toString(/*detailed=*/true, /*recursive=*/true);
    }

    out.output_batches =
        PullSerialTaskBatches(task, *execution, out.result_pool.get());
    out.index_eval_invocations = execution->index_eval_invocations;
    out.scanned_rows = execution->scanned_rows;
    out.lookup_rows = execution->lookup_rows;
    out.mvcc_filtered_rows = execution->mvcc_filtered_rows;
    out.used_dense_scan = execution->used_dense_scan;

    task.reset();
    return out;
}

std::optional<RetrieveRunResult>
RunRetrieveWithVelox(const query::RetrievePlanNode& plan,
                     const segcore::SegmentInternalInterface* segment,
                     Timestamp query_ts,
                     Timestamp collection_ttl_ts,
                     const folly::CancellationToken& cancel_token,
                     const RunRetrieveOptions& options) {
    if (segment == nullptr) {
        return std::nullopt;
    }
    return RunRetrieveWithVelox(
        plan,
        std::make_shared<MilvusSegmentBackend>(segment),
        query_ts,
        collection_ttl_ts,
        cancel_token,
        options);
}

}  // namespace milvus::velox_backend
