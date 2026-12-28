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

#include "MilvusVectorSearchNode.h"

#include <cstring>
#include <mutex>

#include "MilvusConnector.h"
#include "MilvusLookupNode.h"
#include "MilvusMvccNode.h"
#include "velox/common/base/BitUtil.h"
#include "velox/vector/ConstantVector.h"
#include "velox/vector/DecodedVector.h"
#include "velox/vector/FlatVector.h"

namespace milvus::velox_backend {
namespace v = facebook::velox;

const std::vector<v::core::PlanNodePtr> MilvusSearchSourceNode::empty_sources_{};

v::RowTypePtr
MakeVectorSearchOutputType() {
    static const auto kType =
        v::ROW({kQueryIdColumnName, kSegmentOffsetColumnName, kDistanceColumnName},
               {v::INTEGER(), v::BIGINT(), v::REAL()});
    return kType;
}

namespace {

SearchResult
MakeEmptySearchResult(int64_t num_queries,
                      int64_t total_data_cnt,
                      bool element_level) {
    SearchResult res;
    res.total_nq_ = num_queries;
    res.unity_topK_ = 0;
    res.total_data_cnt_ = total_data_cnt;
    res.element_level_ = element_level;
    return res;
}

v::RowVectorPtr
ExecuteSegmentVectorSearch(SegmentExecution& exec,
                           const BitsetView& search_view,
                           bool all_excluded,
                           int64_t total_data_cnt,
                           bool emit_output_rows,
                           const v::RowTypePtr& output_type,
                           v::memory::MemoryPool* pool) {
    exec.CheckCancelled();
    VELOX_CHECK_NOT_NULL(exec.placeholder_group,
                         "VectorSearch requires PlaceholderGroup");
    VELOX_CHECK(!exec.placeholder_group->empty(),
                "PlaceholderGroup must be non-empty");

    const auto& ph = exec.placeholder_group->at(0);
    const int64_t num_queries = ph.num_of_queries_;

    if (all_excluded || exec.active_count <= 0) {
        exec.search_result = MakeEmptySearchResult(
            num_queries, total_data_cnt, ph.element_level_);
        return nullptr;
    }

    SearchResult search_result;
    exec.RunPreservingMilvusError([&]() {
        exec.segment->vector_search(exec.search_info,
                                    ph.get_blob(),
                                    ph.get_offsets(),
                                    num_queries,
                                    exec.query_timestamp,
                                    search_view,
                                    &exec.op_context,
                                    search_result);
    });
    ++exec.vector_search_invocations;
    search_result.total_data_cnt_ = total_data_cnt;
    search_result.element_level_ = ph.element_level_;

    // Pure VectorSearch hot path (no downstream Velox SQL operators): move
    // SearchResult directly into SegmentExecution and skip packing/copying
    // an unused RowVector.
    if (!emit_output_rows) {
        exec.search_result = std::move(search_result);
        return nullptr;
    }

    // Emit valid hits as a standard Velox RowVector so downstream Velox
    // operators (Filter, Project, Lookup, HashAgg, TopN) can consume them.
    const int64_t topk = search_result.unity_topK_;
    std::vector<int32_t> qids;
    std::vector<int64_t> offsets;
    std::vector<float> distances;
    if (topk > 0 && !search_result.seg_offsets_.empty()) {
        qids.reserve(search_result.seg_offsets_.size());
        offsets.reserve(search_result.seg_offsets_.size());
        distances.reserve(search_result.seg_offsets_.size());
        for (size_t idx = 0; idx < search_result.seg_offsets_.size(); ++idx) {
            if (search_result.seg_offsets_[idx] == INVALID_SEG_OFFSET) {
                continue;
            }
            qids.push_back(static_cast<int32_t>(idx / static_cast<size_t>(topk)));
            offsets.push_back(search_result.seg_offsets_[idx]);
            distances.push_back(search_result.distances_[idx]);
        }
    }

    exec.search_result = std::move(search_result);

    if (offsets.empty()) {
        return nullptr;
    }

    const auto n = static_cast<v::vector_size_t>(offsets.size());
    auto qid_vec = v::BaseVector::create<v::FlatVector<int32_t>>(
        v::INTEGER(), n, pool);
    auto off_vec = v::BaseVector::create<v::FlatVector<int64_t>>(
        v::BIGINT(), n, pool);
    auto dist_vec =
        v::BaseVector::create<v::FlatVector<float>>(v::REAL(), n, pool);
    for (v::vector_size_t i = 0; i < n; ++i) {
        qid_vec->set(i, qids[i]);
        off_vec->set(i, offsets[i]);
        dist_vec->set(i, distances[i]);
    }
    return std::make_shared<v::RowVector>(
        pool,
        output_type,
        nullptr,
        n,
        std::vector<v::VectorPtr>{
            std::move(qid_vec), std::move(off_vec), std::move(dist_vec)});
}

class MilvusVectorSearchOperator : public v::exec::Operator {
 public:
    MilvusVectorSearchOperator(
        int32_t operator_id,
        v::exec::DriverCtx* driver_ctx,
        const std::shared_ptr<const MilvusVectorSearchNode>& plan_node)
        : Operator(driver_ctx,
                   plan_node->outputType(),
                   operator_id,
                   plan_node->id(),
                   "MilvusVectorSearch"),
          offset_channel_(plan_node->offsetChannel()),
          execution_(plan_node->execution()),
          apply_visibility_(plan_node->applyVisibility()),
          emit_output_rows_(plan_node->emitOutputRows()),
          bitmap_input_mode_(plan_node->bitmapInputMode()) {
        VELOX_CHECK_NOT_NULL(execution_);
    }

    bool
    needsInput() const override {
        return !noMoreInput_;
    }

    void
    addInput(v::RowVectorPtr input) override {
        execution_->CheckCancelled();
        if (input->size() == 0) {
            return;
        }

        if (bitmap_input_mode_) {
            // Method 1 (W2) & Route A (W3):
            //   Channel 0 = ConstantVector<int32>(row_start)
            //   Channel 1 = FlatVector<bool>(excluded bitmap)
            VELOX_CHECK_GE(input->childrenSize(), 2u);
            const auto* row_start_vec =
                input->childAt(0)->as<v::ConstantVector<int32_t>>();
            VELOX_CHECK_NOT_NULL(row_start_vec);
            const int64_t row_start = row_start_vec->valueAt(0);
            const int64_t n = input->size();
            VELOX_CHECK_GE(row_start, 0);
            VELOX_CHECK_LE(row_start + n, execution_->active_count);

            const auto* excl_vec = input->childAt(1)->asFlatVector<bool>();
            VELOX_CHECK_NOT_NULL(excl_vec);

            // Zero-copy single-split fast path: when one batch covers the
            // entire segment [0, active_count), adopt the upstream FlatVector
            // directly without allocating exclude_bitset_, memset, or memcpy.
            if (!received_any_input_ && row_start == 0 &&
                n == execution_->active_count) {
                adopted_full_bitmap_ = input->childAt(1);
                received_any_input_ = true;
                return;
            }

            // Multi-split or sliced batch path: lazily materialize the full
            // segment exclude_bitset_ (initialized all-1s) and assemble slices.
            EnsureExcludeBitsetMaterialized();
            received_any_input_ = true;

            const auto* src_words = excl_vec->rawValues<uint64_t>();
            CopySliceIntoExcludeBitset(row_start, n, src_words);
            return;
        }

        VELOX_CHECK_LT(offset_channel_, input->childrenSize());
        decoded_offsets_.decode(*input->childAt(offset_channel_));
        const int64_t active = execution_->active_count;
        if (!exclude_bitset_.has_value()) {
            exclude_bitset_.emplace(
                static_cast<size_t>(std::max<int64_t>(0, active)), true);
        }
        received_any_input_ = true;
        for (v::vector_size_t i = 0; i < input->size(); ++i) {
            if (decoded_offsets_.isNullAt(i)) {
                continue;
            }
            const int64_t off = decoded_offsets_.valueAt<int64_t>(i);
            VELOX_CHECK(off >= 0 && off < active,
                        "Segment offset {} out of range [0, {})",
                        off,
                        active);
            exclude_bitset_->reset(static_cast<size_t>(off));
        }
    }

    v::RowVectorPtr
    getOutput() override {
        if (finished_ || !noMoreInput_) {
            return nullptr;
        }
        finished_ = true;

        const int64_t active = execution_->active_count;
        if (active <= 0) {
            return ExecuteSegmentVectorSearch(*execution_,
                                              {},
                                              true,
                                              0,
                                              emit_output_rows_,
                                              outputType_,
                                              pool());
        }

        // If upstream emitted zero non-empty batches (all rows filtered out),
        // short-circuit immediately with 0 bitmap allocation & 0 Knowhere call.
        if (!received_any_input_) {
            return ExecuteSegmentVectorSearch(*execution_,
                                              {},
                                              /*all_excluded=*/true,
                                              active,
                                              emit_output_rows_,
                                              outputType_,
                                              pool());
        }

        // Zero-copy single-split handoff path (W2 / W3).
        if (adopted_full_bitmap_ != nullptr) {
            const auto* excl_vec =
                adopted_full_bitmap_->asFlatVector<bool>();
            VELOX_CHECK_NOT_NULL(excl_vec);

            if (!apply_visibility_) {
                // Upstream already merged MVCC and skips all-excluded chunks,
                // so receiving this batch guarantees >= 1 passing row (skip
                // redundant view.all() full scan).
                execution_->used_zero_copy_bitmap_handoff = true;
                BitsetView search_view(excl_vec->rawValues<uint8_t>(),
                                       static_cast<size_t>(active));
                return ExecuteSegmentVectorSearch(*execution_,
                                                  search_view,
                                                  /*all_excluded=*/false,
                                                  search_view.size(),
                                                  emit_output_rows_,
                                                  outputType_,
                                                  pool());
            }

            execution_->EnsureVisibilityComputed();
            if (execution_->all_rows_visible ||
                !execution_->visibility_excluded) {
                execution_->used_zero_copy_bitmap_handoff = true;
                BitsetView search_view(excl_vec->rawValues<uint8_t>(),
                                       static_cast<size_t>(active));
                return ExecuteSegmentVectorSearch(*execution_,
                                                  search_view,
                                                  /*all_excluded=*/false,
                                                  search_view.size(),
                                                  emit_output_rows_,
                                                  outputType_,
                                                  pool());
            }

            const auto* vis = execution_->visibility_excluded.get();
            TargetBitmapView vis_view(
                const_cast<TargetBitmap::data_type*>(vis->data()), vis->size());

            // If we uniquely own a mutable Velox AlignedBuffer (e.g. W3), merge
            // barrier MVCC in-place with zero copy.
            const auto& vals_buf = excl_vec->values();
            if (vals_buf != nullptr && vals_buf->unique() &&
                vals_buf->isMutable()) {
                auto* mut_words = const_cast<TargetBitmap::data_type*>(
                    excl_vec->rawValues<TargetBitmap::data_type>());
                TargetBitmapView view(mut_words, static_cast<size_t>(active));
                view.inplace_or(vis_view, active);
                execution_->used_zero_copy_bitmap_handoff = true;
                if (view.all()) {
                    return ExecuteSegmentVectorSearch(*execution_,
                                                      {},
                                                      /*all_excluded=*/true,
                                                      active,
                                                      emit_output_rows_,
                                                      outputType_,
                                                      pool());
                }
                BitsetView search_view(reinterpret_cast<uint8_t*>(mut_words),
                                       static_cast<size_t>(active));
                return ExecuteSegmentVectorSearch(*execution_,
                                                  search_view,
                                                  /*all_excluded=*/false,
                                                  search_view.size(),
                                                  emit_output_rows_,
                                                  outputType_,
                                                  pool());
            }

            // Read-only shared BufferView + non-empty barrier MVCC: materialize
            // once with fused OR into exclude_bitset_.
            exclude_bitset_.emplace(static_cast<size_t>(active), false);
            const auto* src_words = excl_vec->rawValues<uint64_t>();
            const auto* vis_words =
                reinterpret_cast<const uint64_t*>(vis->data());
            auto* dst_words =
                reinterpret_cast<uint64_t*>(exclude_bitset_->data());
            const int64_t num_words = (active + 63) >> 6;
            for (int64_t w = 0; w < num_words; ++w) {
                dst_words[w] = src_words[w] | vis_words[w];
            }
            adopted_full_bitmap_.reset();
            TargetBitmapView view(exclude_bitset_->data(),
                                  exclude_bitset_->size());
            if (view.all()) {
                return ExecuteSegmentVectorSearch(*execution_,
                                                  {},
                                                  /*all_excluded=*/true,
                                                  active,
                                                  emit_output_rows_,
                                                  outputType_,
                                                  pool());
            }
            BitsetView search_view(
                reinterpret_cast<uint8_t*>(exclude_bitset_->data()),
                exclude_bitset_->size());
            return ExecuteSegmentVectorSearch(*execution_,
                                              search_view,
                                              /*all_excluded=*/false,
                                              search_view.size(),
                                              emit_output_rows_,
                                              outputType_,
                                              pool());
        }

        VELOX_CHECK(exclude_bitset_.has_value());
        TargetBitmapView view(exclude_bitset_->data(), exclude_bitset_->size());
        if (apply_visibility_) {
            execution_->EnsureVisibilityComputed();
            if (!execution_->all_rows_visible &&
                execution_->visibility_excluded) {
                const auto* vis = execution_->visibility_excluded.get();
                TargetBitmapView vis_view(
                    const_cast<TargetBitmap::data_type*>(vis->data()),
                    vis->size());
                view.inplace_or(vis_view, active);
            }
        }

        // In bitmap_input_mode_ with MVCC already applied upstream, receiving
        // any non-empty slice guarantees at least one passing row.
        if ((!bitmap_input_mode_ || apply_visibility_) && view.all()) {
            return ExecuteSegmentVectorSearch(*execution_,
                                              {},
                                              /*all_excluded=*/true,
                                              active,
                                              emit_output_rows_,
                                              outputType_,
                                              pool());
        }

        BitsetView search_view(
            reinterpret_cast<uint8_t*>(exclude_bitset_->data()),
            exclude_bitset_->size());
        return ExecuteSegmentVectorSearch(*execution_,
                                          search_view,
                                          /*all_excluded=*/false,
                                          search_view.size(),
                                          emit_output_rows_,
                                          outputType_,
                                          pool());
    }

    v::exec::BlockingReason
    isBlocked(v::ContinueFuture* /*future*/) override {
        return v::exec::BlockingReason::kNotBlocked;
    }

    bool
    isFinished() override {
        return finished_;
    }

 private:
    void
    EnsureExcludeBitsetMaterialized() {
        if (exclude_bitset_.has_value()) {
            return;
        }
        const int64_t active = execution_->active_count;
        exclude_bitset_.emplace(
            static_cast<size_t>(std::max<int64_t>(0, active)), true);
        if (adopted_full_bitmap_ != nullptr) {
            const auto* prev_vec = adopted_full_bitmap_->asFlatVector<bool>();
            CopySliceIntoExcludeBitset(
                0, active, prev_vec->rawValues<uint64_t>());
            adopted_full_bitmap_.reset();
        }
    }

    void
    CopySliceIntoExcludeBitset(int64_t row_start,
                               int64_t n,
                               const uint64_t* src_words) {
        auto* dst_bytes = reinterpret_cast<uint8_t*>(exclude_bitset_->data());
        if ((row_start & 63) == 0) {
            const int64_t full_bytes = (n >> 6) * 8;
            const int64_t dst_byte_off = row_start >> 3;
            if (full_bytes > 0) {
                std::memcpy(dst_bytes + dst_byte_off,
                            src_words,
                            static_cast<size_t>(full_bytes));
            }
            const int32_t rem = static_cast<int32_t>(n & 63);
            if (rem > 0) {
                const uint64_t mask = (1ULL << rem) - 1ULL;
                const int32_t tail_bytes = (rem + 7) >> 3;
                uint64_t dst_tail = 0;
                std::memcpy(&dst_tail,
                            dst_bytes + dst_byte_off + full_bytes,
                            static_cast<size_t>(tail_bytes));
                const uint64_t src_tail = src_words[n >> 6];
                dst_tail = (dst_tail & ~mask) | (src_tail & mask);
                std::memcpy(dst_bytes + dst_byte_off + full_bytes,
                            &dst_tail,
                            static_cast<size_t>(tail_bytes));
            }
        } else {
            v::bits::copyBits(src_words,
                              0,
                              reinterpret_cast<uint64_t*>(dst_bytes),
                              static_cast<uint64_t>(row_start),
                              static_cast<uint64_t>(n));
        }
    }

    v::column_index_t offset_channel_;
    std::shared_ptr<SegmentExecution> execution_;
    bool apply_visibility_{true};
    bool emit_output_rows_{true};
    bool bitmap_input_mode_{false};
    // Single-split zero-copy adopted full-segment excluded bitmap vector.
    v::VectorPtr adopted_full_bitmap_;
    // Lazily allocated segment-wide excluded bitset (multi-split / legacy).
    std::optional<TargetBitmap> exclude_bitset_;
    bool received_any_input_{false};
    v::DecodedVector decoded_offsets_;
    bool finished_{false};
};

// Pure W1 SourceOperator (no scalar predicates): applies MVCC/Delete visibility
// directly (or empty BitsetView fast path) and invokes Knowhere once.
class MilvusSearchSourceOperator : public v::exec::SourceOperator {
 public:
    MilvusSearchSourceOperator(
        int32_t operator_id,
        v::exec::DriverCtx* driver_ctx,
        const std::shared_ptr<const MilvusSearchSourceNode>& plan_node)
        : SourceOperator(driver_ctx,
                         plan_node->outputType(),
                         operator_id,
                         plan_node->id(),
                         "MilvusSearchSource"),
          execution_(plan_node->execution()),
          apply_visibility_(plan_node->applyVisibility()),
          emit_output_rows_(plan_node->emitOutputRows()) {
        VELOX_CHECK_NOT_NULL(execution_);
    }

    v::RowVectorPtr
    getOutput() override {
        if (finished_) {
            return nullptr;
        }
        finished_ = true;

        if (execution_->active_count <= 0) {
            return ExecuteSegmentVectorSearch(*execution_,
                                              {},
                                              true,
                                              0,
                                              emit_output_rows_,
                                              outputType_,
                                              pool());
        }

        const TargetBitmap* vis = nullptr;
        if (apply_visibility_) {
            execution_->EnsureVisibilityComputed();
            if (!execution_->all_rows_visible &&
                execution_->visibility_excluded) {
                vis = execution_->visibility_excluded.get();
            }
        }

        // Fast path: all rows visible and no prefilter -> empty BitsetView
        // (Knowhere IDSelectorAll).
        if (vis == nullptr) {
            return ExecuteSegmentVectorSearch(*execution_,
                                              BitsetView(),
                                              /*all_excluded=*/false,
                                              execution_->active_count,
                                              emit_output_rows_,
                                              outputType_,
                                              pool());
        }

        TargetBitmapView vis_view(
            const_cast<TargetBitmap::data_type*>(vis->data()), vis->size());
        if (vis_view.all()) {
            return ExecuteSegmentVectorSearch(*execution_,
                                              {},
                                              /*all_excluded=*/true,
                                              execution_->active_count,
                                              emit_output_rows_,
                                              outputType_,
                                              pool());
        }

        BitsetView search_view(
            reinterpret_cast<const uint8_t*>(vis->data()), vis->size());
        return ExecuteSegmentVectorSearch(*execution_,
                                          search_view,
                                          /*all_excluded=*/false,
                                          search_view.size(),
                                          emit_output_rows_,
                                          outputType_,
                                          pool());
    }

    v::exec::BlockingReason
    isBlocked(v::ContinueFuture* /*future*/) override {
        return v::exec::BlockingReason::kNotBlocked;
    }

    bool
    isFinished() override {
        return finished_;
    }

 private:
    std::shared_ptr<SegmentExecution> execution_;
    bool apply_visibility_{true};
    bool emit_output_rows_{true};
    bool finished_{false};
};

class MilvusPlanNodeTranslator : public v::exec::Operator::PlanNodeTranslator {
 public:
    std::unique_ptr<v::exec::Operator>
    toOperator(v::exec::DriverCtx* ctx,
               int32_t id,
               const v::core::PlanNodePtr& node) override {
        if (auto search =
                std::dynamic_pointer_cast<const MilvusVectorSearchNode>(node)) {
            return std::make_unique<MilvusVectorSearchOperator>(
                id, ctx, search);
        }
        if (auto source =
                std::dynamic_pointer_cast<const MilvusSearchSourceNode>(node)) {
            return std::make_unique<MilvusSearchSourceOperator>(
                id, ctx, source);
        }
        if (auto lookup =
                std::dynamic_pointer_cast<const MilvusLookupNode>(node)) {
            return CreateMilvusLookupOperator(id, ctx, lookup);
        }
        if (auto mvcc =
                std::dynamic_pointer_cast<const MilvusMvccNode>(node)) {
            return CreateMilvusMvccOperator(id, ctx, mvcc);
        }
        return nullptr;
    }
};

}  // namespace

void
RegisterMilvusOperators() {
    static std::once_flag once;
    std::call_once(once, []() {
        v::exec::Operator::registerOperator(
            std::make_unique<MilvusPlanNodeTranslator>());
    });
}

}  // namespace milvus::velox_backend
