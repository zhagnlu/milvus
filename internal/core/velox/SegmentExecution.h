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

#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "common/BitsetView.h"
#include "common/EasyAssert.h"
#include "common/OpContext.h"
#include "common/QueryInfo.h"
#include "common/QueryResult.h"
#include "common/Schema.h"
#include "common/Types.h"
#include "expr/ITypeExpr.h"
#include "query/PlanImpl.h"
#include "segcore/SegmentInterface.h"

namespace milvus::velox_backend {

// Narrow segment boundary consumed by the Velox execution plane.
// Production wraps segcore::SegmentInternalInterface via MilvusSegmentBackend;
// unit tests can implement this directly with real ChunkedColumns + Knowhere.
class SegmentExecutionBackend {
 public:
    virtual ~SegmentExecutionBackend() = default;

    virtual SegmentType
    type() const = 0;

    virtual int64_t
    get_segment_id() const = 0;

    virtual SchemaPtr
    get_schema_snapshot() const = 0;

    virtual int64_t
    get_active_count(Timestamp ts) const = 0;

    virtual Timestamp
    get_max_timestamp() const = 0;

    virtual std::shared_ptr<const segcore::SegmentReadSnapshot>
    CaptureReadSnapshot() const = 0;

    virtual bool
    HasIndex(FieldId field_id) const = 0;

    // Plan-time pure capability check (ZERO index I/O, ZERO reader creation,
    // ZERO bitmap evaluation). Returns true iff `expr` can be resolved at
    // execution time by an exact scalar predicate index (Bucket A).
    virtual bool
    CanPushDownScalarIndexPredicate(const expr::TypedExprPtr& /*expr*/,
                                    milvus::OpContext* /*op_context*/) const {
        return false;
    }

    // Execution-time Bucket-A exact scalar-index evaluation hook.
    // Returns an excluded TargetBitmap (bit=1 means excluded, size=active_count)
    // when an exact IScalarPredicateReader resolves `expr`, or std::nullopt
    // when unsupported.
    virtual std::optional<TargetBitmap>
    TryEvaluateScalarIndexPredicate(const expr::TypedExprPtr& /*expr*/,
                                    milvus::OpContext* /*op_context*/,
                                    int64_t /*active_count*/) const {
        return std::nullopt;
    }

    virtual void
    mask_with_delete(BitsetTypeView& bitset,
                     int64_t ins_barrier,
                     Timestamp timestamp) const = 0;

    virtual void
    mask_with_timestamps(BitsetTypeView& bitset,
                         Timestamp timestamp,
                         Timestamp collection_ttl) const = 0;

    virtual void
    vector_search(SearchInfo& search_info,
                  const void* query_data,
                  const size_t* query_offsets,
                  int64_t query_count,
                  Timestamp timestamp,
                  const BitsetView& bitset,
                  milvus::OpContext* op_context,
                  SearchResult& output) const = 0;
};

class MilvusSegmentBackend final : public SegmentExecutionBackend {
 public:
    explicit MilvusSegmentBackend(const segcore::SegmentInternalInterface* seg)
        : seg_(seg) {
        AssertInfo(seg_ != nullptr, "MilvusSegmentBackend requires segment");
    }

    SegmentType
    type() const override {
        return seg_->type();
    }
    int64_t
    get_segment_id() const override {
        return seg_->get_segment_id();
    }
    SchemaPtr
    get_schema_snapshot() const override {
        return seg_->get_schema_snapshot();
    }
    int64_t
    get_active_count(Timestamp ts) const override {
        return seg_->get_active_count(ts);
    }
    Timestamp
    get_max_timestamp() const override {
        return seg_->get_max_timestamp();
    }
    std::shared_ptr<const segcore::SegmentReadSnapshot>
    CaptureReadSnapshot() const override {
        return seg_->CaptureReadSnapshot();
    }
    bool
    HasIndex(FieldId field_id) const override {
        return seg_->HasIndex(field_id);
    }

    bool
    CanPushDownScalarIndexPredicate(
        const expr::TypedExprPtr& expr,
        milvus::OpContext* op_context) const override;

    std::optional<TargetBitmap>
    TryEvaluateScalarIndexPredicate(const expr::TypedExprPtr& expr,
                                    milvus::OpContext* op_context,
                                    int64_t active_count) const override;
    void
    mask_with_delete(BitsetTypeView& bitset,
                     int64_t ins_barrier,
                     Timestamp timestamp) const override {
        seg_->mask_with_delete(bitset, ins_barrier, timestamp);
    }
    void
    mask_with_timestamps(BitsetTypeView& bitset,
                         Timestamp timestamp,
                         Timestamp collection_ttl) const override {
        seg_->mask_with_timestamps(bitset, timestamp, collection_ttl);
    }
    void
    vector_search(SearchInfo& search_info,
                  const void* query_data,
                  const size_t* query_offsets,
                  int64_t query_count,
                  Timestamp timestamp,
                  const BitsetView& bitset,
                  milvus::OpContext* op_context,
                  SearchResult& output) const override {
        seg_->vector_search(search_info,
                            query_data,
                            query_offsets,
                            query_count,
                            timestamp,
                            bitset,
                            op_context,
                            output);
    }

 private:
    const segcore::SegmentInternalInterface* seg_;
};

// Request-scoped execution owner kept alive on the heap for the entire
// lifetime of a Velox Task. Holds the pinned SegmentReadSnapshot, OpContext,
// visibility state, and search side-channel inputs (PlaceholderGroup and
// SearchInfo) so nothing escapes from the caller's stack.
struct SegmentExecution {
    std::shared_ptr<const SegmentExecutionBackend> segment;
    std::shared_ptr<const segcore::SegmentReadSnapshot> snapshot;
    SchemaPtr schema;
    int64_t active_count{0};
    Timestamp query_timestamp{0};
    Timestamp collection_ttl_timestamp{0};
    int64_t entity_ttl_physical_time_us{0};
    OpContext op_context;

    // Side-channel inputs for vector search operators.
    SearchInfo search_info;
    const query::PlaceholderGroup* placeholder_group{nullptr};

    // Cached MVCC / Delete / Collection-TTL visibility state (bit=1 excluded).
    bool visibility_computed{false};
    bool all_rows_visible{false};
    std::shared_ptr<const TargetBitmap> visibility_excluded;

    // Populated by MilvusVectorSearchOperator / MilvusSearchSourceOperator so
    // MilvusTaskRunner can hand back the full SearchResult without re-packing.
    std::optional<SearchResult> search_result;

    // Diagnostic counters for tests and observability.
    int64_t vector_search_invocations{0};
    int64_t index_eval_invocations{0};
    int64_t scanned_rows{0};
    int64_t lookup_rows{0};
    int64_t mvcc_filtered_rows{0};
    bool used_dense_scan{false};
    bool used_zero_copy_index_bitmap{false};
    bool used_zero_copy_bitmap_handoff{false};

    // Preserves the exact milvus::SegcoreError thrown inside a Milvus operator
    // before Velox's Driver::runInternal wraps std::exception into a generic
    // VeloxRuntimeError(INVALID_STATE). MilvusTaskRunner rethrows this intact.
    std::exception_ptr captured_milvus_exception;

    SegmentExecution(std::shared_ptr<const SegmentExecutionBackend> seg,
                     SchemaPtr read_schema,
                     int64_t active_cnt,
                     Timestamp query_ts,
                     Timestamp collection_ttl_ts = 0,
                     const folly::CancellationToken& cancel_token = {})
        : segment(std::move(seg)),
          snapshot(segment ? segment->CaptureReadSnapshot() : nullptr),
          schema(std::move(read_schema)),
          active_count(active_cnt),
          query_timestamp(query_ts),
          collection_ttl_timestamp(collection_ttl_ts),
          op_context(cancel_token) {
        AssertInfo(segment != nullptr, "SegmentExecution requires a segment");
        if (!schema) {
            schema = segment->get_schema_snapshot();
        }
    }

    bool
    IsCancelled() const {
        return op_context.cancellation_token.isCancellationRequested();
    }

    void
    CheckCancelled() {
        if (IsCancelled()) {
            try {
                ThrowInfo(ErrorCode::FollyCancel,
                          "velox segment execution cancelled");
            } catch (const milvus::SegcoreError&) {
                RecordMilvusException();
                throw;
            }
        }
    }

    void
    RecordMilvusException() {
        if (!captured_milvus_exception) {
            captured_milvus_exception = std::current_exception();
        }
    }

    template <typename Fn>
    auto
    RunPreservingMilvusError(Fn&& fn) -> decltype(fn()) {
        try {
            return fn();
        } catch (const milvus::SegcoreError&) {
            RecordMilvusException();
            throw;
        }
    }

    // Mirrors PhyMvccNode::GetOutput visibility semantics:
    // Sealed fast path skips mask_with_timestamps when TTL == 0 and
    // query_timestamp >= max_timestamp, and marks all_rows_visible when no
    // rows are deleted.
    void
    EnsureVisibilityComputed() {
        if (visibility_computed) {
            return;
        }
        visibility_computed = true;
        if (active_count <= 0) {
            all_rows_visible = true;
            return;
        }

        auto excluded = std::make_shared<TargetBitmap>(active_count);
        TargetBitmapView view(excluded->data(), excluded->size());

        if (segment->type() == SegmentType::Sealed &&
            collection_ttl_timestamp == 0 &&
            query_timestamp >= segment->get_max_timestamp()) {
            segment->mask_with_delete(view, active_count, query_timestamp);
            if (view.none()) {
                all_rows_visible = true;
                return;
            }
            visibility_excluded = std::move(excluded);
            return;
        }

        segment->mask_with_timestamps(
            view, query_timestamp, collection_ttl_timestamp);
        segment->mask_with_delete(view, active_count, query_timestamp);
        if (view.none()) {
            all_rows_visible = true;
            return;
        }
        visibility_excluded = std::move(excluded);
    }
};

// Optional injectable Bucket-A scalar-index evaluator (primarily used by unit
// tests with mock segments). Invoked at EXECUTION TIME inside MilvusDataSource,
// never during plan translation.
using IndexPredicateEvaluator = std::function<std::shared_ptr<TargetBitmap>(
    const std::vector<expr::TypedExprPtr>& index_exprs,
    const SegmentExecution& execution)>;

}  // namespace milvus::velox_backend
