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

#include "MilvusMvccNode.h"

#include <vector>

#include "velox/buffer/Buffer.h"
#include "velox/vector/BaseVector.h"
#include "velox/vector/DecodedVector.h"

namespace milvus::velox_backend {
namespace v = facebook::velox;

namespace {

class MilvusMvccOperator : public v::exec::Operator {
 public:
    MilvusMvccOperator(int32_t operator_id,
                       v::exec::DriverCtx* driver_ctx,
                       const std::shared_ptr<const MilvusMvccNode>& plan_node)
        : Operator(driver_ctx,
                   plan_node->outputType(),
                   operator_id,
                   plan_node->id(),
                   "MilvusMvcc"),
          offset_channel_(plan_node->offsetChannel()),
          execution_(plan_node->execution()) {
        VELOX_CHECK_NOT_NULL(execution_);
        execution_->EnsureVisibilityComputed();
    }

    bool
    needsInput() const override {
        return input_ == nullptr && !noMoreInput_;
    }

    void
    addInput(v::RowVectorPtr input) override {
        input_ = std::move(input);
    }

    v::RowVectorPtr
    getOutput() override {
        if (!input_) {
            return nullptr;
        }
        auto batch_in = std::move(input_);
        const v::vector_size_t n = batch_in->size();
        if (n == 0) {
            return nullptr;
        }
        execution_->CheckCancelled();

        // Fast path: all rows visible -> zero-copy pass-through.
        if (execution_->all_rows_visible || !execution_->visibility_excluded) {
            return batch_in;
        }

        VELOX_CHECK_LT(offset_channel_, batch_in->childrenSize());
        decoded_offsets_.decode(*batch_in->childAt(offset_channel_));
        const auto& excluded = *execution_->visibility_excluded;
        const int64_t active = execution_->active_count;

        // First scan: check if any row in this batch is excluded.
        v::vector_size_t first_excluded = -1;
        for (v::vector_size_t i = 0; i < n; ++i) {
            VELOX_CHECK(!decoded_offsets_.isNullAt(i),
                        "MilvusMvccOperator encountered null segment offset");
            const int64_t off = decoded_offsets_.valueAt<int64_t>(i);
            VELOX_CHECK(off >= 0 && off < active,
                        "MVCC offset {} out of range [0, {})",
                        off,
                        active);
            if (excluded[static_cast<size_t>(off)]) {
                first_excluded = i;
                break;
            }
        }

        // Batch-level fast path: 0 rows excluded in this batch -> zero-copy
        // pass-through without DictionaryVector wrapping.
        if (first_excluded < 0) {
            return batch_in;
        }

        // Allocate dictionary indices for surviving rows only.
        auto indices = v::AlignedBuffer::allocate<v::vector_size_t>(n, pool());
        auto* raw_indices = indices->asMutable<v::vector_size_t>();
        v::vector_size_t kept = 0;
        for (v::vector_size_t i = 0; i < first_excluded; ++i) {
            raw_indices[kept++] = i;
        }
        for (v::vector_size_t i = first_excluded + 1; i < n; ++i) {
            VELOX_CHECK(!decoded_offsets_.isNullAt(i),
                        "MilvusMvccOperator encountered null segment offset");
            const int64_t off = decoded_offsets_.valueAt<int64_t>(i);
            VELOX_CHECK(off >= 0 && off < active,
                        "MVCC offset {} out of range [0, {})",
                        off,
                        active);
            if (!excluded[static_cast<size_t>(off)]) {
                raw_indices[kept++] = i;
            }
        }

        execution_->mvcc_filtered_rows += (n - kept);
        if (kept == 0) {
            return nullptr;
        }

        indices->setSize(static_cast<size_t>(kept) *
                         sizeof(v::vector_size_t));

        std::vector<v::VectorPtr> wrapped_children;
        wrapped_children.reserve(batch_in->childrenSize());
        for (size_t c = 0; c < batch_in->childrenSize(); ++c) {
            wrapped_children.push_back(v::BaseVector::wrapInDictionary(
                /*nulls=*/nullptr, indices, kept, batch_in->childAt(c)));
        }

        return std::make_shared<v::RowVector>(
            pool(), outputType_, nullptr, kept, std::move(wrapped_children));
    }

    v::exec::BlockingReason
    isBlocked(v::ContinueFuture* /*future*/) override {
        return v::exec::BlockingReason::kNotBlocked;
    }

    bool
    isFinished() override {
        return noMoreInput_ && input_ == nullptr;
    }

 private:
    v::column_index_t offset_channel_;
    std::shared_ptr<SegmentExecution> execution_;
    v::DecodedVector decoded_offsets_;
    v::RowVectorPtr input_;
};

}  // namespace

std::unique_ptr<v::exec::Operator>
CreateMilvusMvccOperator(int32_t operator_id,
                         v::exec::DriverCtx* driver_ctx,
                         const std::shared_ptr<const MilvusMvccNode>& node) {
    return std::make_unique<MilvusMvccOperator>(operator_id, driver_ctx, node);
}

}  // namespace milvus::velox_backend
