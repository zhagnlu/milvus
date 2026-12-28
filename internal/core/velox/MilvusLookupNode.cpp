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

#include "MilvusLookupNode.h"

#include <optional>
#include <vector>

#include "VeloxVectorAdapter.h"
#include "segcore/SnapshotReader.h"
#include "velox/vector/DecodedVector.h"

namespace milvus::velox_backend {
namespace v = facebook::velox;

namespace {

v::RowTypePtr
BuildLookupOutputType(const v::RowTypePtr& input_type,
                      const std::vector<LookupColumnSpec>& lookup_columns,
                      const std::vector<LookupOutputBinding>& bindings) {
    std::vector<std::string> names;
    std::vector<v::TypePtr> types;
    names.reserve(bindings.size());
    types.reserve(bindings.size());
    for (const auto& b : bindings) {
        names.push_back(b.output_name);
        if (b.source == LookupOutputBinding::Source::kPassThrough) {
            VELOX_CHECK_LT(b.index, input_type->size());
            types.push_back(input_type->childAt(b.index));
        } else {
            VELOX_CHECK_LT(b.index, lookup_columns.size());
            types.push_back(lookup_columns[b.index].velox_type);
        }
    }
    return v::ROW(std::move(names), std::move(types));
}

class MilvusLookupOperator : public v::exec::Operator {
 public:
    MilvusLookupOperator(
        int32_t operator_id,
        v::exec::DriverCtx* driver_ctx,
        const std::shared_ptr<const MilvusLookupNode>& plan_node)
        : Operator(driver_ctx,
                   plan_node->outputType(),
                   operator_id,
                   plan_node->id(),
                   "MilvusLookup"),
          offset_channel_(plan_node->offsetChannel()),
          execution_(plan_node->execution()),
          lookup_columns_(plan_node->lookupColumns()),
          output_bindings_(plan_node->outputBindings()) {
        VELOX_CHECK_NOT_NULL(execution_);
        VELOX_CHECK_NOT_NULL(execution_->snapshot,
                             "MilvusLookupOperator requires a sealed snapshot");

        if (!lookup_columns_.empty()) {
            std::vector<segcore::ReaderProjection> projections;
            projections.reserve(lookup_columns_.size());
            for (const auto& col : lookup_columns_) {
                projections.push_back({col.field_id, col.target_type});
            }
            reader_ = segcore::TryBindSegmentReader(
                &execution_->op_context, *execution_->snapshot, projections);
            VELOX_CHECK(reader_.has_value(),
                        "TryBindSegmentReader failed in MilvusLookupOperator");
        }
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
        if (batch_in->size() == 0) {
            return nullptr;
        }
        execution_->CheckCancelled();

        const v::vector_size_t n = batch_in->size();
        VELOX_CHECK_LT(offset_channel_, batch_in->childrenSize());

        std::optional<MilvusRecordBatch> taken;
        const MilvusRecordBatch::Columns* native_cols = nullptr;
        v::RowVectorPtr arrow_rows;

        if (reader_.has_value()) {
            decoded_offsets_.decode(*batch_in->childAt(offset_channel_));
            const int64_t active = execution_->active_count;
            std::vector<int64_t> offsets;
            offsets.reserve(static_cast<size_t>(n));
            for (v::vector_size_t i = 0; i < n; ++i) {
                VELOX_CHECK(!decoded_offsets_.isNullAt(i),
                            "MilvusLookupOperator encountered null offset");
                const int64_t off = decoded_offsets_.valueAt<int64_t>(i);
                VELOX_CHECK(off >= 0 && off < active,
                            "Lookup offset {} out of range [0, {})",
                            off,
                            active);
                offsets.push_back(off);
            }
            taken.emplace(execution_->RunPreservingMilvusError([&]() {
                return reader_->Take(OffsetView::From(
                    offsets.data(), static_cast<int64_t>(offsets.size())));
            }));
            execution_->lookup_rows += n;
            if (auto* cols =
                    std::get_if<MilvusRecordBatch::Columns>(&taken->data)) {
                native_cols = cols;
            } else {
                arrow_rows = VeloxVectorAdapter::Convert(*taken, *pool());
            }
        }

        std::vector<v::VectorPtr> children;
        children.reserve(output_bindings_.size());
        for (const auto& b : output_bindings_) {
            if (b.source == LookupOutputBinding::Source::kPassThrough) {
                children.push_back(batch_in->childAt(b.index));
            } else if (native_cols != nullptr) {
                children.push_back(VeloxVectorAdapter::ConvertColumn(
                    (*native_cols)[b.index], n, *pool()));
            } else {
                VELOX_CHECK_NOT_NULL(arrow_rows);
                children.push_back(arrow_rows->childAt(b.index));
            }
        }

        return std::make_shared<v::RowVector>(
            pool(), outputType_, nullptr, n, std::move(children));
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
    std::vector<LookupColumnSpec> lookup_columns_;
    std::vector<LookupOutputBinding> output_bindings_;
    std::optional<MilvusSegmentReader> reader_;
    v::DecodedVector decoded_offsets_;
    v::RowVectorPtr input_;
};

}  // namespace

MilvusLookupNode::MilvusLookupNode(
    const v::core::PlanNodeId& id,
    v::core::PlanNodePtr source,
    v::column_index_t offset_channel,
    std::shared_ptr<SegmentExecution> execution,
    std::vector<LookupColumnSpec> lookup_columns,
    std::vector<LookupOutputBinding> output_bindings)
    : PlanNode(id),
      sources_{std::move(source)},
      offset_channel_(offset_channel),
      execution_(std::move(execution)),
      lookup_columns_(std::move(lookup_columns)),
      output_bindings_(std::move(output_bindings)),
      output_type_(BuildLookupOutputType(
          sources_[0]->outputType(), lookup_columns_, output_bindings_)) {
}

void
MilvusLookupNode::addDetails(std::stringstream& stream) const {
    stream << "lookup_cols=" << lookup_columns_.size()
           << ", output_cols=" << output_bindings_.size();
}

std::unique_ptr<v::exec::Operator>
CreateMilvusLookupOperator(int32_t operator_id,
                           v::exec::DriverCtx* driver_ctx,
                           const std::shared_ptr<const MilvusLookupNode>& node) {
    return std::make_unique<MilvusLookupOperator>(operator_id, driver_ctx, node);
}

}  // namespace milvus::velox_backend
