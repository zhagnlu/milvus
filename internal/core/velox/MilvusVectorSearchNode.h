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
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "SegmentExecution.h"
#include "velox/core/PlanNode.h"
#include "velox/exec/Operator.h"

namespace milvus::velox_backend {

inline constexpr const char* kQueryIdColumnName = "__query_id";
inline constexpr const char* kDistanceColumnName = "__distance";

facebook::velox::RowTypePtr
MakeVectorSearchOutputType();

// Blocking Velox PlanNode for Pre-Filter + VectorSearch (W2 & W3):
// - In Method 1 / Route A bitmap_input_mode_ (default): consumes
//   (ConstantVector<int32> row_start, FlatVector<bool> excluded_bitmap)
//   slices from TableScan (IndexOnlyBitmap for W2, or BitmapSlices for W3)
//   and word-copies them into exclude_bitset_ with zero row-offset creation.
// - In legacy Option B mode (bitmap_input_mode_ = false): consumes surviving
//   __segment_offset rows from TableScan -> FilterNode.
// Executes segment_->vector_search() exactly once after noMoreInput()
// (segment-level barrier).
class MilvusVectorSearchNode : public facebook::velox::core::PlanNode {
 public:
    MilvusVectorSearchNode(const facebook::velox::core::PlanNodeId& id,
                           facebook::velox::core::PlanNodePtr source,
                           facebook::velox::column_index_t offset_channel,
                           std::shared_ptr<SegmentExecution> execution,
                           bool apply_visibility = true,
                           bool emit_output_rows = true,
                           bool bitmap_input_mode = false)
        : PlanNode(id),
          sources_{std::move(source)},
          offset_channel_(offset_channel),
          execution_(std::move(execution)),
          apply_visibility_(apply_visibility),
          emit_output_rows_(emit_output_rows),
          bitmap_input_mode_(bitmap_input_mode),
          output_type_(MakeVectorSearchOutputType()) {
    }

    const facebook::velox::RowTypePtr&
    outputType() const override {
        return output_type_;
    }

    const std::vector<facebook::velox::core::PlanNodePtr>&
    sources() const override {
        return sources_;
    }

    std::string_view
    name() const override {
        return "MilvusVectorSearch";
    }

    bool
    requiresSingleThread() const override {
        return true;
    }

    facebook::velox::column_index_t
    offsetChannel() const {
        return offset_channel_;
    }

    const std::shared_ptr<SegmentExecution>&
    execution() const {
        return execution_;
    }

    bool
    applyVisibility() const {
        return apply_visibility_;
    }

    bool
    emitOutputRows() const {
        return emit_output_rows_;
    }

    bool
    bitmapInputMode() const {
        return bitmap_input_mode_;
    }

 private:
    void
    addDetails(std::stringstream& stream) const override {
        stream << "field_id=" << execution_->search_info.field_id_.get()
               << ", topk=" << execution_->search_info.topk_
               << ", metric=" << execution_->search_info.metric_type_
               << ", bitmap_mode=" << (bitmap_input_mode_ ? "true" : "false");
    }

    std::vector<facebook::velox::core::PlanNodePtr> sources_;
    facebook::velox::column_index_t offset_channel_;
    std::shared_ptr<SegmentExecution> execution_;
    bool apply_visibility_{true};
    bool emit_output_rows_{true};
    bool bitmap_input_mode_{false};
    facebook::velox::RowTypePtr output_type_;
};

// Pure W1 fast-path Source PlanNode for VectorSearch when there is NO scalar
// filter at all (no Bucket-A index predicates and no Bucket-C residual
// predicates). Applies MVCC/Delete visibility directly (or uses empty
// BitsetView when all_rows_visible) and invokes Knowhere once.
class MilvusSearchSourceNode : public facebook::velox::core::PlanNode {
 public:
    MilvusSearchSourceNode(const facebook::velox::core::PlanNodeId& id,
                           std::shared_ptr<SegmentExecution> execution,
                           bool apply_visibility = true,
                           bool emit_output_rows = true)
        : PlanNode(id),
          execution_(std::move(execution)),
          apply_visibility_(apply_visibility),
          emit_output_rows_(emit_output_rows),
          output_type_(MakeVectorSearchOutputType()) {
    }

    const facebook::velox::RowTypePtr&
    outputType() const override {
        return output_type_;
    }

    const std::vector<facebook::velox::core::PlanNodePtr>&
    sources() const override {
        return empty_sources_;
    }

    std::string_view
    name() const override {
        return "MilvusSearchSource";
    }

    bool
    requiresSingleThread() const override {
        return true;
    }

    const std::shared_ptr<SegmentExecution>&
    execution() const {
        return execution_;
    }

    bool
    applyVisibility() const {
        return apply_visibility_;
    }

    bool
    emitOutputRows() const {
        return emit_output_rows_;
    }

 private:
    void
    addDetails(std::stringstream& stream) const override {
        stream << "fast_path=true, field_id="
               << execution_->search_info.field_id_.get()
               << ", topk=" << execution_->search_info.topk_
               << ", metric=" << execution_->search_info.metric_type_;
    }

    static const std::vector<facebook::velox::core::PlanNodePtr> empty_sources_;
    std::shared_ptr<SegmentExecution> execution_;
    bool apply_visibility_{true};
    bool emit_output_rows_{true};
    facebook::velox::RowTypePtr output_type_;
};

// Idempotent registration of MilvusVectorSearchNode and MilvusSearchSourceNode
// into Velox's Operator::PlanNodeTranslator registry.
void
RegisterMilvusOperators();

}  // namespace milvus::velox_backend
