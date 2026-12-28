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

#include <memory>
#include <sstream>
#include <string_view>
#include <utility>
#include <vector>

#include "SegmentExecution.h"
#include "velox/core/PlanNode.h"
#include "velox/exec/Operator.h"

namespace milvus::velox_backend {

// Standalone MVCC / Delete / Collection-TTL visibility filter operator
// (Option B: placed AFTER FilterNode and BEFORE MilvusLookupNode / Agg /
// OrderBy, mirroring Milvus's native FilterBitsNode -> MvccNode order).
//
// Zero-copy behavior:
// - When all rows are visible or a batch has zero excluded rows, forwards
//   the upstream RowVector untouched (zero copy, zero allocation).
// - When a batch has sparse excluded rows, wraps surviving rows with Velox
//   DictionaryVector over the upstream buffers (zero column data copy).
class MilvusMvccNode : public facebook::velox::core::PlanNode {
 public:
    MilvusMvccNode(const facebook::velox::core::PlanNodeId& id,
                   facebook::velox::core::PlanNodePtr source,
                   facebook::velox::column_index_t offset_channel,
                   std::shared_ptr<SegmentExecution> execution)
        : PlanNode(id),
          sources_{std::move(source)},
          offset_channel_(offset_channel),
          execution_(std::move(execution)),
          output_type_(sources_[0]->outputType()) {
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
        return "MilvusMvcc";
    }

    facebook::velox::column_index_t
    offsetChannel() const {
        return offset_channel_;
    }

    const std::shared_ptr<SegmentExecution>&
    execution() const {
        return execution_;
    }

 private:
    void
    addDetails(std::stringstream& stream) const override {
        stream << "query_ts=" << execution_->query_timestamp
               << ", ttl_ts=" << execution_->collection_ttl_timestamp;
    }

    std::vector<facebook::velox::core::PlanNodePtr> sources_;
    facebook::velox::column_index_t offset_channel_;
    std::shared_ptr<SegmentExecution> execution_;
    facebook::velox::RowTypePtr output_type_;
};

std::unique_ptr<facebook::velox::exec::Operator>
CreateMilvusMvccOperator(int32_t operator_id,
                         facebook::velox::exec::DriverCtx* driver_ctx,
                         const std::shared_ptr<const MilvusMvccNode>& plan_node);

}  // namespace milvus::velox_backend
