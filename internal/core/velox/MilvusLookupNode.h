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
#include "mmap/MilvusSegmentReader.h"
#include "velox/core/PlanNode.h"
#include "velox/exec/Operator.h"

namespace milvus::velox_backend {

// Physical column to materialize lazily via MilvusSegmentReader::Take.
struct LookupColumnSpec {
    std::string output_name;
    FieldId field_id;
    TargetType target_type;
    facebook::velox::TypePtr velox_type;
};

// Describes how each output channel of MilvusLookupNode is sourced:
// either forwarded zero-copy from an upstream input channel, or taken lazily
// from the segment via lookup_columns[index].
struct LookupOutputBinding {
    enum class Source {
        kPassThrough,
        kLookup,
    };

    Source source{Source::kPassThrough};
    // Input channel index when source == kPassThrough;
    // index into lookup_columns when source == kLookup.
    uint32_t index{0};
    std::string output_name;

    static LookupOutputBinding
    PassThrough(uint32_t input_channel, std::string name) {
        return {Source::kPassThrough, input_channel, std::move(name)};
    }

    static LookupOutputBinding
    Lookup(uint32_t lookup_idx, std::string name) {
        return {Source::kLookup, lookup_idx, std::move(name)};
    }
};

// Late-materialization Velox PlanNode:
// Reads __segment_offset from upstream filtered or vector-search batches and
// calls MilvusSegmentReader::Take() ONLY for surviving offsets, forwarding
// already-scanned pass-through columns zero-copy.
class MilvusLookupNode : public facebook::velox::core::PlanNode {
 public:
    MilvusLookupNode(const facebook::velox::core::PlanNodeId& id,
                     facebook::velox::core::PlanNodePtr source,
                     facebook::velox::column_index_t offset_channel,
                     std::shared_ptr<SegmentExecution> execution,
                     std::vector<LookupColumnSpec> lookup_columns,
                     std::vector<LookupOutputBinding> output_bindings);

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
        return "MilvusLookup";
    }

    facebook::velox::column_index_t
    offsetChannel() const {
        return offset_channel_;
    }

    const std::shared_ptr<SegmentExecution>&
    execution() const {
        return execution_;
    }

    const std::vector<LookupColumnSpec>&
    lookupColumns() const {
        return lookup_columns_;
    }

    const std::vector<LookupOutputBinding>&
    outputBindings() const {
        return output_bindings_;
    }

 private:
    void
    addDetails(std::stringstream& stream) const override;

    std::vector<facebook::velox::core::PlanNodePtr> sources_;
    facebook::velox::column_index_t offset_channel_;
    std::shared_ptr<SegmentExecution> execution_;
    std::vector<LookupColumnSpec> lookup_columns_;
    std::vector<LookupOutputBinding> output_bindings_;
    facebook::velox::RowTypePtr output_type_;
};

std::unique_ptr<facebook::velox::exec::Operator>
CreateMilvusLookupOperator(
    int32_t operator_id,
    facebook::velox::exec::DriverCtx* driver_ctx,
    const std::shared_ptr<const MilvusLookupNode>& plan_node);

}  // namespace milvus::velox_backend
