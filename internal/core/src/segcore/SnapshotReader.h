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

#include "mmap/MilvusSegmentReader.h"
#include "segcore/SegmentInterface.h"

namespace milvus::segcore {

struct ReaderProjection {
    FieldId field;
    TargetType target;
};

// The caller holds its request lease, snapshot and context through the last
// Scan/Take. GetColumn returns a borrow from the immutable published state.
// Missing or suffix-only columns require the existing execution path.
inline std::optional<MilvusSegmentReader>
TryBindSegmentReader(OpContext* ctx,
                     const SegmentReadSnapshot& snapshot,
                     std::span<const ReaderProjection> projection) {
    const auto rows = snapshot.get_row_count();
    if (projection.empty() || rows < 0) {
        return std::nullopt;
    }
    std::vector<MilvusSegmentReader::Field> fields;
    fields.reserve(projection.size());
    for (auto [id, target] : projection) {
        const auto* column = snapshot.GetColumn(id);
        if (!column || target == TargetType::None ||
            !column->CoversRowPrefix(ctx, rows)) {
            return std::nullopt;
        }
        fields.push_back({*column, target});
    }
    return MilvusSegmentReader(ctx, rows, std::move(fields));
}

}  // namespace milvus::segcore
