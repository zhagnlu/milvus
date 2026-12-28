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
#include "velox/vector/ComplexVector.h"

namespace milvus {
namespace velox_backend {
// Adapts MilvusRecordBatch columns into Velox vectors.
// - When a column retains a refcounted owner (e.g. ScanPinPolicy::ResultOwned
//   PinWrapper<Chunk*> or OwnedTakeData), wraps aligned numeric buffers,
//   packed validity bitmaps, and string/JSON backing pins via zero-copy
//   facebook::velox::BufferView so PinWrapper stays alive until Velox drops
//   the last reference to the buffer.
// - When a column has no owner (borrowed transient view), materializes a copy
//   into the caller's memory pool so the vector outlives the visitor safely.
// - For Arrow batches, skips arrow::Concatenate on zero-offset columns.
class VeloxVectorAdapter {
 public:
    static facebook::velox::VectorPtr
    ConvertColumn(const MilvusRecordBatch::Column& col,
                  int32_t size,
                  facebook::velox::memory::MemoryPool& pool);

    static facebook::velox::RowVectorPtr
    Convert(const MilvusRecordBatch& batch,
            facebook::velox::memory::MemoryPool& pool);
};
}  // namespace velox_backend
}  // namespace milvus
