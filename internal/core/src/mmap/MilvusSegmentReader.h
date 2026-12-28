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

#include "mmap/ColumnInterface.h"

namespace arrow {
class RecordBatch;
}

namespace milvus {

// A native scan view is valid only during the visitor. Take retains each
// column's owned buffers. Arrow sources may pass through their batch intact.
struct MilvusRecordBatch {
    struct Column {
        ValueView values;
        ValidityView validity;
        std::shared_ptr<void> owner;
    };
    using Columns = std::vector<Column>;
    static MilvusRecordBatch
    FromArrow(std::shared_ptr<arrow::RecordBatch> batch);

    int64_t num_rows;
    std::variant<Columns, std::shared_ptr<arrow::RecordBatch>> data;
};

// Bind columns from one read snapshot in projection order. The caller holds
// the snapshot, columns and context throughout the synchronous read.
class MilvusSegmentReader {
 public:
    struct Field {
        const ColumnInterface& column;
        TargetType target;
    };

    using Visitor = std::function<void(int64_t, const MilvusRecordBatch&)>;

    MilvusSegmentReader(OpContext* ctx,
                        int64_t rows,
                        std::vector<Field> fields);

    // One range per cursor. Under CursorOwned, borrowed views expire when the
    // visitor returns. Under ResultOwned, each native Column retains its
    // underlying PinWrapper/buffer owner so downstream consumers (e.g. Velox
    // BufferView) can safely borrow memory without copying.
    // The snapshot, columns and context must outlive the cursor.
    class SegmentBatchCursor {
     public:
        bool
        NextBatch(int64_t max_rows, const Visitor& visit);

     private:
        friend class MilvusSegmentReader;
        struct Stream {
            ScanResult cursor;
            ScanBatch batch;
            int64_t used = 0;
            TargetType target;
        };
        SegmentBatchCursor(const MilvusSegmentReader& reader,
                           int64_t start,
                           int64_t count,
                           ScanPinPolicy pin_policy);
        OpContext* ctx_;
        int64_t start_;
        int64_t remaining_;
        ScanPinPolicy pin_policy_;
        bool ready_ = true;
        std::vector<Stream> streams_;
        MilvusRecordBatch output_;
    };

    SegmentBatchCursor
    OpenScan(int64_t start,
             int64_t count,
             ScanPinPolicy pin_policy = ScanPinPolicy::CursorOwned) const;

    // Visits contiguous slices with their absolute segment row start.
    void
    Scan(int64_t start,
         int64_t count,
         int64_t batch_size,
         const Visitor& visit) const;

    // One bounded batch in input order, including repeated offsets.
    MilvusRecordBatch
    Take(OffsetView offsets) const;

 private:
    OpContext* ctx_;
    int64_t rows_;
    std::vector<Field> fields_;
};

}  // namespace milvus
