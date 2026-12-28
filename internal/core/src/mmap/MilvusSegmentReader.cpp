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

#include "mmap/MilvusSegmentReader.h"

#include <algorithm>
#include <arrow/record_batch.h>
#include "common/OpContext.h"

namespace milvus {
namespace {
void
CheckCancelled(const OpContext* ctx) {
    if (ctx && ctx->cancellation_token.isCancellationRequested()) {
        ThrowInfo(ErrorCode::FollyCancel, "segment read cancelled");
    }
}
}  // namespace

MilvusRecordBatch
MilvusRecordBatch::FromArrow(std::shared_ptr<arrow::RecordBatch> batch) {
    AssertInfo(batch != nullptr, "missing Arrow record batch");
    return {batch->num_rows(), std::move(batch)};
}

MilvusSegmentReader::MilvusSegmentReader(OpContext* ctx,
                                         int64_t rows,
                                         std::vector<Field> fields)
    : ctx_(ctx), rows_(rows), fields_(std::move(fields)) {
    AssertInfo(rows >= 0 && !fields_.empty(),
               "invalid segment reader projection");
    for (const auto& field : fields_) {
        AssertInfo(field.target != TargetType::None &&
                       field.column.CoversRowPrefix(ctx_, rows_),
                   "projected column must cover the snapshot and supply data");
    }
}

void
MilvusSegmentReader::Scan(int64_t start,
                          int64_t count,
                          int64_t batch_size,
                          const Visitor& visit) const {
    AssertInfo(batch_size > 0 && visit, "invalid scan batch size or visitor");
    auto cursor = OpenScan(start, count);
    while (cursor.NextBatch(batch_size, visit)) {
    }
}

MilvusSegmentReader::SegmentBatchCursor
MilvusSegmentReader::OpenScan(int64_t start,
                              int64_t count,
                              ScanPinPolicy pin_policy) const {
    AssertInfo(
        start >= 0 && start <= rows_ && count >= 0 && count <= rows_ - start,
        "invalid segment scan range");
    return SegmentBatchCursor(*this, start, count, pin_policy);
}

MilvusSegmentReader::SegmentBatchCursor::SegmentBatchCursor(
    const MilvusSegmentReader& reader,
    int64_t start,
    int64_t count,
    ScanPinPolicy pin_policy)
    : ctx_(reader.ctx_),
      start_(start),
      remaining_(count),
      pin_policy_(pin_policy),
      streams_(reader.fields_.size()),
      output_{0, MilvusRecordBatch::Columns(reader.fields_.size())} {
    if (!count) {
        return;
    }
    for (size_t i = 0; i < reader.fields_.size(); ++i) {
        const auto& field = reader.fields_[i];
        streams_[i].target = field.target;
        CheckCancelled(ctx_);
        streams_[i].cursor = field.column.Scan(
            ctx_, ScanOptions::ForData(start, field.target, pin_policy_));
        AssertInfo(streams_[i].cursor, "cannot open scan for column {}", i);
    }
}

bool
MilvusSegmentReader::SegmentBatchCursor::NextBatch(int64_t max_rows,
                                                   const Visitor& visit) {
    AssertInfo(ready_ && max_rows > 0 && visit,
               "invalid or failed scan cursor");
    if (!remaining_) {
        return false;
    }
    // If any column advances and the read or consumer fails, never replay it.
    ready_ = false;
    auto& columns = std::get<MilvusRecordBatch::Columns>(output_.data);
    const auto limit = std::min(remaining_, max_rows);
    output_.num_rows = limit;
    for (size_t i = 0; i < streams_.size(); ++i) {
        auto& [cursor, batch, used, target] = streams_[i];
        // A longer column keeps its current batch until all slices are
        // consumed. Advancing the cursor earlier invalidates its views.
        if (used == batch.size) {
            CheckCancelled(ctx_);
            batch = {};
            used = 0;
            const bool ok =
                cursor->Next(limit, ScanReadMode::DataAndValidity, &batch);
            AssertInfo(ok && batch.row_id_start == start_ && batch.size > 0 &&
                           batch.size <= limit && !batch.data_skipped &&
                           batch.row_ids.empty() && !batch.values.empty() &&
                           batch.values.target_type == target,
                       "invalid dense scan for column {} at row {}",
                       i,
                       start_);
        }
        output_.num_rows = std::min(output_.num_rows, batch.size - used);
        columns[i].values = batch.values;
        columns[i].values.offset += used;
        columns[i].validity = batch.validity.Subview(used);
        // Only propagate batch.owner under ResultOwned so that StringOwner/
        // JsonOwner under CursorOwned (whose internal PinnedScanInput is null)
        // never masquerades as a self-contained pin.
        columns[i].owner =
            (pin_policy_ == ScanPinPolicy::ResultOwned) ? batch.owner : nullptr;
    }
    CheckCancelled(ctx_);
    visit(start_, output_);
    for (auto& stream : streams_) {
        stream.used += output_.num_rows;
    }
    remaining_ -= output_.num_rows;
    start_ += output_.num_rows;
    ready_ = true;
    return true;
}

MilvusRecordBatch
MilvusSegmentReader::Take(OffsetView offsets) const {
    AssertInfo(offsets.size >= 0 && (!offsets.size || offsets.data),
               "invalid segment offsets");
    for (int64_t i = 0; i < offsets.size; ++i) {
        if (i % 4096 == 0) {
            CheckCancelled(ctx_);
        }
        auto row = offsets.AtUnchecked(i);
        AssertInfo(row >= 0 && row < rows_, "row {} outside snapshot", row);
    }
    MilvusRecordBatch::Columns columns(fields_.size());
    for (size_t i = 0; i < fields_.size(); ++i) {
        const auto& field = fields_[i];
        if (!offsets.size) {
            columns[i].values.target_type = field.target;
            continue;
        }
        CheckCancelled(ctx_);
        auto take = field.column.Take(ctx_, TakeOptions{offsets, field.target});
        AssertInfo(take && take->Size() == offsets.size,
                   "invalid take length for column {}",
                   i);
        auto owned = take->GetOwn();
        AssertInfo(owned.size == offsets.size && owned.owner &&
                       !owned.values.empty() &&
                       owned.values.target_type == field.target &&
                       !owned.data_skipped,
                   "invalid dense take for column {}",
                   i);
        columns[i] = {owned.values, owned.validity, std::move(owned.owner)};
    }
    CheckCancelled(ctx_);
    return {offsets.size, std::move(columns)};
}

}  // namespace milvus
