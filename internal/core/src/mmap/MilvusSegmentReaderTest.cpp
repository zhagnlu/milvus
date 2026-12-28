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
#include <arrow/api.h>
#include <gtest/gtest.h>
#include "common/OpContext.h"

namespace milvus {
namespace {
using Columns = MilvusRecordBatch::Columns;

// Model two independent cell boundaries and nonzero physical offsets.
struct TestValues {
    int64_t ids[6] = {0, 10, 20, 30, 40, 50};
    std::string_view names[6] = {"a", "b", "c", "d", "e", "f"};
    uint8_t valid = 0b111011;

    ValueView
    View(TargetType type, int64_t offset) const {
        if (type == TargetType::Int64) {
            return {type, ids, offset, sizeof(int64_t)};
        }
        return {type, names, offset, sizeof(std::string_view)};
    }
};

struct TestCursor : ScanCursor {
    TestValues values;
    TargetType type;
    int64_t pos;
    int64_t
    Position() const override {
        return pos;
    }
    void
    Seek(int64_t row) override {
        pos = row;
    }
    bool
    Next(int64_t n, ScanReadMode, ScanBatch* out) override {
        auto width = type == TargetType::Int64 ? 4 : 2;
        out->row_id_start = pos;
        out->size = std::min(n, width - pos % width);
        out->values = values.View(type, pos);
        out->validity = ValidityView::FromPacked(&values.valid).Subview(pos);
        pos += out->size;
        return true;
    }
};

struct TestTake : TakeResult {
    OwnedTakeData result;
    int64_t
    Size() const override {
        return result.size;
    }
    TargetType
    GetTargetType() const override {
        return result.values.target_type;
    }
    DataType
    GetDataType() const override {
        return GetTargetType() == TargetType::Int64 ? DataType::INT64
                                                    : DataType::VARCHAR;
    }
    bool
    IsOwned() const override {
        return true;
    }
    OwnedTakeData
    GetOwn() const override {
        return result;
    }
    TakeItemState
    PrepareItem(int64_t, bool) const override {
        return {};
    }
    const void*
    FixedValueAt(int64_t, TakeItemState&) const override {
        return nullptr;
    }
    std::string_view
    StringViewAt(int64_t, TakeItemState&) const override {
        return {};
    }
    std::string_view
    JsonViewAt(int64_t, TakeItemState&) const override {
        return {};
    }
    ArrayView
    ArrayAt(int64_t, TakeItemState&) const override {
        return {};
    }
};

struct TestColumn : ColumnInterface {
    mutable std::weak_ptr<void> last_owner;
    bool fail = false;
    bool throw_on_take = false;
    bool
    IsNullable() const override {
        return true;
    }
    size_t
    NumRows() const override {
        return 6;
    }
    bool
    CoversRowPrefix(OpContext*, size_t n) const override {
        return n <= NumRows();
    }
    bool
    CellsLoaded(const int64_t*, int64_t) const override {
        return true;
    }
    void
    InitGetter(OpContext*, GetterPinPolicy, AnyGetter) const override {
    }
    ScanResult
    Scan(OpContext*, const ScanOptions& opts) const override {
        if (fail) {
            return nullptr;
        }
        auto cursor = std::make_unique<TestCursor>();
        cursor->pos = opts.start_offset;
        cursor->type = opts.target_type;
        return cursor;
    }
    TakeResultPtr
    Take(OpContext*, TakeOptions opts) const override {
        if (fail) {
            return nullptr;
        }
        if (throw_on_take) {
            ThrowInfo(ErrorCode::FileReadFailed, "injected read failure");
        }
        AssertInfo(opts.offsets.size <= 6, "test batch too large");
        TestValues source;
        auto values = std::make_shared<TestValues>();
        last_owner = values;
        values->valid = 0;
        for (int64_t i = 0; i < opts.offsets.size; ++i) {
            auto row = opts.offsets[i];
            values->ids[i] = source.ids[row];
            values->names[i] = source.names[row];
            values->valid |= ((source.valid >> row) & 1) << i;
        }
        auto take = std::make_unique<TestTake>();
        take->result = {values->View(opts.target_type, 0),
                        ValidityView::FromPacked(&values->valid),
                        values,
                        opts.offsets.size,
                        {}};
        return take;
    }
};

TEST(MilvusSegmentReaderTest, ArrowBatchRetainsOriginalBuffers) {
    auto array = std::make_shared<arrow::NullArray>(3);
    auto input = arrow::RecordBatch::Make(
        arrow::schema({arrow::field("nullable", arrow::null())}), 3, {array});
    std::weak_ptr<arrow::RecordBatch> weak = input;
    {
        auto batch = MilvusRecordBatch::FromArrow(std::move(input));
        EXPECT_EQ(batch.num_rows, 3);
        const auto& retained =
            std::get<std::shared_ptr<arrow::RecordBatch>>(batch.data);
        EXPECT_EQ(retained, weak.lock());
        EXPECT_EQ(retained->column(0), array);
    }
    EXPECT_TRUE(weak.expired());
}

TEST(MilvusSegmentReaderTest, AlignsSlicesAndPackedNulls) {
    TestColumn a, b;
    MilvusSegmentReader reader(
        nullptr, 6, {{a, TargetType::Int64}, {b, TargetType::StringView}});
    for (int64_t limit = 1; limit <= 6; ++limit) {
        int64_t next = 1;
        reader.Scan(
            1, 5, limit, [&](int64_t start, const MilvusRecordBatch& batch) {
                EXPECT_EQ(start, next);
                EXPECT_LE(batch.num_rows, limit);
                const auto& cols = std::get<Columns>(batch.data);
                for (int64_t i = 0; i < batch.num_rows; ++i, ++next) {
                    EXPECT_EQ(cols[0].validity[i], next != 2);
                    EXPECT_EQ(cols[1].validity[i], next != 2);
                    if (next != 2) {
                        EXPECT_EQ(cols[0].values.data_as<int64_t>()[i],
                                  next * 10);
                        EXPECT_EQ(cols[1].values.data_as<std::string_view>()[i],
                                  TestValues{}.names[next]);
                    }
                }
            });
        EXPECT_EQ(next, 6);
    }
}

TEST(MilvusSegmentReaderTest, PullUnevenBatchesAndRejectReplay) {
    TestColumn a, b;
    MilvusSegmentReader reader(
        nullptr, 6, {{a, TargetType::Int64}, {b, TargetType::StringView}});
    auto cursor = reader.OpenScan(1, 5);
    int64_t next = 1;
    int calls = 0;
    for (int limit : {5, 1, 4, 1, 2, 3}) {
        const auto before = calls;
        const bool more = cursor.NextBatch(
            limit, [&](int64_t row, const MilvusRecordBatch& batch) {
                ++calls;
                EXPECT_EQ(row, next);
                EXPECT_LE(batch.num_rows, limit);
                const auto& cols = std::get<Columns>(batch.data);
                for (int i = 0; i < batch.num_rows; ++i, ++next) {
                    EXPECT_EQ(cols[0].validity[i], next != 2);
                    EXPECT_EQ(cols[1].values.data_as<std::string_view>()[i],
                              TestValues{}.names[next]);
                    EXPECT_EQ(cols[0].values.data_as<int64_t>()[i], next * 10);
                }
            });
        EXPECT_EQ(calls - before, more ? 1 : 0);
    }
    EXPECT_EQ(next, 6);
    auto reject = [](int64_t, const MilvusRecordBatch&) { FAIL(); };
    EXPECT_FALSE(cursor.NextBatch(1, reject));
    EXPECT_FALSE(reader.OpenScan(6, 0).NextBatch(1, reject));
    auto failed = reader.OpenScan(0, 3);
    EXPECT_THROW(
        failed.NextBatch(2,
                         [](int64_t, const MilvusRecordBatch&) {
                             throw std::runtime_error("consumer failed");
                         }),
        std::runtime_error);
    EXPECT_THROW(failed.NextBatch(2, reject), SegcoreError);
}

TEST(MilvusSegmentReaderTest, OrderedOwnedTake) {
    TestColumn a, b;
    MilvusSegmentReader reader(
        nullptr, 6, {{a, TargetType::Int64}, {b, TargetType::StringView}});
    {
        int32_t rows[] = {5, 2, 1, 5};
        auto batch = reader.Take(OffsetView::From(rows, 4));
        const auto& cols = std::get<Columns>(batch.data);
        ASSERT_EQ(batch.num_rows, 4);
        EXPECT_FALSE(a.last_owner.expired());
        for (int i = 0; i < 4; ++i) {
            EXPECT_EQ(cols[0].validity[i], i != 1);
            EXPECT_EQ(cols[1].validity[i], i != 1);
            if (i != 1) {
                EXPECT_EQ(cols[0].values.data_as<int64_t>()[i], 10 * rows[i]);
                EXPECT_EQ(cols[1].values.data_as<std::string_view>()[i],
                          TestValues{}.names[rows[i]]);
            }
        }
    }
    EXPECT_TRUE(a.last_owner.expired());
    EXPECT_TRUE(b.last_owner.expired());
}

TEST(MilvusSegmentReaderTest,
     PropagatesBackendFailureAndReleasesEarlierColumn) {
    TestColumn a, b;
    b.throw_on_take = true;
    MilvusSegmentReader reader(
        nullptr, 6, {{a, TargetType::Int64}, {b, TargetType::StringView}});
    int64_t row = 2;
    try {
        reader.Take(OffsetView::From(&row, 1));
        FAIL();
    } catch (const SegcoreError& error) {
        EXPECT_EQ(error.get_error_code(), ErrorCode::FileReadFailed);
    }
    EXPECT_TRUE(a.last_owner.expired());
}

TEST(MilvusSegmentReaderTest, CancellationStopsScanAndTake) {
    folly::CancellationSource source;
    OpContext ctx(source.getToken());
    TestColumn col;
    MilvusSegmentReader reader(&ctx, 6, {{col, TargetType::Int64}});
    int visits = 0;
    try {
        reader.Scan(0, 6, 2, [&](int64_t, const MilvusRecordBatch&) {
            ++visits;
            source.requestCancellation();
        });
        FAIL();
    } catch (const SegcoreError& error) {
        EXPECT_EQ(error.get_error_code(), ErrorCode::FollyCancel);
    }
    EXPECT_EQ(visits, 1);
    col.throw_on_take = true;
    int64_t row = 1;
    try {
        reader.Take(OffsetView::From(&row, 1));
        FAIL();
    } catch (const SegcoreError& error) {
        EXPECT_EQ(error.get_error_code(), ErrorCode::FollyCancel);
    }
}

TEST(MilvusSegmentReaderTest, SnapshotBoundsAndPartialFailure) {
    TestColumn a, b;
    MilvusSegmentReader reader(
        nullptr, 4, {{a, TargetType::Int64}, {b, TargetType::StringView}});
    auto reject = [](int64_t, const MilvusRecordBatch&) { FAIL(); };
    reader.Scan(4, 0, 1, reject);
    EXPECT_EQ(reader.Take({}).num_rows, 0);
    EXPECT_THROW(reader.Scan(3, 2, 1, reject), SegcoreError);
    int64_t row = 4;
    EXPECT_THROW(reader.Take(OffsetView::From(&row, 1)), SegcoreError);
    b.fail = true;
    row = 1;
    EXPECT_THROW(reader.Scan(0, 1, 1, reject), SegcoreError);
    EXPECT_THROW(reader.Take(OffsetView::From(&row, 1)), SegcoreError);
    EXPECT_TRUE(a.last_owner.expired());
}
}  // namespace
}  // namespace milvus
