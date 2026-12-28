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

#include "VeloxVectorAdapter.h"

#include <arrow/api.h>
#include <gtest/gtest.h>
#include "mmap/ChunkedColumn.h"
#include "mmap/MilvusSegmentReader.h"
#include "segcore/SnapshotReader.h"
#include "test_utils/cachinglayer_test_utils.h"
#include "velox/core/Expressions.h"
#include "velox/expression/Expr.h"
#include "velox/expression/EvalCtx.h"
#include "velox/vector/FlatVector.h"

namespace milvus::velox_backend {
namespace {
namespace v = facebook::velox;
using Columns = MilvusRecordBatch::Columns;

class VeloxVectorAdapterTest : public testing::Test {
 protected:
    static void
    SetUpTestSuite() {
        if (!v::memory::MemoryManager::testInstance()) {
            v::memory::MemoryManager::initialize({});
        }
    }
    std::shared_ptr<v::memory::MemoryPool> pool =
        v::memory::memoryManager()->addLeafPool();
};

TEST_F(VeloxVectorAdapterTest, RawScanAndTakeFeedExprSet) {
    int32_t data[] = {10, 20, 30, 40};
    std::vector<std::unique_ptr<Chunk>> chunks;
    for (int i : {0, 2}) {
        chunks.push_back(std::make_unique<FixedWidthChunk>(
            2,
            1,
            reinterpret_cast<char*>(data + i),
            2 * sizeof(int32_t),
            sizeof(int32_t),
            false,
            std::make_shared<ChunkMmapGuard>(nullptr, 0, "")));
    }
    auto translator = std::make_unique<TestChunkTranslator>(
        std::vector<int64_t>{2, 2}, "expr_input", std::move(chunks));
    auto slot = cachinglayer::Manager::GetInstance().CreateCacheSlot<Chunk>(
        std::move(translator), nullptr);
    FieldMeta meta(
        FieldName("id"), FieldId(101), DataType::INT32, false, std::nullopt);
    struct Snapshot : segcore::SegmentReadSnapshot {
        std::shared_ptr<ColumnInterface> column;
        int64_t
        get_row_count() const override {
            return 4;
        }
        std::pair<std::shared_ptr<ColumnInterface>, FieldSkipMetricsView>
        GetDataScanResources(FieldId id) const override {
            return {id == FieldId(101) ? column : nullptr, {}};
        }
        std::shared_ptr<const IStructElementOffsets>
        GetStructElementOffsets(FieldId) const override {
            return nullptr;
        }
    } snapshot;
    snapshot.column = std::make_shared<ChunkedColumn>(std::move(slot), meta);
    const segcore::ReaderProjection missing[] = {
        {FieldId(102), TargetType::Int32}};
    EXPECT_FALSE(segcore::TryBindSegmentReader(nullptr, snapshot, missing));
    const segcore::ReaderProjection fields[] = {
        {FieldId(101), TargetType::Int32}};
    auto reader = segcore::TryBindSegmentReader(nullptr, snapshot, fields);
    ASSERT_TRUE(reader);
    std::vector<v::RowVectorPtr> batches;
    // Split boundaries need not coincide with physical cell boundaries.
    for (auto [start, count] :
         std::vector<std::pair<int64_t, int64_t>>{{1, 2}, {3, 0}, {3, 1}}) {
        auto cursor = reader->OpenScan(start, count);
        int64_t next = start;
        while (cursor.NextBatch(
            2, [&](int64_t row, const MilvusRecordBatch& batch) {
                EXPECT_EQ(row, next);
                next += batch.num_rows;
                batches.push_back(VeloxVectorAdapter::Convert(batch, *pool));
            })) {
        }
        EXPECT_EQ(next, start + count);
    }
    int64_t offsets[]{3, 0, 3};
    batches.push_back(VeloxVectorAdapter::Convert(
        reader->Take(OffsetView::From(offsets, 3)), *pool));

    auto query = v::core::QueryCtx::create();
    v::core::ExecCtx exec(pool.get(), query.get());
    auto field =
        std::make_shared<v::core::FieldAccessTypedExpr>(v::INTEGER(), "c0");
    v::exec::ExprSet exprs({field}, &exec);
    std::vector<int32_t> actual;
    for (const auto& rows : batches) {
        v::exec::EvalCtx ctx(&exec, &exprs, rows.get());
        std::vector<v::VectorPtr> result;
        exprs.eval(v::SelectivityVector(rows->size()), ctx, result);
        ASSERT_EQ(result.size(), 1);
        for (int i = 0; i < rows->size(); ++i) {
            actual.push_back(result[0]->asFlatVector<int32_t>()->valueAt(i));
        }
    }
    EXPECT_EQ(actual, (std::vector<int32_t>{20, 30, 40, 40, 10, 40}));
}

TEST_F(VeloxVectorAdapterTest, BorrowedSlicesSurviveSourceMutation) {
    int64_t ids[]{-1, 11, 12, 13};
    std::string text(48, 'x');
    std::string_view names[]{text, "", "ignored"};
    bool valid[]{true, true, false};
    uint8_t bits = 0b1010;
    Columns cols{{{TargetType::Int64, ids, 1, sizeof(int64_t)},
                  ValidityView::FromPacked(&bits).Subview(1),
                  {}},
                 {{TargetType::StringView, names, 0, sizeof(std::string_view)},
                  ValidityView::FromExpanded(valid),
                  {}}};
    auto rows = VeloxVectorAdapter::Convert({3, std::move(cols)}, *pool);
    ids[1] = -1;
    bits = 0;
    text[0] = 'z';
    auto* numbers = rows->childAt(0)->asFlatVector<int64_t>();
    auto* strings = rows->childAt(1)->asFlatVector<v::StringView>();
    ASSERT_EQ(rows->size(), 3);
    EXPECT_EQ(numbers->valueAt(0), 11);
    EXPECT_TRUE(numbers->isNullAt(1));
    EXPECT_EQ(numbers->valueAt(2), 13);
    EXPECT_EQ(strings->valueAt(0).str(), std::string(48, 'x'));
    EXPECT_FALSE(strings->isNullAt(1));
    EXPECT_EQ(strings->valueAt(1).size(), 0);
    EXPECT_TRUE(strings->isNullAt(2));
}

TEST_F(VeloxVectorAdapterTest, ArrowSliceWithNulls) {
    arrow::Int32Builder builder;
    ASSERT_TRUE(builder.Append(30).ok());
    ASSERT_TRUE(builder.AppendNull().ok());
    ASSERT_TRUE(builder.Append(42).ok());
    auto array = builder.Finish().ValueOrDie();
    auto source = arrow::RecordBatch::Make(
        arrow::schema({arrow::field("id", arrow::int32())}), 3, {array});
    auto rows = VeloxVectorAdapter::Convert(
        MilvusRecordBatch::FromArrow(source->Slice(1)), *pool);
    source.reset();
    array.reset();
    ASSERT_EQ(rows->size(), 2);
    EXPECT_EQ(rows->type()->asRow().nameOf(0), "id");
    auto* ids = rows->childAt(0)->asFlatVector<int32_t>();
    EXPECT_TRUE(ids->isNullAt(0));
    EXPECT_EQ(ids->valueAt(1), 42);
}

TEST_F(VeloxVectorAdapterTest, EmptyAndUnsupported) {
    Columns cols(1);
    cols[0].values.target_type = TargetType::Bool;
    EXPECT_EQ(VeloxVectorAdapter::Convert({0, cols}, *pool)->size(), 0);
    cols[0].values.target_type = TargetType::ArrayView;
    EXPECT_THROW(VeloxVectorAdapter::Convert({0, cols}, *pool),
                 v::VeloxException);
    EXPECT_THROW(VeloxVectorAdapter::Convert({INT64_MAX, cols}, *pool),
                 v::VeloxException);
}

TEST_F(VeloxVectorAdapterTest, ZeroCopyNumericAndPinLifetime) {
    alignas(64) int64_t values[4] = {100, 200, 300, 400};
    bool pin_released = false;
    int sentinel = 0;
    auto pin = std::shared_ptr<void>(
        &sentinel, [&pin_released](void*) { pin_released = true; });

    Columns cols{{{TargetType::Int64, values, 0, sizeof(int64_t)}, {}, pin}};
    auto rows = VeloxVectorAdapter::Convert({4, std::move(cols)}, *pool);
    pin.reset();

    // Pin must remain alive while the zero-copy FlatVector holds BufferView.
    EXPECT_FALSE(pin_released);
    rows->validate({});
    auto* flat = rows->childAt(0)->asFlatVector<int64_t>();
    ASSERT_NE(flat, nullptr);
    EXPECT_EQ(flat->rawValues(), values);
    EXPECT_TRUE(flat->values()->isView());
    EXPECT_EQ(flat->valueAt(0), 100);
    EXPECT_EQ(flat->valueAt(3), 400);

    // Dropping the RowVector must release the BufferView and drop the pin.
    rows.reset();
    EXPECT_TRUE(pin_released);
}

TEST_F(VeloxVectorAdapterTest, ZeroCopyResultOwnedScanBorrowsChunkMemory) {
    alignas(64) int64_t data[4] = {10, 20, 30, 40};
    std::vector<std::unique_ptr<Chunk>> chunks;
    chunks.push_back(std::make_unique<FixedWidthChunk>(
        4,
        1,
        reinterpret_cast<char*>(data),
        4 * sizeof(int64_t),
        sizeof(int64_t),
        /*nullable=*/false,
        std::make_shared<ChunkMmapGuard>(nullptr, 0, "")));
    auto translator = std::make_unique<TestChunkTranslator>(
        std::vector<int64_t>{4}, "zero_copy_scan", std::move(chunks));
    auto slot = cachinglayer::Manager::GetInstance().CreateCacheSlot<Chunk>(
        std::move(translator), nullptr);
    FieldMeta meta(
        FieldName("v"), FieldId(101), DataType::INT64, false, std::nullopt);
    auto column = std::make_shared<ChunkedColumn>(std::move(slot), meta);
    MilvusSegmentReader reader(
        nullptr, 4, {{*column, TargetType::Int64}});

    auto cursor = reader.OpenScan(0, 4, ScanPinPolicy::ResultOwned);
    v::RowVectorPtr batch_vec;
    ASSERT_TRUE(cursor.NextBatch(
        4, [&](int64_t /*row*/, const MilvusRecordBatch& batch) {
            batch_vec = VeloxVectorAdapter::Convert(batch, *pool);
        }));
    batch_vec->validate({});
    auto* flat = batch_vec->childAt(0)->asFlatVector<int64_t>();
    ASSERT_NE(flat, nullptr);
    EXPECT_EQ(flat->rawValues(), data);
    EXPECT_TRUE(flat->values()->isView());
    EXPECT_EQ(flat->valueAt(2), 30);
}

TEST_F(VeloxVectorAdapterTest, ZeroCopyStringRetainsPinWithoutPayloadCopy) {
    // Contiguous backing buffer (mirrors StringChunk layout).
    std::string backing(96, ' ');
    std::fill_n(backing.data(), 48, 'a');
    std::fill_n(backing.data() + 48, 48, 'b');
    std::string_view views[2] = {
        std::string_view(backing.data(), 48),
        std::string_view(backing.data() + 48, 48)};
    bool pin_released = false;
    int sentinel = 0;
    auto pin = std::shared_ptr<void>(
        &sentinel, [&pin_released](void*) { pin_released = true; });

    Columns cols{{{TargetType::StringView, views, 0, sizeof(std::string_view)},
                  {},
                  pin}};
    auto rows = VeloxVectorAdapter::Convert({2, std::move(cols)}, *pool);
    pin.reset();

    EXPECT_FALSE(pin_released);
    // FlatVector<StringView>::validate() verifies every non-inline StringView
    // points inside one of stringBuffers_'s [start, start + size) spans.
    rows->validate({});
    auto* flat = rows->childAt(0)->asFlatVector<v::StringView>();
    ASSERT_NE(flat, nullptr);
    // Out-of-line StringView pointers point directly into the pinned payload.
    EXPECT_EQ(flat->valueAt(0).data(), backing.data());
    EXPECT_EQ(flat->valueAt(1).data(), backing.data() + 48);

    rows.reset();
    EXPECT_TRUE(pin_released);
}

TEST_F(VeloxVectorAdapterTest, ZeroCopyArrowZeroOffsetSkipsConcatenate) {
    arrow::Int64Builder builder;
    ASSERT_TRUE(builder.AppendValues({7, 8, 9, 10}).ok());
    auto array =
        std::static_pointer_cast<arrow::Int64Array>(builder.Finish().ValueOrDie());
    const int64_t* raw_arrow_ptr = array->raw_values();
    auto source = arrow::RecordBatch::Make(
        arrow::schema({arrow::field("id", arrow::int64())}), 4, {array});

    auto rows =
        VeloxVectorAdapter::Convert(MilvusRecordBatch::FromArrow(source), *pool);
    auto* flat = rows->childAt(0)->asFlatVector<int64_t>();
    ASSERT_NE(flat, nullptr);
    EXPECT_EQ(flat->rawValues(), raw_arrow_ptr);
    EXPECT_EQ(flat->valueAt(3), 10);
}
}  // namespace
}  // namespace milvus::velox_backend
