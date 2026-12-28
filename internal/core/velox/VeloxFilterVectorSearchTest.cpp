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

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "MilvusConnector.h"
#include "MilvusTaskRunner.h"
#include "MilvusVectorSearchNode.h"
#include "MilvusVeloxPlanTranslator.h"
#include "common/Chunk.h"
#include "common/Schema.h"
#include "expr/ITypeExpr.h"
#include "knowhere/comp/brute_force.h"
#include "knowhere/comp/index_param.h"
#include "knowhere/dataset.h"
#include "mmap/ChunkedColumn.h"
#include "pb/plan.pb.h"
namespace milvus::proto::plan {
class PercentileScan;
}
#include "plan/PlanNode.h"
#include "query/PlanImpl.h"
#include "query/PlanNode.h"
#include "segcore/SegmentInterface.h"
#include "test_utils/cachinglayer_test_utils.h"
#include "velox/core/Expressions.h"
#include "velox/vector/FlatVector.h"

namespace milvus::velox_backend {
namespace {
namespace v = facebook::velox;

// Helper to build a multi-chunk FixedWidthChunk-backed ChunkedColumn.
template <typename T>
std::shared_ptr<ColumnInterface>
MakeFixedChunkedColumn(const FieldMeta& meta,
                       const std::vector<T>& values,
                       const std::vector<bool>* valid,
                       int64_t chunk_rows,
                       std::vector<std::vector<uint8_t>>& backing_storage) {
    std::vector<std::unique_ptr<Chunk>> chunks;
    std::vector<int64_t> chunk_sizes;
    const int64_t n = static_cast<int64_t>(values.size());
    const bool nullable = (valid != nullptr);
    for (int64_t start = 0; start < n; start += chunk_rows) {
        const int64_t count = std::min(chunk_rows, n - start);
        const size_t bitmap_bytes =
            nullable ? static_cast<size_t>((count + 7) / 8) : 0;
        const size_t total_bytes =
            bitmap_bytes + static_cast<size_t>(count) * sizeof(T);
        backing_storage.emplace_back(total_bytes, 0);
        auto& buf = backing_storage.back();
        if (nullable) {
            for (int64_t i = 0; i < count; ++i) {
                if ((*valid)[static_cast<size_t>(start + i)]) {
                    buf[static_cast<size_t>(i / 8)] |=
                        static_cast<uint8_t>(1u << (i % 8));
                }
            }
        }
        std::memcpy(buf.data() + bitmap_bytes,
                    values.data() + start,
                    static_cast<size_t>(count) * sizeof(T));
        chunks.push_back(std::make_unique<FixedWidthChunk>(
            static_cast<int32_t>(count),
            1,
            reinterpret_cast<char*>(buf.data()),
            total_bytes,
            sizeof(T),
            nullable,
            std::make_shared<ChunkMmapGuard>(nullptr, 0, "")));
        chunk_sizes.push_back(count);
    }
    auto translator = std::make_unique<TestChunkTranslator>(
        std::move(chunk_sizes),
        "velox_fvs_" + meta.get_name().get(),
        std::move(chunks));
    auto slot = cachinglayer::Manager::GetInstance().CreateCacheSlot<Chunk>(
        std::move(translator), nullptr);
    return std::make_shared<ChunkedColumn>(std::move(slot), meta);
}

// Helper to build a multi-chunk StringChunk-backed ChunkedColumn (for JSON/VARCHAR).
std::shared_ptr<ColumnInterface>
MakeStringChunkedColumn(const FieldMeta& meta,
                        const std::vector<std::string>& values,
                        int64_t chunk_rows,
                        std::vector<std::vector<uint8_t>>& backing_storage) {
    std::vector<std::unique_ptr<Chunk>> chunks;
    std::vector<int64_t> chunk_sizes;
    const int64_t n = static_cast<int64_t>(values.size());
    for (int64_t start = 0; start < n; start += chunk_rows) {
        const int64_t count = std::min(chunk_rows, n - start);
        const size_t offsets_bytes =
            static_cast<size_t>(count + 1) * sizeof(uint32_t);
        size_t data_bytes = 0;
        for (int64_t i = 0; i < count; ++i) {
            data_bytes += values[static_cast<size_t>(start + i)].size();
        }
        // Leave extra SIMDJSON_PADDING bytes at the tail.
        const size_t total_bytes =
            offsets_bytes + data_bytes + simdjson::SIMDJSON_PADDING;
        backing_storage.emplace_back(total_bytes, 0);
        auto& buf = backing_storage.back();
        auto* offsets = reinterpret_cast<uint32_t*>(buf.data());
        uint32_t cursor = static_cast<uint32_t>(offsets_bytes);
        for (int64_t i = 0; i < count; ++i) {
            offsets[i] = cursor;
            const auto& s = values[static_cast<size_t>(start + i)];
            if (!s.empty()) {
                std::memcpy(buf.data() + cursor, s.data(), s.size());
                cursor += static_cast<uint32_t>(s.size());
            }
        }
        offsets[count] = cursor;
        chunks.push_back(std::make_unique<StringChunk>(
            static_cast<int32_t>(count),
            reinterpret_cast<char*>(buf.data()),
            total_bytes,
            /*nullable=*/false,
            std::make_shared<ChunkMmapGuard>(nullptr, 0, "")));
        chunk_sizes.push_back(count);
    }
    auto translator = std::make_unique<TestChunkTranslator>(
        std::move(chunk_sizes),
        "velox_fvs_" + meta.get_name().get(),
        std::move(chunks));
    auto slot = cachinglayer::Manager::GetInstance().CreateCacheSlot<Chunk>(
        std::move(translator), nullptr);
    return std::make_shared<ChunkedColumn>(std::move(slot), meta);
}

// Lightweight Sealed Segment backed by real Milvus ChunkedColumns and real
// Knowhere BruteForce::SearchWithBuf<float>. Avoids coupling the test binary
// to ChunkedSegmentSealedImpl's storage/proto ABI while exercising the real
// SegmentReadSnapshot, MilvusSegmentReader, Velox Task, and Knowhere kernel.
class TestSealedSegment : public SegmentExecutionBackend {
 public:
    struct TestSnapshot : public segcore::SegmentReadSnapshot {
        int64_t rows{0};
        std::unordered_map<int64_t, std::shared_ptr<ColumnInterface>> cols;

        int64_t
        get_row_count() const override {
            return rows;
        }
        std::pair<std::shared_ptr<ColumnInterface>, FieldSkipMetricsView>
        GetDataScanResources(FieldId id) const override {
            auto it = cols.find(id.get());
            if (it == cols.end()) {
                return {nullptr, {}};
            }
            return {it->second, {}};
        }
        std::shared_ptr<const IStructElementOffsets>
        GetStructElementOffsets(FieldId) const override {
            return nullptr;
        }
    };

    TestSealedSegment(SchemaPtr schema,
                      int64_t segment_id,
                      int64_t num_rows,
                      int64_t dim,
                      std::vector<float> vectors,
                      std::unordered_map<int64_t, std::shared_ptr<ColumnInterface>>
                          columns)
        : schema_(std::move(schema)),
          segment_id_(segment_id),
          num_rows_(num_rows),
          dim_(dim),
          vectors_(std::move(vectors)) {
        snapshot_ = std::make_shared<TestSnapshot>();
        snapshot_->rows = num_rows_;
        snapshot_->cols = std::move(columns);
    }

    void
    MarkIndexed(FieldId fid) {
        indexed_fields_.insert(fid.get());
    }

    void
    DeleteRows(const std::vector<int64_t>& offsets, Timestamp ts) {
        for (int64_t off : offsets) {
            deleted_rows_[off] = ts;
        }
    }

    // --- Real methods exercised by SegmentExecution / Velox / Knowhere ---
    SegmentType
    type() const override {
        return SegmentType::Sealed;
    }

    int64_t
    get_segment_id() const override {
        return segment_id_;
    }

    SchemaPtr
    get_schema_snapshot() const override {
        return schema_;
    }

    int64_t
    get_active_count(Timestamp /*ts*/) const override {
        return num_rows_;
    }

    Timestamp
    get_max_timestamp() const override {
        return 100;
    }

    std::shared_ptr<const segcore::SegmentReadSnapshot>
    CaptureReadSnapshot() const override {
        return snapshot_;
    }

    bool
    HasIndex(FieldId field_id) const override {
        return indexed_fields_.count(field_id.get()) > 0;
    }

    void
    mask_with_delete(BitsetTypeView& bitset,
                     int64_t ins_barrier,
                     Timestamp timestamp) const override {
        for (const auto& [off, del_ts] : deleted_rows_) {
            if (off < ins_barrier && del_ts <= timestamp) {
                bitset.set(static_cast<size_t>(off));
            }
        }
    }

    void
    mask_with_timestamps(BitsetTypeView& /*bitset_chunk*/,
                         Timestamp /*timestamp*/,
                         Timestamp /*collection_ttl*/) const override {
    }

    void
    vector_search(SearchInfo& search_info,
                  const void* query_data,
                  const size_t* /*query_offsets*/,
                  int64_t query_count,
                  Timestamp /*timestamp*/,
                  const BitsetView& bitset,
                  milvus::OpContext* op_context,
                  SearchResult& output) const override {
        const int64_t topk = search_info.topk_;
        auto base_ds = knowhere::GenDataSet(num_rows_, dim_, vectors_.data());
        auto query_ds = knowhere::GenDataSet(query_count, dim_, query_data);
        knowhere::Json cfg;
        cfg[knowhere::meta::METRIC_TYPE] = search_info.metric_type_;
        cfg[knowhere::meta::TOPK] = topk;

        output.total_nq_ = query_count;
        output.unity_topK_ = topk;
        output.seg_offsets_.assign(static_cast<size_t>(query_count * topk),
                                   INVALID_SEG_OFFSET);
        output.distances_.assign(static_cast<size_t>(query_count * topk), 0.0f);

        if (op_context != nullptr &&
            op_context->cancellation_token.isCancellationRequested()) {
            ThrowInfo(ErrorCode::FollyCancel, "vector search cancelled");
        }
        // Pass nullptr for OpContext to prebuilt libknowhere.so to avoid
        // OpContext trace_span layout drift across worktree builds.
        auto status = knowhere::BruteForce::SearchWithBuf<float>(
            base_ds,
            query_ds,
            output.seg_offsets_.data(),
            output.distances_.data(),
            cfg,
            bitset,
            nullptr);
        AssertInfo(status == knowhere::Status::success,
                   "Knowhere BruteForce::SearchWithBuf failed");
    }

 private:
    SchemaPtr schema_;
    int64_t segment_id_;
    int64_t num_rows_;
    int64_t dim_;
    std::vector<float> vectors_;
    std::shared_ptr<TestSnapshot> snapshot_;
    std::unordered_set<int64_t> indexed_fields_;
    std::unordered_map<int64_t, Timestamp> deleted_rows_;
};

query::PlaceholderGroup
MakeFloatPlaceholderGroup(const std::vector<float>& query_vecs,
                          int64_t nq,
                          int64_t dim) {
    query::PlaceholderGroup group;
    query::Placeholder ph;
    ph.tag_ = "$0";
    ph.num_of_queries_ = nq;
    ph.element_level_ = false;
    ph.blob_.resize(static_cast<size_t>(nq) * static_cast<size_t>(dim) *
                    sizeof(float));
    std::memcpy(ph.blob_.data(), query_vecs.data(), ph.blob_.size());
    group.push_back(std::move(ph));
    return group;
}

query::VectorPlanNode
MakeVectorPlan(FieldId vec_fid,
               int64_t topk,
               expr::TypedExprPtr filter_expr = nullptr) {
    query::VectorPlanNode vp;
    vp.placeholder_tag_ = "$0";
    vp.search_info_.field_id_ = vec_fid;
    vp.search_info_.metric_type_ = knowhere::metric::L2;
    vp.search_info_.topk_ = topk;

    std::vector<plan::PlanNodePtr> sources;
    if (filter_expr != nullptr) {
        auto filter_node = std::make_shared<plan::FilterBitsNode>(
            "filter_0", std::move(filter_expr));
        sources = {filter_node};
    }
    auto mvcc_node = std::make_shared<plan::MvccNode>("mvcc_1", sources);
    auto vs_node =
        std::make_shared<plan::VectorSearchNode>("vsearch_2",
                                                 std::vector<plan::PlanNodePtr>{
                                                     mvcc_node});
    vp.plannodes_ = std::move(vs_node);
    return vp;
}

void
ExpectSearchResultsEqual(const SearchResult& expected,
                         const SearchResult& actual) {
    EXPECT_EQ(actual.total_nq_, expected.total_nq_);
    EXPECT_EQ(actual.unity_topK_, expected.unity_topK_);
    ASSERT_EQ(actual.seg_offsets_.size(), expected.seg_offsets_.size());
    ASSERT_EQ(actual.distances_.size(), expected.distances_.size());
    for (size_t i = 0; i < expected.seg_offsets_.size(); ++i) {
        EXPECT_EQ(actual.seg_offsets_[i], expected.seg_offsets_[i])
            << "mismatch at slot " << i;
        EXPECT_FLOAT_EQ(actual.distances_[i], expected.distances_[i])
            << "distance mismatch at slot " << i;
    }
}

class VeloxFilterVectorSearchTest : public testing::Test {
 protected:
    static constexpr int64_t kNumRows = 400;
    static constexpr int64_t kDim = 8;
    static constexpr int64_t kChunkRows = 128;
    static constexpr Timestamp kQueryTs = 1000000;

    void
    SetUp() override {
        EnsureVeloxRuntimeInitialized();

        schema_ = std::make_shared<Schema>();
        vec_fid_ = schema_->AddDebugField(
            "vec", DataType::VECTOR_FLOAT, kDim, knowhere::metric::L2);
        a_fid_ = schema_->AddDebugField("a", DataType::INT64);
        age_fid_ = schema_->AddDebugField("age", DataType::FLOAT);
        nullable_fid_ =
            schema_->AddDebugField("opt_int", DataType::INT64, /*nullable=*/true);
        json_fid_ = schema_->AddDebugField("j", DataType::JSON);
        schema_->set_primary_field_id(a_fid_);

        a_vals_.resize(kNumRows);
        age_vals_.resize(kNumRows);
        opt_vals_.resize(kNumRows);
        opt_valid_.resize(kNumRows);
        json_vals_.resize(kNumRows);
        vectors_.resize(static_cast<size_t>(kNumRows * kDim));

        for (int64_t i = 0; i < kNumRows; ++i) {
            a_vals_[i] = i;
            age_vals_[i] = static_cast<float>(i % 100);
            opt_valid_[i] = (i % 5 != 0);
            opt_vals_[i] = opt_valid_[i] ? i : 9999;
            json_vals_[i] = (i % 3 == 0) ? R"({"tags":["x","y"],"score":1})"
                                         : R"({"tags":["z"],"score":2})";
            for (int64_t d = 0; d < kDim; ++d) {
                vectors_[static_cast<size_t>(i * kDim + d)] =
                    static_cast<float>(((i * 31 + d * 17) % 1000)) / 100.0f;
            }
        }

        // Build 2 deterministic query vectors.
        query_vecs_.assign(vectors_.begin(), vectors_.begin() + 2 * kDim);

        std::unordered_map<int64_t, std::shared_ptr<ColumnInterface>> cols;
        cols[a_fid_.get()] = MakeFixedChunkedColumn<int64_t>(
            (*schema_)[a_fid_], a_vals_, nullptr, kChunkRows, storage_);
        cols[age_fid_.get()] = MakeFixedChunkedColumn<float>(
            (*schema_)[age_fid_], age_vals_, nullptr, kChunkRows, storage_);
        cols[nullable_fid_.get()] = MakeFixedChunkedColumn<int64_t>(
            (*schema_)[nullable_fid_],
            opt_vals_,
            &opt_valid_,
            kChunkRows,
            storage_);
        cols[json_fid_.get()] = MakeStringChunkedColumn(
            (*schema_)[json_fid_], json_vals_, kChunkRows, storage_);

        segment_ = std::make_shared<TestSealedSegment>(
            schema_, /*segment_id=*/42, kNumRows, kDim, vectors_, std::move(cols));
    }

    // Reference oracle calling the exact same Knowhere kernel with a ground-
    // truth pass predicate `bool(int64_t row_offset)`.
    SearchResult
    RunReferenceOracle(int64_t nq,
                       int64_t topk,
                       const std::function<bool(int64_t)>& keep_row) const {
        TargetBitmap excluded(kNumRows, true);
        for (int64_t i = 0; i < kNumRows; ++i) {
            if (keep_row(i)) {
                excluded.reset(static_cast<size_t>(i));
            }
        }
        TargetBitmapView tv(excluded.data(), excluded.size());
        SearchResult res;
        if (tv.all()) {
            res.total_nq_ = nq;
            res.unity_topK_ = 0;
            res.total_data_cnt_ = kNumRows;
            return res;
        }
        SearchInfo info;
        info.field_id_ = vec_fid_;
        info.metric_type_ = knowhere::metric::L2;
        info.topk_ = topk;
        BitsetView bv(reinterpret_cast<uint8_t*>(excluded.data()),
                      excluded.size());
        OpContext ctx;
        segment_->vector_search(
            info, query_vecs_.data(), nullptr, nq, kQueryTs, bv, &ctx, res);
        res.total_data_cnt_ = kNumRows;
        return res;
    }

    SchemaPtr schema_;
    FieldId vec_fid_;
    FieldId a_fid_;
    FieldId age_fid_;
    FieldId nullable_fid_;
    FieldId json_fid_;
    std::vector<int64_t> a_vals_;
    std::vector<float> age_vals_;
    std::vector<int64_t> opt_vals_;
    std::vector<bool> opt_valid_;
    std::vector<std::string> json_vals_;
    std::vector<float> vectors_;
    std::vector<float> query_vecs_;
    std::vector<std::vector<uint8_t>> storage_;
    std::shared_ptr<TestSealedSegment> segment_;
};

TEST_F(VeloxFilterVectorSearchTest, NoFilterFastPathMatchesOracle) {
    auto plan = MakeVectorPlan(vec_fid_, /*topk=*/10);
    auto ph = MakeFloatPlaceholderGroup(query_vecs_, /*nq=*/2, kDim);

    auto expected = RunReferenceOracle(2, 10, [](int64_t) { return true; });
    auto actual = RunVectorSearchWithVelox(plan, segment_, &ph, kQueryTs);

    ASSERT_TRUE(actual.has_value());
    EXPECT_TRUE(actual->used_fast_path);
    EXPECT_EQ(actual->vector_search_invocations, 1);
    EXPECT_EQ(actual->scanned_rows, 0);
    ExpectSearchResultsEqual(expected, actual->search_result);

    int64_t out_rows = 0;
    for (const auto& b : actual->output_batches) {
        out_rows += b->size();
    }
    EXPECT_EQ(out_rows, 20);
}

TEST_F(VeloxFilterVectorSearchTest, ResidualFilterAndVectorSearchMatchesOracle) {
    // Filter: (a + 10) < 250 AND age > 20.0
    proto::plan::GenericValue rhs_10;
    rhs_10.set_int64_val(10);
    proto::plan::GenericValue val_250;
    val_250.set_int64_val(250);
    auto left = std::make_shared<expr::BinaryArithOpEvalRangeExpr>(
        expr::ColumnInfo(a_fid_, DataType::INT64),
        proto::plan::OpType::LessThan,
        proto::plan::ArithOpType::Add,
        val_250,
        rhs_10);

    proto::plan::GenericValue val_20;
    val_20.set_float_val(20.0);
    auto right = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(age_fid_, DataType::FLOAT),
        proto::plan::OpType::GreaterThan,
        val_20);

    auto filter = std::make_shared<expr::LogicalBinaryExpr>(
        expr::LogicalBinaryExpr::OpType::And, left, right);
    auto plan = MakeVectorPlan(vec_fid_, /*topk=*/10, filter);
    auto ph = MakeFloatPlaceholderGroup(query_vecs_, /*nq=*/2, kDim);

    auto expected = RunReferenceOracle(2, 10, [&](int64_t i) {
        return (a_vals_[i] + 10 < 250) && (age_vals_[i] > 20.0f);
    });

    RunVectorSearchOptions opts;
    opts.max_output_batch_rows = 64;  // Stream multiple batches into Blocking VectorSearch.
    auto actual = RunVectorSearchWithVelox(
        plan, segment_, &ph, kQueryTs, 0, {}, opts);

    ASSERT_TRUE(actual.has_value());
    EXPECT_FALSE(actual->used_fast_path);
    EXPECT_EQ(actual->pushed_index_predicates, 0u);
    EXPECT_EQ(actual->residual_predicates, 2u);
    EXPECT_EQ(actual->vector_search_invocations, 1);
    EXPECT_EQ(actual->scanned_rows, kNumRows);
    ExpectSearchResultsEqual(expected, actual->search_result);
}

TEST_F(VeloxFilterVectorSearchTest,
       IndexPushdownAndJsonContainsMatchesOracle) {
    // Example: a > 300 && json_contains(j["tags"], "x") -> vector_search(...)
    // Column 'a' has a scalar index (Bucket A pushdown); 'j' has no index
    // (Bucket C custom Velox function milvus_json_contains_str).
    segment_->MarkIndexed(a_fid_);

    proto::plan::GenericValue val_300;
    val_300.set_int64_val(300);
    auto left = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(a_fid_, DataType::INT64),
        proto::plan::OpType::GreaterThan,
        val_300);

    proto::plan::GenericValue val_x;
    val_x.set_string_val("x");
    auto right = std::make_shared<expr::JsonContainsExpr>(
        expr::ColumnInfo(json_fid_, DataType::JSON, {"tags"}),
        proto::plan::JSONContainsExpr_JSONOp_Contains,
        /*same_type=*/true,
        std::vector<proto::plan::GenericValue>{val_x});

    auto filter = std::make_shared<expr::LogicalBinaryExpr>(
        expr::LogicalBinaryExpr::OpType::And, left, right);
    auto plan = MakeVectorPlan(vec_fid_, /*topk=*/10, filter);
    auto ph = MakeFloatPlaceholderGroup(query_vecs_, /*nq=*/2, kDim);

    // Simulate STL_SORT scalar index evaluator for Bucket A.
    RunVectorSearchOptions opts;
    opts.translator.index_evaluator =
        [&](const std::vector<expr::TypedExprPtr>& exprs,
            const SegmentExecution& exec) {
            auto excluded =
                std::make_shared<TargetBitmap>(exec.active_count, false);
            for (const auto& e : exprs) {
                auto* u =
                    dynamic_cast<const expr::UnaryRangeFilterExpr*>(e.get());
                EXPECT_NE(u, nullptr);
                EXPECT_EQ(u->column_.field_id_, a_fid_);
                const int64_t threshold = u->val_.int64_val();
                for (int64_t i = 0; i < exec.active_count; ++i) {
                    if (!(a_vals_[i] > threshold)) {
                        excluded->set(static_cast<size_t>(i));
                    }
                }
            }
            return excluded;
        };

    auto expected = RunReferenceOracle(2, 10, [&](int64_t i) {
        return (a_vals_[i] > 300) && (i % 3 == 0);
    });

    auto actual = RunVectorSearchWithVelox(
        plan, segment_, &ph, kQueryTs, 0, {}, opts);

    ASSERT_TRUE(actual.has_value());
    EXPECT_FALSE(actual->used_fast_path);
    EXPECT_EQ(actual->pushed_index_predicates, 1u);
    EXPECT_EQ(actual->residual_predicates, 1u);
    EXPECT_EQ(actual->vector_search_invocations, 1);

    // Column pruning: 'a' was resolved by Bucket A, so TableScan reads ONLY 'j'.
    ASSERT_EQ(actual->scanned_physical_fields.size(), 1u);
    EXPECT_EQ(actual->scanned_physical_fields[0], json_fid_);

    // Sparse Take: only the 99 rows passing a > 300 (301..399) were read from 'j'.
    EXPECT_EQ(actual->scanned_rows, 99);

    ExpectSearchResultsEqual(expected, actual->search_result);
    for (int64_t off : actual->search_result.seg_offsets_) {
        ASSERT_NE(off, INVALID_SEG_OFFSET);
        EXPECT_GT(off, 300);
        EXPECT_EQ(off % 3, 0);
    }
}

TEST_F(VeloxFilterVectorSearchTest,
       MultiSplitDeletedRowsAndNullable3VLMatchOracle) {
    std::vector<int64_t> del_rows;
    for (int64_t i = 0; i < 50; ++i) {
        del_rows.push_back(i);
    }
    segment_->DeleteRows(del_rows, /*ts=*/500);

    // Filter on nullable column: opt_int >= 30 (every 5th row is NULL -> SQL
    // 3VL UNKNOWN must be excluded!).
    proto::plan::GenericValue val_30;
    val_30.set_int64_val(30);
    auto filter = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(nullable_fid_, DataType::INT64, {}, /*nullable=*/true),
        proto::plan::OpType::GreaterEqual,
        val_30);

    auto plan = MakeVectorPlan(vec_fid_, /*topk=*/10, filter);
    auto ph = MakeFloatPlaceholderGroup(query_vecs_, /*nq=*/2, kDim);

    auto expected = RunReferenceOracle(2, 10, [&](int64_t i) {
        return (i >= 50) && opt_valid_[i] && (opt_vals_[i] >= 30);
    });

    // Feed 4 uneven splits (including an empty split [100, 0)) into the same
    // Blocking MilvusVectorSearchOperator; Knowhere must still run ONCE.
    RunVectorSearchOptions opts;
    opts.split_ranges = {{0, 100}, {100, 0}, {100, 150}, {250, kNumRows - 250}};
    opts.max_output_batch_rows = 32;

    auto actual = RunVectorSearchWithVelox(
        plan, segment_, &ph, kQueryTs, 0, {}, opts);

    ASSERT_TRUE(actual.has_value());
    EXPECT_EQ(actual->vector_search_invocations, 1);
    // Option B: sparse deletes must NOT degrade dense zero-copy scan into Take;
    // MVCC deletes are merged at the MilvusVectorSearchOperator barrier.
    EXPECT_TRUE(actual->used_dense_scan);
    ExpectSearchResultsEqual(expected, actual->search_result);
    for (int64_t off : actual->search_result.seg_offsets_) {
        ASSERT_NE(off, INVALID_SEG_OFFSET);
        EXPECT_GE(off, 50);
        EXPECT_NE(off % 5, 0);
    }
}

TEST_F(VeloxFilterVectorSearchTest, AllFilteredOutShortCircuitsKnowhere) {
    proto::plan::GenericValue val_big;
    val_big.set_int64_val(999999);
    auto filter = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(a_fid_, DataType::INT64),
        proto::plan::OpType::GreaterThan,
        val_big);

    auto plan = MakeVectorPlan(vec_fid_, /*topk=*/10, filter);
    auto ph = MakeFloatPlaceholderGroup(query_vecs_, /*nq=*/2, kDim);

    auto actual = RunVectorSearchWithVelox(plan, segment_, &ph, kQueryTs);

    ASSERT_TRUE(actual.has_value());
    EXPECT_EQ(actual->vector_search_invocations, 0);
    EXPECT_TRUE(actual->output_batches.empty());
    EXPECT_EQ(actual->search_result.total_nq_, 2);
    EXPECT_EQ(actual->search_result.unity_topK_, 0);
}

TEST_F(VeloxFilterVectorSearchTest, PostSearchVeloxFilterChaining) {
    // Filter: a < 200 -> Blocking MilvusVectorSearchNode -> downstream Velox
    // FilterNode(__distance <= threshold).
    proto::plan::GenericValue val_200;
    val_200.set_int64_val(200);
    auto filter = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(a_fid_, DataType::INT64),
        proto::plan::OpType::LessThan,
        val_200);

    auto plan = MakeVectorPlan(vec_fid_, /*topk=*/10, filter);
    auto ph = MakeFloatPlaceholderGroup(query_vecs_, /*nq=*/1, kDim);

    auto baseline =
        RunVectorSearchWithVelox(plan, segment_, &ph, kQueryTs);
    ASSERT_TRUE(baseline.has_value());
    ASSERT_EQ(baseline->search_result.distances_.size(), 10u);
    const float threshold = baseline->search_result.distances_[4];

    size_t expected_kept = 0;
    for (float d : baseline->search_result.distances_) {
        if (d <= threshold) {
            ++expected_kept;
        }
    }

    RunVectorSearchOptions opts;
    opts.post_search_transform =
        [threshold](v::core::PlanNodePtr search_root) -> v::core::PlanNodePtr {
        auto dist_col = std::make_shared<v::core::FieldAccessTypedExpr>(
            v::REAL(), kDistanceColumnName);
        auto thresh_const = std::make_shared<v::core::ConstantTypedExpr>(
            v::REAL(), v::variant(threshold));
        auto post_filter = std::make_shared<v::core::CallTypedExpr>(
            v::BOOLEAN(),
            "lte",
            std::vector<v::core::TypedExprPtr>{dist_col, thresh_const});
        return std::make_shared<v::core::FilterNode>(
            "post_search_distance_filter_3",
            std::move(post_filter),
            std::move(search_root));
    };

    auto chained = RunVectorSearchWithVelox(
        plan, segment_, &ph, kQueryTs, 0, {}, opts);
    ASSERT_TRUE(chained.has_value());
    EXPECT_EQ(chained->vector_search_invocations, 1);

    size_t actual_kept = 0;
    for (const auto& batch : chained->output_batches) {
        auto* dist_vec = batch->childAt(2)->asFlatVector<float>();
        for (v::vector_size_t i = 0; i < batch->size(); ++i) {
            EXPECT_LE(dist_vec->valueAt(i), threshold);
            ++actual_kept;
        }
    }
    EXPECT_EQ(actual_kept, expected_kept);
}

TEST_F(VeloxFilterVectorSearchTest,
       PureScalarIndexMethod1UsesTableScanAndDefersEvalToExecution) {
    // Method 1 (W2): pure Bucket-A scalar index (a > 300, no residual filter)
    // must:
    // 1. Do ZERO index evaluation and ZERO MVCC computation during
    //    TranslateVectorPlan() (strict plan-time vs execution-time separation).
    // 2. Build TableScan[access_path=IndexOnly, mode=IndexOnlyBitmap] ->
    //    MilvusVectorSearchNode (bitmap_mode=true).
    // 3. Evaluate Bucket-A index EXACTLY ONCE at execution time inside
    //    MilvusDataSource::next() (even across unaligned multi-splits), with
    //    0 physical data column scans, and match oracle bit-for-bit.
    segment_->MarkIndexed(a_fid_);
    segment_->DeleteRows({305, 310, 350, 399}, /*ts=*/500);

    proto::plan::GenericValue val_300;
    val_300.set_int64_val(300);
    auto filter = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(a_fid_, DataType::INT64),
        proto::plan::OpType::GreaterThan,
        val_300);
    auto plan = MakeVectorPlan(vec_fid_, /*topk=*/10, filter);
    auto ph = MakeFloatPlaceholderGroup(query_vecs_, /*nq=*/2, kDim);

    int eval_count = 0;
    TranslatorOptions topts;
    topts.index_evaluator =
        [&](const std::vector<expr::TypedExprPtr>& exprs,
            const SegmentExecution& exec) {
            ++eval_count;
            auto excluded =
                std::make_shared<TargetBitmap>(exec.active_count, false);
            for (const auto& e : exprs) {
                auto* u =
                    dynamic_cast<const expr::UnaryRangeFilterExpr*>(e.get());
                EXPECT_NE(u, nullptr);
                const int64_t threshold = u->val_.int64_val();
                for (int64_t i = 0; i < exec.active_count; ++i) {
                    if (!(a_vals_[i] > threshold)) {
                        excluded->set(static_cast<size_t>(i));
                    }
                }
            }
            return excluded;
        };

    // Phase 1: Pure plan translation must trigger ZERO index or MVCC work.
    auto exec = std::make_shared<SegmentExecution>(
        segment_, schema_, kNumRows, kQueryTs, 0);
    exec->search_info = plan.search_info_;
    exec->placeholder_group = &ph;
    auto translated = TranslateVectorPlan(plan, exec, topts);
    ASSERT_TRUE(translated.has_value());
    EXPECT_EQ(eval_count, 0);
    EXPECT_FALSE(exec->visibility_computed);
    EXPECT_FALSE(translated->used_fast_path);
    EXPECT_TRUE(translated->used_index_only_scan);
    ASSERT_TRUE(translated->table_scan_node_id.has_value());
    EXPECT_EQ(translated->pushed_index_predicates, 1u);
    EXPECT_EQ(translated->residual_predicates, 0u);
    EXPECT_TRUE(translated->scanned_physical_fields.empty());

    const std::string plan_str =
        translated->root->toString(/*detailed=*/true, /*recursive=*/true);
    EXPECT_NE(plan_str.find("access_path=IndexOnly"), std::string::npos)
        << plan_str;
    EXPECT_NE(plan_str.find("mode=IndexOnlyBitmap"), std::string::npos)
        << plan_str;

    // Phase 2: Full execution across 4 unaligned splits (including empty split).
    RunVectorSearchOptions ropts;
    ropts.translator = topts;
    ropts.split_ranges = {{0, 77}, {77, 0}, {77, 230}, {307, kNumRows - 307}};

    auto expected = RunReferenceOracle(2, 10, [&](int64_t i) {
        return (a_vals_[i] > 300) && i != 305 && i != 310 && i != 350 &&
               i != 399;
    });
    auto actual = RunVectorSearchWithVelox(
        plan, segment_, &ph, kQueryTs, 0, {}, ropts);

    ASSERT_TRUE(actual.has_value());
    EXPECT_EQ(eval_count, 1);
    EXPECT_EQ(actual->index_eval_invocations, 1);
    EXPECT_FALSE(actual->used_fast_path);
    EXPECT_TRUE(actual->used_index_only_scan);
    EXPECT_EQ(actual->scanned_rows, 0);
    EXPECT_EQ(actual->vector_search_invocations, 1);
    ExpectSearchResultsEqual(expected, actual->search_result);
}

TEST_F(VeloxFilterVectorSearchTest,
       PureScalarIndexAllFilteredOutShortCircuitsKnowhere) {
    segment_->MarkIndexed(a_fid_);
    proto::plan::GenericValue val_big;
    val_big.set_int64_val(999999);
    auto filter = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(a_fid_, DataType::INT64),
        proto::plan::OpType::GreaterThan,
        val_big);
    auto plan = MakeVectorPlan(vec_fid_, /*topk=*/10, filter);
    auto ph = MakeFloatPlaceholderGroup(query_vecs_, /*nq=*/2, kDim);

    RunVectorSearchOptions opts;
    opts.translator.index_evaluator =
        [](const std::vector<expr::TypedExprPtr>&,
           const SegmentExecution& exec) {
            return std::make_shared<TargetBitmap>(exec.active_count, true);
        };
    auto actual =
        RunVectorSearchWithVelox(plan, segment_, &ph, kQueryTs, 0, {}, opts);
    ASSERT_TRUE(actual.has_value());
    EXPECT_TRUE(actual->used_index_only_scan);
    EXPECT_EQ(actual->index_eval_invocations, 1);
    EXPECT_EQ(actual->scanned_rows, 0);
    EXPECT_EQ(actual->vector_search_invocations, 0);
    EXPECT_TRUE(actual->output_batches.empty());
}

TEST_F(VeloxFilterVectorSearchTest,
       ZeroCopyBitmapHandoffW2AndW3AndSharedBitmapSafety) {
    segment_->MarkIndexed(a_fid_);

    proto::plan::GenericValue val_250;
    val_250.set_int64_val(250);
    auto pk_filter = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(a_fid_, DataType::INT64),
        proto::plan::OpType::GreaterThan,
        val_250);
    auto w2_plan = MakeVectorPlan(vec_fid_, /*topk=*/10, pk_filter);
    auto ph = MakeFloatPlaceholderGroup(query_vecs_, /*nq=*/2, kDim);

    // 1. W2 with shared read-only bitmap & 0% deletes: full zero-copy end-to-end!
    auto shared_bm = std::make_shared<TargetBitmap>(kNumRows, false);
    for (int64_t i = 0; i <= 250; ++i) {
        shared_bm->set(static_cast<size_t>(i));
    }
    const TargetBitmap snapshot_before = shared_bm->clone();

    RunVectorSearchOptions opts_shared;
    opts_shared.translator.index_evaluator =
        [&](const std::vector<expr::TypedExprPtr>&, const SegmentExecution&) {
            return shared_bm;
        };
    // Even when SplitPolicy::kMulti is requested, W2 IndexOnlyBitmap forces
    // a single full-segment split at plan time.
    opts_shared.translator.split_plan.policy = SplitPolicy::kMulti;
    opts_shared.translator.split_plan.target_split_count = 4;

    auto expected_no_del = RunReferenceOracle(
        2, 10, [&](int64_t i) { return a_vals_[i] > 250; });
    auto res_shared_nodel = RunVectorSearchWithVelox(
        w2_plan, segment_, &ph, kQueryTs, 0, {}, opts_shared);
    ASSERT_TRUE(res_shared_nodel.has_value());
    EXPECT_TRUE(res_shared_nodel->is_single_split);
    ASSERT_EQ(res_shared_nodel->planned_splits.size(), 1u);
    EXPECT_TRUE(res_shared_nodel->used_zero_copy_index_bitmap);
    EXPECT_TRUE(res_shared_nodel->used_zero_copy_bitmap_handoff);
    ExpectSearchResultsEqual(expected_no_del, res_shared_nodel->search_result);

    // 2. Add deletes: shared bitmap MUST NOT be mutated, while downstream
    //    handoff is still zero-copy!
    segment_->DeleteRows({260, 270, 300, 399}, /*ts=*/500);
    auto expected_del = RunReferenceOracle(2, 10, [&](int64_t i) {
        return (a_vals_[i] > 250) && i != 260 && i != 270 && i != 300 &&
               i != 399;
    });
    auto res_shared_del = RunVectorSearchWithVelox(
        w2_plan, segment_, &ph, kQueryTs, 0, {}, opts_shared);
    ASSERT_TRUE(res_shared_del.has_value());
    EXPECT_TRUE(res_shared_del->is_single_split);
    EXPECT_FALSE(res_shared_del->used_zero_copy_index_bitmap);
    EXPECT_TRUE(res_shared_del->used_zero_copy_bitmap_handoff);
    ExpectSearchResultsEqual(expected_del, res_shared_del->search_result);
    // Verify shared_bm was never mutated by MVCC OR.
    for (int64_t i = 0; i < kNumRows; ++i) {
        EXPECT_EQ((*shared_bm)[static_cast<size_t>(i)],
                  snapshot_before[static_cast<size_t>(i)])
            << "shared bitmap mutated at row " << i;
    }

    // 3. Exclusive W2 index bitmap + deletes: full zero-copy end-to-end!
    RunVectorSearchOptions opts_excl;
    opts_excl.translator.index_evaluator =
        [&](const std::vector<expr::TypedExprPtr>&,
            const SegmentExecution& exec) {
            auto bm = std::make_shared<TargetBitmap>(exec.active_count, false);
            for (int64_t i = 0; i <= 250; ++i) {
                bm->set(static_cast<size_t>(i));
            }
            return bm;
        };
    auto res_excl_del = RunVectorSearchWithVelox(
        w2_plan, segment_, &ph, kQueryTs, 0, {}, opts_excl);
    ASSERT_TRUE(res_excl_del.has_value());
    EXPECT_TRUE(res_excl_del->is_single_split);
    EXPECT_TRUE(res_excl_del->used_zero_copy_index_bitmap);
    EXPECT_TRUE(res_excl_del->used_zero_copy_bitmap_handoff);
    ExpectSearchResultsEqual(expected_del, res_excl_del->search_result);

    // 4. W3 simple range single-split (both in-scan MVCC and barrier MVCC):
    //    zero-copy full-segment handoff straight to Knowhere!
    proto::plan::GenericValue val_50;
    val_50.set_float_val(50.0);
    auto age_filter = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(age_fid_, DataType::FLOAT),
        proto::plan::OpType::GreaterThan,
        val_50);
    auto w3_plan = MakeVectorPlan(vec_fid_, /*topk=*/10, age_filter);
    auto expected_w3 = RunReferenceOracle(2, 10, [&](int64_t i) {
        return (age_vals_[i] > 50.0f) && i != 260 && i != 270 && i != 300 &&
               i != 399;
    });

    RunVectorSearchOptions opts_w3;
    auto res_w3 = RunVectorSearchWithVelox(
        w3_plan, segment_, &ph, kQueryTs, 0, {}, opts_w3);
    ASSERT_TRUE(res_w3.has_value());
    EXPECT_TRUE(res_w3->is_single_split);
    EXPECT_TRUE(res_w3->used_zero_copy_bitmap_handoff);
    ExpectSearchResultsEqual(expected_w3, res_w3->search_result);

    opts_w3.translator.preserve_pre_mvcc_for_cache = true;
    auto res_w3_barrier = RunVectorSearchWithVelox(
        w3_plan, segment_, &ph, kQueryTs, 0, {}, opts_w3);
    ASSERT_TRUE(res_w3_barrier.has_value());
    EXPECT_TRUE(res_w3_barrier->is_single_split);
    EXPECT_TRUE(res_w3_barrier->used_zero_copy_bitmap_handoff);
    ExpectSearchResultsEqual(expected_w3, res_w3_barrier->search_result);
}

TEST_F(VeloxFilterVectorSearchTest,
       PlanTimeConfigurableMultiSplitWorksForW3AndW4) {
    segment_->DeleteRows({10, 128, 255, 390}, /*ts=*/500);

    proto::plan::GenericValue val_40;
    val_40.set_float_val(40.0);
    auto age_filter = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(age_fid_, DataType::FLOAT),
        proto::plan::OpType::GreaterThan,
        val_40);

    // W3 with SplitPolicy::kMulti (4 splits -> 64-row-aligned boundaries).
    auto w3_plan = MakeVectorPlan(vec_fid_, /*topk=*/10, age_filter);
    auto ph = MakeFloatPlaceholderGroup(query_vecs_, /*nq=*/2, kDim);
    auto expected_w3 = RunReferenceOracle(2, 10, [&](int64_t i) {
        return (age_vals_[i] > 40.0f) && i != 10 && i != 128 && i != 255 &&
               i != 390;
    });

    RunVectorSearchOptions w3_multi;
    w3_multi.translator.split_plan.policy = SplitPolicy::kMulti;
    w3_multi.translator.split_plan.target_split_count = 4;
    auto res_w3_multi = RunVectorSearchWithVelox(
        w3_plan, segment_, &ph, kQueryTs, 0, {}, w3_multi);
    ASSERT_TRUE(res_w3_multi.has_value());
    EXPECT_FALSE(res_w3_multi->is_single_split);
    EXPECT_GT(res_w3_multi->planned_splits.size(), 1u);
    int64_t covered = 0;
    for (const auto& [start, count] : res_w3_multi->planned_splits) {
        EXPECT_EQ(start % 64, 0) << "Split start must be 64-row aligned";
        EXPECT_EQ(start, covered);
        covered += count;
    }
    EXPECT_EQ(covered, kNumRows);
    EXPECT_FALSE(res_w3_multi->used_zero_copy_bitmap_handoff);
    ExpectSearchResultsEqual(expected_w3, res_w3_multi->search_result);

    // W4 Retrieve with SplitPolicy::kAuto above threshold vs kSingle.
    auto filter_node =
        std::make_shared<plan::FilterBitsNode>("f_0", age_filter);
    auto mvcc_node = std::make_shared<plan::MvccNode>(
        "m_1", std::vector<plan::PlanNodePtr>{filter_node});
    auto proj_row_type = std::make_shared<RowType>(
        std::vector<std::string>{"a", "age"},
        std::vector<DataType>{DataType::INT64, DataType::FLOAT});
    auto proj_node = std::make_shared<plan::ProjectNode>(
        "p_2",
        std::vector<FieldId>{a_fid_, age_fid_},
        std::vector<std::string>{"a", "age"},
        std::vector<DataType>{DataType::INT64, DataType::FLOAT},
        std::vector<plan::PlanNodePtr>{mvcc_node});
    query::RetrievePlanNode rplan;
    rplan.plannodes_ = proj_node;

    RunRetrieveOptions r_single;
    r_single.translator.split_plan.policy = SplitPolicy::kSingle;
    auto out_single = RunRetrieveWithVelox(
        rplan, segment_, kQueryTs, 0, {}, r_single);
    ASSERT_TRUE(out_single.has_value());
    EXPECT_TRUE(out_single->is_single_split);
    ASSERT_EQ(out_single->planned_splits.size(), 1u);

    RunRetrieveOptions r_auto_multi;
    r_auto_multi.translator.split_plan.policy = SplitPolicy::kAuto;
    r_auto_multi.translator.split_plan.target_split_count = 4;
    r_auto_multi.translator.split_plan.auto_multi_split_min_rows = 200;
    auto out_multi = RunRetrieveWithVelox(
        rplan, segment_, kQueryTs, 0, {}, r_auto_multi);
    ASSERT_TRUE(out_multi.has_value());
    EXPECT_FALSE(out_multi->is_single_split);
    EXPECT_GT(out_multi->planned_splits.size(), 1u);

    auto collect_a = [](const RetrieveRunResult& r) {
        std::vector<int64_t> out;
        for (const auto& b : r.output_batches) {
            auto* col = b->childAt(0)->asFlatVector<int64_t>();
            for (v::vector_size_t i = 0; i < b->size(); ++i) {
                out.push_back(col->valueAt(i));
            }
        }
        return out;
    };
    EXPECT_EQ(collect_a(*out_single), collect_a(*out_multi));
}

}  // namespace
}  // namespace milvus::velox_backend
