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
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "MilvusTaskRunner.h"
#include "MilvusVeloxPlanTranslator.h"
#include "VeloxExecutionBridge.h"
#include "common/Consts.h"
#include "common/Schema.h"
#include "expr/ITypeExpr.h"
#include "index/Families.h"
#include "knowhere/comp/index_param.h"
#include "pb/plan.pb.h"
#include "plan/PlanNode.h"
#include "query/ExecPlanNodeVisitor.h"
#include "query/PlanImpl.h"
#include "query/PlanNode.h"
#include "segcore/SegmentSealed.h"
#include "test_utils/DataGen.h"
#include "test_utils/index_test_utils.h"
#include "test_utils/storage_test_utils.h"
#include "velox/vector/DecodedVector.h"
#include "velox/vector/FlatVector.h"

namespace milvus::velox_backend {
namespace {
namespace v = facebook::velox;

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
MakeHnswVectorPlan(FieldId vec_fid,
                   int64_t topk,
                   expr::TypedExprPtr filter_expr = nullptr,
                   bool iterative = false) {
    query::VectorPlanNode vp;
    vp.placeholder_tag_ = "$0";
    vp.search_info_.field_id_ = vec_fid;
    vp.search_info_.metric_type_ = knowhere::metric::L2;
    vp.search_info_.topk_ = topk;
    vp.search_info_.search_params_ = nlohmann::json{{"ef", 64}};
    vp.search_info_.iterative_filter_execution = iterative;

    std::vector<plan::PlanNodePtr> sources;
    if (filter_expr != nullptr) {
        auto filter_node = std::make_shared<plan::FilterBitsNode>(
            "filter_0", std::move(filter_expr));
        sources = {filter_node};
    }
    auto mvcc_node = std::make_shared<plan::MvccNode>("mvcc_1", sources);
    auto vs_node = std::make_shared<plan::VectorSearchNode>(
        "vsearch_2", std::vector<plan::PlanNodePtr>{mvcc_node});
    vp.plannodes_ = std::move(vs_node);
    return vp;
}

void
ExpectSearchResultsMatch(const SearchResult& expected,
                         const SearchResult& actual) {
    EXPECT_EQ(actual.total_nq_, expected.total_nq_);
    EXPECT_EQ(actual.unity_topK_, expected.unity_topK_);
    ASSERT_EQ(actual.seg_offsets_.size(), expected.seg_offsets_.size());
    ASSERT_EQ(actual.distances_.size(), expected.distances_.size());
    for (size_t i = 0; i < expected.seg_offsets_.size(); ++i) {
        EXPECT_EQ(actual.seg_offsets_[i], expected.seg_offsets_[i])
            << "offset mismatch at slot " << i;
        EXPECT_FLOAT_EQ(actual.distances_[i], expected.distances_[i])
            << "distance mismatch at slot " << i;
    }
}

class VeloxRealSegmentIntegrationTest : public testing::Test {
 protected:
    static constexpr int64_t kNumRows = 600;
    static constexpr int64_t kDim = 16;
    static constexpr Timestamp kQueryTs = 1000000;

    void
    SetUp() override {
        EnsureVeloxRuntimeInitialized();
        ResetVeloxBridgeStats();

        schema_ = std::make_shared<Schema>();
        vec_fid_ = schema_->AddDebugField(
            "vec", DataType::VECTOR_FLOAT, kDim, knowhere::metric::L2);
        pk_fid_ = schema_->AddDebugField("pk", DataType::INT64);
        grp_fid_ = schema_->AddDebugField("grp", DataType::INT64);
        val_fid_ = schema_->AddDebugField("val", DataType::FLOAT);
        opt_fid_ =
            schema_->AddDebugField("opt", DataType::INT64, /*nullable=*/true);
        tag_fid_ = schema_->AddDebugField("tag", DataType::VARCHAR);
        schema_->set_primary_field_id(pk_fid_);

        auto raw_data = segcore::DataGen(schema_, kNumRows, /*seed=*/42);

        // Overwrite scalar columns with deterministic data for exact checks.
        pks_.resize(kNumRows);
        grps_.resize(kNumRows);
        vals_.resize(kNumRows);
        opts_.resize(kNumRows);
        opt_valid_.resize(kNumRows);
        tags_.resize(kNumRows);

        for (int64_t i = 0; i < kNumRows; ++i) {
            pks_[i] = i;
            grps_[i] = i % 7;
            vals_[i] = static_cast<float>((i * 13) % 100) + 0.5f;
            opt_valid_[i] = (i % 4 != 0);
            opts_[i] = opt_valid_[i] ? (i * 10) : 0;
            tags_[i] = "payload_row_" + std::to_string(i) + "_padding_text";
        }

        for (int i = 0; i < raw_data.raw_->fields_data_size(); ++i) {
            auto* fd = raw_data.raw_->mutable_fields_data(i);
            if (fd->field_id() == pk_fid_.get()) {
                auto* dst =
                    fd->mutable_scalars()->mutable_long_data()->mutable_data();
                dst->Clear();
                dst->Add(pks_.begin(), pks_.end());
            } else if (fd->field_id() == grp_fid_.get()) {
                auto* dst =
                    fd->mutable_scalars()->mutable_long_data()->mutable_data();
                dst->Clear();
                dst->Add(grps_.begin(), grps_.end());
            } else if (fd->field_id() == val_fid_.get()) {
                auto* dst =
                    fd->mutable_scalars()->mutable_float_data()->mutable_data();
                dst->Clear();
                dst->Add(vals_.begin(), vals_.end());
            } else if (fd->field_id() == opt_fid_.get()) {
                auto* dst =
                    fd->mutable_scalars()->mutable_long_data()->mutable_data();
                dst->Clear();
                dst->Add(opts_.begin(), opts_.end());
                auto* valid = MutableFieldDataRowValidData(fd);
                valid->Clear();
                for (bool b : opt_valid_) {
                    valid->Add(b);
                }
            } else if (fd->field_id() == tag_fid_.get()) {
                auto* dst =
                    fd->mutable_scalars()->mutable_string_data()->mutable_data();
                dst->Clear();
                for (const auto& s : tags_) {
                    *dst->Add() = s;
                }
            }
        }

        segment_ = CreateSealedWithFieldDataLoaded(schema_, raw_data);

        // Extract raw vector data from raw_data and build a real HNSW index.
        auto raw_vec_buf = raw_data.get_col<float>(vec_fid_);
        ASSERT_EQ(static_cast<int64_t>(raw_vec_buf.size()), kNumRows * kDim);
        const float* raw_vecs = raw_vec_buf.data();
        query_vecs_.assign(raw_vecs, raw_vecs + 2 * kDim);

        Config hnsw_params = {{"M", 16}, {"efConstruction", 64}};
        auto hnsw_built = BuildTestVectorIndex<float>(
            kNumRows,
            kDim,
            raw_vecs,
            knowhere::IndexEnum::INDEX_HNSW,
            knowhere::metric::L2,
            hnsw_params);
        segcore::LoadIndexInfo vec_load_info{};
        vec_load_info.field_id = vec_fid_.get();
        vec_load_info.field_type = DataType::VECTOR_FLOAT;
        vec_load_info.index_params = {
            {"index_type", knowhere::IndexEnum::INDEX_HNSW},
            {"metric_type", knowhere::metric::L2}};
        SetTestIndexMetadata(
            vec_load_info, *hnsw_built, index::families::kVectorMem);
        vec_load_info.index = std::move(hnsw_built.index);
        segment_->LoadIndex(vec_load_info);

        // Build a real STL_SORT scalar index (IScalarPredicateReader<int64_t>)
        // on pk_fid_.
        auto sort_built = BuildTestScalarIndex<int64_t>(
            index::families::kSort, kNumRows, pks_.data());
        segcore::LoadIndexInfo scalar_load_info{};
        scalar_load_info.field_id = pk_fid_.get();
        scalar_load_info.field_type = DataType::INT64;
        scalar_load_info.index_params = {{"index_type", "STL_SORT"}};
        SetTestIndexMetadata(
            scalar_load_info, *sort_built, index::families::kSort);
        scalar_load_info.index = std::move(sort_built.index);
        segment_->LoadIndex(scalar_load_info);
    }

    void
    ApplyDeletes() {
        IdArray id_array;
        auto* ids = id_array.mutable_int_id()->mutable_data();
        std::vector<Timestamp> del_ts;
        for (int64_t i = 0; i < 30; ++i) {
            ids->Add(pks_[i]);
            del_ts.push_back(500);
        }
        auto status = segment_->Delete(30, &id_array, del_ts.data());
        ASSERT_TRUE(status.ok()) << status.what();
    }

    SearchResult
    RunExecPlanVisitor(query::VectorPlanNode& plan,
                       const query::PlaceholderGroup& ph,
                       bool enable_velox) {
        ScopedVeloxVectorSearchToggle toggle(enable_velox);
        query::ExecPlanNodeVisitor visitor(*segment_, kQueryTs, &ph);
        visitor.SetReadSchema(schema_);
        return visitor.get_moved_result(plan);
    }

    SchemaPtr schema_;
    FieldId vec_fid_;
    FieldId pk_fid_;
    FieldId grp_fid_;
    FieldId val_fid_;
    FieldId opt_fid_;
    FieldId tag_fid_;
    std::vector<int64_t> pks_;
    std::vector<int64_t> grps_;
    std::vector<float> vals_;
    std::vector<int64_t> opts_;
    std::vector<bool> opt_valid_;
    std::vector<std::string> tags_;
    std::vector<float> query_vecs_;
    segcore::SegmentSealedUPtr segment_;
};

TEST_F(VeloxRealSegmentIntegrationTest,
       HnswNoFilterFastPathMatchesNativeExecuteTask) {
    ApplyDeletes();
    auto plan = MakeHnswVectorPlan(vec_fid_, /*topk=*/10);
    auto ph = MakeFloatPlaceholderGroup(query_vecs_, /*nq=*/2, kDim);

    ResetVeloxBridgeStats();
    auto native_res = RunExecPlanVisitor(plan, ph, /*enable_velox=*/false);
    auto velox_res = RunExecPlanVisitor(plan, ph, /*enable_velox=*/true);

    auto stats = GetVeloxBridgeStats();
    EXPECT_EQ(stats.velox_executed, 1);
    EXPECT_EQ(stats.velox_fast_path, 1);
    EXPECT_EQ(stats.velox_fallback_to_native, 0);
    ExpectSearchResultsMatch(native_res, velox_res);
    for (int64_t off : velox_res.seg_offsets_) {
        if (off != INVALID_SEG_OFFSET) {
            EXPECT_GE(off, 30);
        }
    }
}

TEST_F(VeloxRealSegmentIntegrationTest,
       HnswScalarPredicateReaderPushdownMatchesNativeExecuteTask) {
    ApplyDeletes();

    // Filter: pk > 250 (resolved by real STL_SORT IScalarPredicateReader<int64_t>)
    //         AND val > 35.0 (residual Velox FilterNode)
    //         AND opt >= 1000 (nullable column 3VL in Velox FilterNode)
    proto::plan::GenericValue v250;
    v250.set_int64_val(250);
    auto pk_pred = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(pk_fid_, DataType::INT64),
        proto::plan::OpType::GreaterThan,
        v250);

    proto::plan::GenericValue v35;
    v35.set_float_val(35.0);
    auto val_pred = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(val_fid_, DataType::FLOAT),
        proto::plan::OpType::GreaterThan,
        v35);

    proto::plan::GenericValue v1000;
    v1000.set_int64_val(1000);
    auto opt_pred = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(opt_fid_, DataType::INT64, {}, /*nullable=*/true),
        proto::plan::OpType::GreaterEqual,
        v1000);

    auto and1 = std::make_shared<expr::LogicalBinaryExpr>(
        expr::LogicalBinaryExpr::OpType::And, pk_pred, val_pred);
    auto filter = std::make_shared<expr::LogicalBinaryExpr>(
        expr::LogicalBinaryExpr::OpType::And, and1, opt_pred);

    auto plan = MakeHnswVectorPlan(vec_fid_, /*topk=*/10, filter);
    auto ph = MakeFloatPlaceholderGroup(query_vecs_, /*nq=*/2, kDim);

    ResetVeloxBridgeStats();
    auto native_res = RunExecPlanVisitor(plan, ph, /*enable_velox=*/false);
    auto velox_res = RunExecPlanVisitor(plan, ph, /*enable_velox=*/true);

    auto stats = GetVeloxBridgeStats();
    EXPECT_EQ(stats.velox_executed, 1);
    EXPECT_EQ(stats.velox_fast_path, 0);
    EXPECT_EQ(stats.velox_pushed_index_predicates, 1);
    EXPECT_EQ(stats.velox_residual_predicates, 2);
    EXPECT_EQ(stats.velox_fallback_to_native, 0);
    ExpectSearchResultsMatch(native_res, velox_res);
    for (int64_t off : velox_res.seg_offsets_) {
        ASSERT_NE(off, INVALID_SEG_OFFSET);
        EXPECT_GT(pks_[off], 250);
        EXPECT_GT(vals_[off], 35.0f);
        EXPECT_TRUE(opt_valid_[off]);
        EXPECT_GE(opts_[off], 1000);
    }
}

TEST_F(VeloxRealSegmentIntegrationTest,
       HnswPureScalarPredicateReaderFastPathMatchesNativeExecuteTask) {
    ApplyDeletes();

    // Pure indexed filter: 100 <= pk < 400 -> 100% pushed to IScalarPredicateReader,
    // selects Method 1 TableScan[access_path=IndexOnly, mode=IndexOnlyBitmap]
    // -> MilvusVectorSearchNode with 0 residual predicates and 0 data column scans!
    proto::plan::GenericValue lo, hi;
    lo.set_int64_val(100);
    hi.set_int64_val(400);
    auto filter = std::make_shared<expr::BinaryRangeFilterExpr>(
        expr::ColumnInfo(pk_fid_, DataType::INT64),
        lo,
        hi,
        /*lower_inclusive=*/true,
        /*upper_inclusive=*/false);

    auto plan = MakeHnswVectorPlan(vec_fid_, /*topk=*/10, filter);
    auto ph = MakeFloatPlaceholderGroup(query_vecs_, /*nq=*/2, kDim);

    ResetVeloxBridgeStats();
    auto native_res = RunExecPlanVisitor(plan, ph, /*enable_velox=*/false);
    auto velox_res = RunExecPlanVisitor(plan, ph, /*enable_velox=*/true);

    auto stats = GetVeloxBridgeStats();
    EXPECT_EQ(stats.velox_executed, 1);
    EXPECT_EQ(stats.velox_fast_path, 0);
    EXPECT_EQ(stats.velox_index_only_scan, 1);
    EXPECT_EQ(stats.velox_pushed_index_predicates, 1);
    EXPECT_EQ(stats.velox_residual_predicates, 0);
    ExpectSearchResultsMatch(native_res, velox_res);
}

TEST_F(VeloxRealSegmentIntegrationTest,
       UnsupportedIterativePlanFallsBackToNativeExecuteTask) {
    proto::plan::GenericValue v100;
    v100.set_int64_val(100);
    auto filter = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(pk_fid_, DataType::INT64),
        proto::plan::OpType::GreaterThan,
        v100);

    // Build an IterativeFilter plan node (unsupported by Velox Capability Gate).
    query::VectorPlanNode vp;
    vp.placeholder_tag_ = "$0";
    vp.search_info_.field_id_ = vec_fid_;
    vp.search_info_.metric_type_ = knowhere::metric::L2;
    vp.search_info_.topk_ = 5;
    vp.search_info_.search_params_ = nlohmann::json{{"ef", 64}};
    vp.search_info_.iterative_filter_execution = true;
    auto mvcc_node = std::make_shared<plan::MvccNode>("mvcc_0");
    auto vs_node = std::make_shared<plan::VectorSearchNode>(
        "vs_1", std::vector<plan::PlanNodePtr>{mvcc_node});
    auto iter_node = std::make_shared<plan::IterativeFilterNode>(
        "iter_2", filter, std::vector<plan::PlanNodePtr>{vs_node});
    vp.plannodes_ = iter_node;

    auto ph = MakeFloatPlaceholderGroup(query_vecs_, /*nq=*/1, kDim);

    ResetVeloxBridgeStats();
    auto native_res = RunExecPlanVisitor(vp, ph, /*enable_velox=*/false);
    auto velox_res = RunExecPlanVisitor(vp, ph, /*enable_velox=*/true);

    auto stats = GetVeloxBridgeStats();
    EXPECT_EQ(stats.velox_executed, 0);
    EXPECT_EQ(stats.velox_fallback_to_native, 1);
    ExpectSearchResultsMatch(native_res, velox_res);
}

TEST_F(VeloxRealSegmentIntegrationTest,
       LateMaterializationLookupAggregationAndOrderByMatchNative) {
    ApplyDeletes();

    // Filter: pk >= 200 (Bucket A scalar index) AND val > 60.0 (Bucket C Velox)
    // Project: (grp, val, tag) -> grp & tag are NOT in filter, so MilvusLookupNode
    // lazily materializes them via Take ONLY for rows surviving val > 60.0!
    // Aggregate: GROUP BY grp -> count(*), sum(val), min(val), max(val)
    // OrderBy: ORDER BY grp DESC LIMIT 4 (TopNNode)
    proto::plan::GenericValue v200;
    v200.set_int64_val(200);
    auto pk_pred = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(pk_fid_, DataType::INT64),
        proto::plan::OpType::GreaterEqual,
        v200);

    proto::plan::GenericValue v60;
    v60.set_float_val(60.0);
    auto val_pred = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(val_fid_, DataType::FLOAT),
        proto::plan::OpType::GreaterThan,
        v60);

    auto filter_expr = std::make_shared<expr::LogicalBinaryExpr>(
        expr::LogicalBinaryExpr::OpType::And, pk_pred, val_pred);

    auto filter_node =
        std::make_shared<plan::FilterBitsNode>("filter_0", filter_expr);
    auto mvcc_node = std::make_shared<plan::MvccNode>(
        "mvcc_1", std::vector<plan::PlanNodePtr>{filter_node});
    auto proj_node = std::make_shared<plan::ProjectNode>(
        "proj_2",
        std::vector<FieldId>{grp_fid_, val_fid_, tag_fid_},
        std::vector<std::string>{"grp", "val", "tag"},
        std::vector<DataType>{
            DataType::INT64, DataType::FLOAT, DataType::VARCHAR},
        std::vector<plan::PlanNodePtr>{mvcc_node});

    auto grp_key = std::make_shared<expr::FieldAccessTypeExpr>(
        DataType::INT64, "grp", grp_fid_);
    auto val_ref = std::make_shared<expr::FieldAccessTypeExpr>(
        DataType::FLOAT, "val", val_fid_);

    plan::AggregationNode::Aggregate agg_cnt(std::make_shared<expr::CallExpr>(
        "count", std::vector<expr::TypedExprPtr>{}, nullptr));
    agg_cnt.resultType_ = DataType::INT64;

    plan::AggregationNode::Aggregate agg_sum(std::make_shared<expr::CallExpr>(
        "sum", std::vector<expr::TypedExprPtr>{val_ref}, nullptr));
    agg_sum.rawInputTypes_ = {DataType::FLOAT};
    agg_sum.resultType_ = DataType::DOUBLE;

    plan::AggregationNode::Aggregate agg_min(std::make_shared<expr::CallExpr>(
        "min", std::vector<expr::TypedExprPtr>{val_ref}, nullptr));
    agg_min.rawInputTypes_ = {DataType::FLOAT};
    agg_min.resultType_ = DataType::FLOAT;

    plan::AggregationNode::Aggregate agg_max(std::make_shared<expr::CallExpr>(
        "max", std::vector<expr::TypedExprPtr>{val_ref}, nullptr));
    agg_max.rawInputTypes_ = {DataType::FLOAT};
    agg_max.resultType_ = DataType::FLOAT;

    auto agg_node = std::make_shared<plan::AggregationNode>(
        "agg_3",
        std::vector<expr::FieldAccessTypeExprPtr>{grp_key},
        std::vector<std::string>{"cnt", "sum_val", "min_val", "max_val"},
        std::vector<plan::AggregationNode::Aggregate>{
            agg_cnt, agg_sum, agg_min, agg_max},
        std::vector<plan::PlanNodePtr>{proj_node});

    auto order_node = std::make_shared<plan::OrderByNode>(
        "order_4",
        std::vector<expr::FieldAccessTypeExprPtr>{grp_key},
        std::vector<plan::SortOrder>{plan::SortOrder(/*asc=*/false,
                                                     /*nulls_first=*/false)},
        /*limit=*/4,
        std::vector<plan::PlanNodePtr>{agg_node});

    query::RetrievePlanNode retrieve_plan;
    retrieve_plan.plannodes_ = order_node;

    // 1. Run through native Milvus ExecuteTask.
    query::ExecPlanNodeVisitor native_visitor(*segment_, kQueryTs);
    native_visitor.SetReadSchema(schema_);
    auto native_ret = native_visitor.get_retrieve_result(retrieve_plan);

    // 2. Run through Velox MilvusTaskRunner (with late materialization).
    auto* seg_internal =
        dynamic_cast<const segcore::SegmentInternalInterface*>(segment_.get());
    ASSERT_NE(seg_internal, nullptr);
    auto velox_ret = RunRetrieveWithVelox(retrieve_plan, seg_internal, kQueryTs);
    ASSERT_TRUE(velox_ret.has_value());

    EXPECT_TRUE(velox_ret->used_late_materialization);
    EXPECT_TRUE(velox_ret->has_aggregation);
    EXPECT_TRUE(velox_ret->has_order_by);
    EXPECT_TRUE(velox_ret->used_top_n);
    EXPECT_EQ(velox_ret->pushed_index_predicates, 1u);
    EXPECT_EQ(velox_ret->residual_predicates, 1u);

    // TableScan only read 'val'; MilvusLookup lazily materialized 'grp' & 'tag'
    // for the surviving rows ONLY (strictly fewer than scanned_rows).
    ASSERT_EQ(velox_ret->scanned_physical_fields.size(), 1u);
    EXPECT_EQ(velox_ret->scanned_physical_fields[0], val_fid_);
    EXPECT_EQ(velox_ret->lookup_physical_fields.size(), 2u);
    EXPECT_GT(velox_ret->scanned_rows, velox_ret->lookup_rows);
    EXPECT_GT(velox_ret->lookup_rows, 0);

    // Compare Velox output rows against native ExecuteTask RetrieveResult.
    ASSERT_EQ(native_ret.field_data_.size(), 5u);
    const auto& n_grp = native_ret.field_data_[0].scalars().long_data().data();
    const auto& n_cnt = native_ret.field_data_[1].scalars().long_data().data();
    const auto& n_sum =
        native_ret.field_data_[2].scalars().double_data().data();
    const auto& n_min = native_ret.field_data_[3].scalars().float_data().data();
    const auto& n_max = native_ret.field_data_[4].scalars().float_data().data();
    ASSERT_EQ(n_grp.size(), 4);

    std::vector<int64_t> v_grp, v_cnt;
    std::vector<double> v_sum;
    std::vector<float> v_min, v_max;
    for (const auto& batch : velox_ret->output_batches) {
        auto* c0 = batch->childAt(0)->asFlatVector<int64_t>();
        auto* c1 = batch->childAt(1)->asFlatVector<int64_t>();
        auto* c2 = batch->childAt(2)->asFlatVector<double>();
        auto* c3 = batch->childAt(3)->asFlatVector<float>();
        auto* c4 = batch->childAt(4)->asFlatVector<float>();
        for (v::vector_size_t r = 0; r < batch->size(); ++r) {
            v_grp.push_back(c0->valueAt(r));
            v_cnt.push_back(c1->valueAt(r));
            v_sum.push_back(c2->valueAt(r));
            v_min.push_back(c3->valueAt(r));
            v_max.push_back(c4->valueAt(r));
        }
    }
    ASSERT_EQ(v_grp.size(), 4u);
    for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(v_grp[i], n_grp[i]);
        EXPECT_EQ(v_cnt[i], n_cnt[i]);
        EXPECT_NEAR(v_sum[i], n_sum[i], 1e-4);
        EXPECT_FLOAT_EQ(v_min[i], n_min[i]);
        EXPECT_FLOAT_EQ(v_max[i], n_max[i]);
    }
}

TEST_F(VeloxRealSegmentIntegrationTest,
       OrderByWithNullsFirstAndNoLimitMatchesNative) {
    // Project (opt, pk) with no filter, ORDER BY opt ASC NULLS FIRST (limit=-1)
    auto mvcc_node = std::make_shared<plan::MvccNode>("mvcc_0");
    auto proj_node = std::make_shared<plan::ProjectNode>(
        "proj_1",
        std::vector<FieldId>{opt_fid_, pk_fid_},
        std::vector<std::string>{"opt", "pk"},
        std::vector<DataType>{DataType::INT64, DataType::INT64},
        std::vector<plan::PlanNodePtr>{mvcc_node});
    auto opt_key = std::make_shared<expr::FieldAccessTypeExpr>(
        DataType::INT64, "opt", opt_fid_);
    auto pk_key = std::make_shared<expr::FieldAccessTypeExpr>(
        DataType::INT64, "pk", pk_fid_);
    auto order_node = std::make_shared<plan::OrderByNode>(
        "order_2",
        std::vector<expr::FieldAccessTypeExprPtr>{opt_key, pk_key},
        std::vector<plan::SortOrder>{
            plan::SortOrder(/*asc=*/true, /*nulls_first=*/true),
            plan::SortOrder(/*asc=*/true, /*nulls_first=*/false)},
        /*limit=*/-1,
        std::vector<plan::PlanNodePtr>{proj_node});

    query::RetrievePlanNode retrieve_plan;
    retrieve_plan.plannodes_ = order_node;

    query::ExecPlanNodeVisitor native_visitor(*segment_, kQueryTs);
    native_visitor.SetReadSchema(schema_);
    auto native_ret = native_visitor.get_retrieve_result(retrieve_plan);

    auto* seg_internal =
        dynamic_cast<const segcore::SegmentInternalInterface*>(segment_.get());
    auto velox_ret = RunRetrieveWithVelox(retrieve_plan, seg_internal, kQueryTs);
    ASSERT_TRUE(velox_ret.has_value());
    EXPECT_TRUE(velox_ret->has_order_by);
    EXPECT_FALSE(velox_ret->used_top_n);
    // No deletes -> all_rows_visible: MilvusMvccNode is pruned at plan time
    // and TableScan runs dense zero-copy OpenScan(ResultOwned).
    EXPECT_FALSE(velox_ret->used_mvcc_operator);
    EXPECT_TRUE(velox_ret->used_dense_scan);

    const auto& n_opt_valid =
        GetFieldDataRowValidData(native_ret.field_data_[0]);
    const auto& n_opt = native_ret.field_data_[0].scalars().long_data().data();
    const auto& n_pk = native_ret.field_data_[1].scalars().long_data().data();
    ASSERT_EQ(n_opt_valid.size(), kNumRows);
    ASSERT_EQ(n_pk.size(), kNumRows);

    int64_t idx = 0;
    for (const auto& batch : velox_ret->output_batches) {
        v::DecodedVector d_opt(*batch->childAt(0));
        v::DecodedVector d_pk(*batch->childAt(1));
        for (v::vector_size_t r = 0; r < batch->size(); ++r, ++idx) {
            EXPECT_EQ(!d_opt.isNullAt(r), n_opt_valid[idx])
                << "nullness mismatch at row " << idx;
            if (!d_opt.isNullAt(r)) {
                EXPECT_EQ(d_opt.valueAt<int64_t>(r), n_opt[idx]);
            }
            EXPECT_EQ(d_pk.valueAt<int64_t>(r), n_pk[idx]);
        }
    }
    EXPECT_EQ(idx, kNumRows);
}

TEST_F(VeloxRealSegmentIntegrationTest,
       VectorSearchChainedWithMilvusLookupAndVeloxAggregation) {
    // Fused VectorSearch + SQL:
    // HNSW Search (topk=20) -> MilvusLookupNode(Take grp, tag, val)
    // -> Velox HashAggregation(GROUP BY grp -> count(*), sum(val))
    auto plan = MakeHnswVectorPlan(vec_fid_, /*topk=*/20);
    auto ph = MakeFloatPlaceholderGroup(query_vecs_, /*nq=*/1, kDim);

    RunVectorSearchOptions opts;
    opts.post_search_transform_with_exec =
        [&](v::core::PlanNodePtr search_root,
            const std::shared_ptr<SegmentExecution>& exec)
        -> v::core::PlanNodePtr {
        auto with_payload = AttachLookupFields(
            "post_search_lookup_3",
            std::move(search_root),
            exec,
            {grp_fid_, val_fid_, tag_fid_});
        auto grp_fa =
            std::make_shared<v::core::FieldAccessTypedExpr>(v::BIGINT(), "grp");
        auto val_fa =
            std::make_shared<v::core::FieldAccessTypedExpr>(v::REAL(), "val");
        v::core::AggregationNode::Aggregate cnt_agg;
        cnt_agg.call = std::make_shared<v::core::CallTypedExpr>(
            v::BIGINT(), "count", std::vector<v::core::TypedExprPtr>{});
        v::core::AggregationNode::Aggregate max_agg;
        max_agg.call = std::make_shared<v::core::CallTypedExpr>(
            v::REAL(), "max", std::vector<v::core::TypedExprPtr>{val_fa});
        max_agg.rawInputTypes = {v::REAL()};
        return std::make_shared<v::core::AggregationNode>(
            "post_search_agg_4",
            v::core::AggregationNode::Step::kSingle,
            std::vector<v::core::FieldAccessTypedExprPtr>{grp_fa},
            std::vector<v::core::FieldAccessTypedExprPtr>{},
            std::vector<std::string>{"cnt", "max_val"},
            std::vector<v::core::AggregationNode::Aggregate>{cnt_agg, max_agg},
            /*ignoreNullKeys=*/false,
            /*noGroupsSpanBatches=*/false,
            std::move(with_payload));
    };

    auto* seg_internal =
        dynamic_cast<const segcore::SegmentInternalInterface*>(segment_.get());
    auto res =
        RunVectorSearchWithVelox(plan, seg_internal, &ph, kQueryTs, 0, {}, opts);
    ASSERT_TRUE(res.has_value());
    EXPECT_EQ(res->vector_search_invocations, 1);
    EXPECT_EQ(res->lookup_rows, 20);

    // Build ground-truth map from search_result.seg_offsets_.
    std::map<int64_t, std::pair<int64_t, float>> expected;
    for (int64_t off : res->search_result.seg_offsets_) {
        ASSERT_NE(off, INVALID_SEG_OFFSET);
        auto& entry = expected[grps_[off]];
        if (entry.first == 0) {
            entry.second = vals_[off];
        } else {
            entry.second = std::max(entry.second, vals_[off]);
        }
        entry.first += 1;
    }

    std::map<int64_t, std::pair<int64_t, float>> actual;
    for (const auto& batch : res->output_batches) {
        auto* g = batch->childAt(0)->asFlatVector<int64_t>();
        auto* c = batch->childAt(1)->asFlatVector<int64_t>();
        auto* m = batch->childAt(2)->asFlatVector<float>();
        for (v::vector_size_t r = 0; r < batch->size(); ++r) {
            actual[g->valueAt(r)] = {c->valueAt(r), m->valueAt(r)};
        }
    }
    EXPECT_EQ(actual.size(), expected.size());
    for (const auto& [k, exp] : expected) {
        ASSERT_TRUE(actual.count(k));
        EXPECT_EQ(actual[k].first, exp.first);
        EXPECT_FLOAT_EQ(actual[k].second, exp.second);
    }
}

TEST_F(VeloxRealSegmentIntegrationTest,
       CancellationPropagatesFollyCancelErrorCode) {
    folly::CancellationSource cancel_source;
    cancel_source.requestCancellation();

    auto plan = MakeHnswVectorPlan(vec_fid_, /*topk=*/5);
    auto ph = MakeFloatPlaceholderGroup(query_vecs_, /*nq=*/1, kDim);

    ScopedVeloxVectorSearchToggle toggle(true);
    query::ExecPlanNodeVisitor visitor(
        *segment_, kQueryTs, &ph, cancel_source.getToken());
    visitor.SetReadSchema(schema_);
    try {
        (void)visitor.get_moved_result(plan);
        FAIL() << "Expected SegcoreError(FollyCancel)";
    } catch (const milvus::SegcoreError& e) {
        EXPECT_EQ(e.get_error_code(), ErrorCode::FollyCancel);
    }
}

TEST_F(VeloxRealSegmentIntegrationTest,
       NullableScalarPredicateReaderNotEqualAndInMatchNativeExecuteTask) {
    // Load a real STL_SORT index onto nullable column `opt` (every 4th row is NULL).
    auto opt_valid_raw = std::make_unique<bool[]>(kNumRows);
    for (int64_t i = 0; i < kNumRows; ++i) {
        opt_valid_raw[i] = opt_valid_[i];
    }
    auto opt_sort = BuildTestScalarIndex<int64_t>(
        index::families::kSort, kNumRows, opts_.data(), opt_valid_raw.get());
    segcore::LoadIndexInfo opt_load{};
    opt_load.field_id = opt_fid_.get();
    opt_load.field_type = DataType::INT64;
    opt_load.index_params = {{"index_type", "STL_SORT"}};
    SetTestIndexMetadata(opt_load, *opt_sort, index::families::kSort);
    opt_load.index = std::move(opt_sort.index);
    segment_->LoadIndex(opt_load);

    auto ph = MakeFloatPlaceholderGroup(query_vecs_, /*nq=*/2, kDim);

    // Case 1: opt != 100 (must exclude NULL rows via 3VL + INullReader!)
    proto::plan::GenericValue v100;
    v100.set_int64_val(100);
    auto neq_expr = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(opt_fid_, DataType::INT64, {}, /*nullable=*/true),
        proto::plan::OpType::NotEqual,
        v100);
    auto plan_neq = MakeHnswVectorPlan(vec_fid_, /*topk=*/10, neq_expr);

    ResetVeloxBridgeStats();
    auto native_neq = RunExecPlanVisitor(plan_neq, ph, /*enable_velox=*/false);
    auto velox_neq = RunExecPlanVisitor(plan_neq, ph, /*enable_velox=*/true);
    auto stats_neq = GetVeloxBridgeStats();
    EXPECT_EQ(stats_neq.velox_executed, 1);
    EXPECT_EQ(stats_neq.velox_fast_path, 0);
    EXPECT_EQ(stats_neq.velox_index_only_scan, 1);
    EXPECT_EQ(stats_neq.velox_pushed_index_predicates, 1);
    ExpectSearchResultsMatch(native_neq, velox_neq);
    for (int64_t off : velox_neq.seg_offsets_) {
        ASSERT_NE(off, INVALID_SEG_OFFSET);
        EXPECT_TRUE(opt_valid_[off]);
        EXPECT_NE(opts_[off], 100);
    }

    // Case 2: opt IN (10, 20, 30, 50, 60, 70, 90, 100, 110, 130, 140, 150)
    std::vector<proto::plan::GenericValue> in_vals;
    for (int64_t v : {10, 20, 30, 50, 60, 70, 90, 100, 110, 130, 140, 150}) {
        proto::plan::GenericValue gv;
        gv.set_int64_val(v);
        in_vals.push_back(gv);
    }
    auto in_expr = std::make_shared<expr::TermFilterExpr>(
        expr::ColumnInfo(opt_fid_, DataType::INT64, {}, /*nullable=*/true),
        std::move(in_vals));
    auto plan_in = MakeHnswVectorPlan(vec_fid_, /*topk=*/10, in_expr);

    ResetVeloxBridgeStats();
    auto native_in = RunExecPlanVisitor(plan_in, ph, /*enable_velox=*/false);
    auto velox_in = RunExecPlanVisitor(plan_in, ph, /*enable_velox=*/true);
    auto stats_in = GetVeloxBridgeStats();
    EXPECT_EQ(stats_in.velox_executed, 1);
    EXPECT_EQ(stats_in.velox_fast_path, 0);
    EXPECT_EQ(stats_in.velox_index_only_scan, 1);
    EXPECT_EQ(stats_in.velox_pushed_index_predicates, 1);
    ExpectSearchResultsMatch(native_in, velox_in);
    for (int64_t off : velox_in.seg_offsets_) {
        if (off != INVALID_SEG_OFFSET) {
            EXPECT_TRUE(opt_valid_[off]);
        }
    }
}

TEST_F(VeloxRealSegmentIntegrationTest,
       OptionBDenseScanWithDeletesUsesPostFilterMvccOperatorAndMatchesNative) {
    // Delete rows [0..29] (5% of segment) and run a residual-only filter on
    // unindexed column `val > 50.0` (no Bucket-A index).
    // Option B must:
    // 1. Keep TableScan on dense zero-copy OpenScan(ResultOwned) (NO Take!).
    // 2. Place MilvusMvccNode AFTER Velox FilterNode and BEFORE MilvusLookupNode.
    // 3. Drop deleted rows passing `val > 50.0` before Lookup materializes `grp`/`tag`.
    // 4. Match native ExecuteTask results bit-for-bit.
    ApplyDeletes();

    proto::plan::GenericValue v50;
    v50.set_float_val(50.0);
    auto val_pred = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(val_fid_, DataType::FLOAT),
        proto::plan::OpType::GreaterThan,
        v50);

    auto filter_node =
        std::make_shared<plan::FilterBitsNode>("filter_0", val_pred);
    auto mvcc_node = std::make_shared<plan::MvccNode>(
        "mvcc_1", std::vector<plan::PlanNodePtr>{filter_node});
    auto proj_node = std::make_shared<plan::ProjectNode>(
        "proj_2",
        std::vector<FieldId>{grp_fid_, val_fid_, tag_fid_},
        std::vector<std::string>{"grp", "val", "tag"},
        std::vector<DataType>{
            DataType::INT64, DataType::FLOAT, DataType::VARCHAR},
        std::vector<plan::PlanNodePtr>{mvcc_node});

    auto grp_key = std::make_shared<expr::FieldAccessTypeExpr>(
        DataType::INT64, "grp", grp_fid_);
    auto val_ref = std::make_shared<expr::FieldAccessTypeExpr>(
        DataType::FLOAT, "val", val_fid_);

    plan::AggregationNode::Aggregate agg_cnt(std::make_shared<expr::CallExpr>(
        "count", std::vector<expr::TypedExprPtr>{}, nullptr));
    agg_cnt.resultType_ = DataType::INT64;

    plan::AggregationNode::Aggregate agg_sum(std::make_shared<expr::CallExpr>(
        "sum", std::vector<expr::TypedExprPtr>{val_ref}, nullptr));
    agg_sum.rawInputTypes_ = {DataType::FLOAT};
    agg_sum.resultType_ = DataType::DOUBLE;

    auto agg_node = std::make_shared<plan::AggregationNode>(
        "agg_3",
        std::vector<expr::FieldAccessTypeExprPtr>{grp_key},
        std::vector<std::string>{"cnt", "sum_val"},
        std::vector<plan::AggregationNode::Aggregate>{agg_cnt, agg_sum},
        std::vector<plan::PlanNodePtr>{proj_node});

    auto order_node = std::make_shared<plan::OrderByNode>(
        "order_4",
        std::vector<expr::FieldAccessTypeExprPtr>{grp_key},
        std::vector<plan::SortOrder>{plan::SortOrder(/*asc=*/true,
                                                     /*nulls_first=*/false)},
        /*limit=*/-1,
        std::vector<plan::PlanNodePtr>{agg_node});

    query::RetrievePlanNode retrieve_plan;
    retrieve_plan.plannodes_ = order_node;

    query::ExecPlanNodeVisitor native_visitor(*segment_, kQueryTs);
    native_visitor.SetReadSchema(schema_);
    auto native_ret = native_visitor.get_retrieve_result(retrieve_plan);

    auto* seg_internal =
        dynamic_cast<const segcore::SegmentInternalInterface*>(segment_.get());
    RunRetrieveOptions opts;
    opts.translator.use_route_a = false;  // Explicitly verify Legacy Option B.
    opts.max_output_batch_rows = 64;  // Exercise both clean & mixed batches in MilvusMvccOperator.
    auto velox_ret =
        RunRetrieveWithVelox(retrieve_plan, seg_internal, kQueryTs, 0, {}, opts);
    ASSERT_TRUE(velox_ret.has_value());

    EXPECT_TRUE(velox_ret->used_dense_scan);
    EXPECT_TRUE(velox_ret->used_mvcc_operator);
    EXPECT_TRUE(velox_ret->used_late_materialization);
    EXPECT_GT(velox_ret->mvcc_filtered_rows, 0);

    // Count ground-truth visible rows passing val > 50.0.
    int64_t expected_surviving = 0;
    for (int64_t i = 30; i < kNumRows; ++i) {
        if (vals_[i] > 50.0f) {
            ++expected_surviving;
        }
    }
    // MilvusLookupNode runs AFTER MilvusMvccNode, so lookup_rows equals ONLY
    // visible surviving rows (deleted rows are never materialized via Take!).
    EXPECT_EQ(velox_ret->lookup_rows, expected_surviving);

    ASSERT_EQ(native_ret.field_data_.size(), 3u);
    const auto& n_grp = native_ret.field_data_[0].scalars().long_data().data();
    const auto& n_cnt = native_ret.field_data_[1].scalars().long_data().data();
    const auto& n_sum =
        native_ret.field_data_[2].scalars().double_data().data();
    ASSERT_EQ(n_grp.size(), 7);

    int64_t idx = 0;
    for (const auto& batch : velox_ret->output_batches) {
        auto* c_grp = batch->childAt(0)->asFlatVector<int64_t>();
        auto* c_cnt = batch->childAt(1)->asFlatVector<int64_t>();
        auto* c_sum = batch->childAt(2)->asFlatVector<double>();
        for (v::vector_size_t r = 0; r < batch->size(); ++r, ++idx) {
            EXPECT_EQ(c_grp->valueAt(r), n_grp[idx]);
            EXPECT_EQ(c_cnt->valueAt(r), n_cnt[idx]);
            EXPECT_NEAR(c_sum->valueAt(r), n_sum[idx], 1e-4);
        }
    }
    EXPECT_EQ(idx, 7);
}

TEST_F(VeloxRealSegmentIntegrationTest,
       RouteADenseScanWithDeletesInlinesMvccAndLateMatAndMatchesNative) {
    ApplyDeletes();

    proto::plan::GenericValue v50;
    v50.set_float_val(50.0);
    auto val_pred = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(val_fid_, DataType::FLOAT),
        proto::plan::OpType::GreaterThan,
        v50);

    auto filter_node =
        std::make_shared<plan::FilterBitsNode>("filter_0", val_pred);
    auto mvcc_node = std::make_shared<plan::MvccNode>(
        "mvcc_1", std::vector<plan::PlanNodePtr>{filter_node});
    auto proj_node = std::make_shared<plan::ProjectNode>(
        "proj_2",
        std::vector<FieldId>{grp_fid_, val_fid_, tag_fid_},
        std::vector<std::string>{"grp", "val", "tag"},
        std::vector<DataType>{
            DataType::INT64, DataType::FLOAT, DataType::VARCHAR},
        std::vector<plan::PlanNodePtr>{mvcc_node});

    auto grp_key = std::make_shared<expr::FieldAccessTypeExpr>(
        DataType::INT64, "grp", grp_fid_);
    auto val_ref = std::make_shared<expr::FieldAccessTypeExpr>(
        DataType::FLOAT, "val", val_fid_);

    plan::AggregationNode::Aggregate agg_cnt(std::make_shared<expr::CallExpr>(
        "count", std::vector<expr::TypedExprPtr>{}, nullptr));
    agg_cnt.resultType_ = DataType::INT64;
    plan::AggregationNode::Aggregate agg_sum(std::make_shared<expr::CallExpr>(
        "sum", std::vector<expr::TypedExprPtr>{val_ref}, nullptr));
    agg_sum.rawInputTypes_ = {DataType::FLOAT};
    agg_sum.resultType_ = DataType::DOUBLE;

    auto agg_node = std::make_shared<plan::AggregationNode>(
        "agg_3",
        std::vector<expr::FieldAccessTypeExprPtr>{grp_key},
        std::vector<std::string>{"cnt", "sum_val"},
        std::vector<plan::AggregationNode::Aggregate>{agg_cnt, agg_sum},
        std::vector<plan::PlanNodePtr>{proj_node});
    auto order_node = std::make_shared<plan::OrderByNode>(
        "order_4",
        std::vector<expr::FieldAccessTypeExprPtr>{grp_key},
        std::vector<plan::SortOrder>{plan::SortOrder(/*asc=*/true,
                                                     /*nulls_first=*/false)},
        /*limit=*/-1,
        std::vector<plan::PlanNodePtr>{agg_node});

    query::RetrievePlanNode retrieve_plan;
    retrieve_plan.plannodes_ = order_node;

    query::ExecPlanNodeVisitor native_visitor(*segment_, kQueryTs);
    native_visitor.SetReadSchema(schema_);
    auto native_ret = native_visitor.get_retrieve_result(retrieve_plan);

    auto* seg_internal =
        dynamic_cast<const segcore::SegmentInternalInterface*>(segment_.get());
    RunRetrieveOptions opts;
    opts.translator.use_route_a = true;
    opts.translator.enable_simd_fast_path = true;
    auto velox_ret =
        RunRetrieveWithVelox(retrieve_plan, seg_internal, kQueryTs, 0, {}, opts);
    ASSERT_TRUE(velox_ret.has_value());

    EXPECT_TRUE(velox_ret->used_dense_scan);
    EXPECT_FALSE(velox_ret->used_mvcc_operator);
    EXPECT_TRUE(velox_ret->used_late_materialization);
    EXPECT_GT(velox_ret->mvcc_filtered_rows, 0);

    int64_t expected_surviving = 0;
    for (int64_t i = 30; i < kNumRows; ++i) {
        if (vals_[i] > 50.0f) {
            ++expected_surviving;
        }
    }
    EXPECT_EQ(velox_ret->lookup_rows, expected_surviving);

    ASSERT_EQ(native_ret.field_data_.size(), 3u);
    const auto& n_grp = native_ret.field_data_[0].scalars().long_data().data();
    const auto& n_cnt = native_ret.field_data_[1].scalars().long_data().data();
    const auto& n_sum =
        native_ret.field_data_[2].scalars().double_data().data();
    ASSERT_EQ(n_grp.size(), 7);

    int64_t idx = 0;
    for (const auto& batch : velox_ret->output_batches) {
        auto* c_grp = batch->childAt(0)->asFlatVector<int64_t>();
        auto* c_cnt = batch->childAt(1)->asFlatVector<int64_t>();
        auto* c_sum = batch->childAt(2)->asFlatVector<double>();
        for (v::vector_size_t r = 0; r < batch->size(); ++r, ++idx) {
            EXPECT_EQ(c_grp->valueAt(r), n_grp[idx]);
            EXPECT_EQ(c_cnt->valueAt(r), n_cnt[idx]);
            EXPECT_NEAR(c_sum->valueAt(r), n_sum[idx], 1e-4);
        }
    }
    EXPECT_EQ(idx, 7);
}

}  // namespace
}  // namespace milvus::velox_backend
