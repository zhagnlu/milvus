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
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "SegmentExecution.h"
#include "expr/ITypeExpr.h"
#include "mmap/MilvusSegmentReader.h"
#include "pb/plan.pb.h"
#include "velox/connectors/Connector.h"
#include "velox/core/Expressions.h"
#include "velox/core/ITypedExpr.h"
#include "velox/expression/Expr.h"

namespace milvus::velox_backend {

inline constexpr const char* kMilvusConnectorId = "milvus";
inline constexpr const char* kSegmentOffsetColumnName = "__segment_offset";
inline constexpr const char* kBatchRowStartColumnName = "__batch_row_start";
inline constexpr const char* kExcludedBitmapColumnName = "__excluded_bitmap";

enum class ScanOutputMode {
    // Legacy Option B: emit raw rows (+ optional __segment_offset) for
    // downstream Velox FilterNode / MilvusMvccNode / MilvusLookupNode.
    kLegacyRows,
    // Method 1 (W2): pure Bucket-A scalar index (+ optional MVCC) evaluated
    // at execution time inside MilvusDataSource; emits ONE whole-split
    // (ConstantVector<int32> row_start, FlatVector<bool> excluded_bitmap)
    // batch per split directly to MilvusVectorSearchNode. Zero physical
    // column scan, zero row-offset construction.
    kIndexOnlyBitmap,
    // Route A (W3): evaluate Bucket-A + pushed residual filter (+ optional
    // MVCC) at execution time inside MilvusDataSource and emit 64-row-aligned
    // (ConstantVector<int32> row_start, FlatVector<bool> excluded_bitmap)
    // slices directly to MilvusVectorSearchNode.
    kBitmapSlices,
    // Route A (W4): evaluate Bucket-A + pushed residual filter + in-place
    // 64-bit MVCC at execution time inside MilvusDataSource, accumulate
    // surviving rows across scan chunks, perform one batched Take for
    // late-materialized output columns, and emit clean Flat RowVectors
    // directly to HashAggregation / OrderBy / TopN.
    kPushedDownRows,
};

struct SimpleRangePredicate {
    size_t filter_col_idx{0};
    TargetType target_type{TargetType::Int64};
    proto::plan::OpType op{proto::plan::OpType::GreaterThan};
    int64_t int_val{0};
    double float_val{0.0};
};

class MilvusColumnHandle : public facebook::velox::connector::ColumnHandle {
 public:
    MilvusColumnHandle(std::string output_name,
                       FieldId field_id,
                       TargetType target_type,
                       facebook::velox::TypePtr velox_type,
                       bool is_segment_offset = false)
        : output_name_(std::move(output_name)),
          field_id_(field_id),
          target_type_(target_type),
          velox_type_(std::move(velox_type)),
          is_segment_offset_(is_segment_offset) {
    }

    static std::shared_ptr<const MilvusColumnHandle>
    SegmentOffset(std::string output_name = kSegmentOffsetColumnName) {
        return std::make_shared<const MilvusColumnHandle>(
            std::move(output_name),
            FieldId(-1),
            TargetType::Int64,
            facebook::velox::BIGINT(),
            /*is_segment_offset=*/true);
    }

    const std::string&
    name() const override {
        return output_name_;
    }

    FieldId
    fieldId() const {
        return field_id_;
    }

    TargetType
    targetType() const {
        return target_type_;
    }

    const facebook::velox::TypePtr&
    veloxType() const {
        return velox_type_;
    }

    bool
    isSegmentOffset() const {
        return is_segment_offset_;
    }

 private:
    std::string output_name_;
    FieldId field_id_;
    TargetType target_type_;
    facebook::velox::TypePtr velox_type_;
    bool is_segment_offset_{false};
};

// Pure plan-time metadata describing how MilvusDataSource should access the
// segment at execution time. Contains NO pre-evaluated bitmaps or storage I/O
// results so plan translation remains strictly side-effect-free.
struct PushedScanSpec {
    ScanOutputMode mode{ScanOutputMode::kLegacyRows};
    // Bucket-A exact scalar-index predicates to evaluate at execution time
    // inside MilvusDataSource::next() (under Velox OperatorStats & cancellation).
    std::vector<expr::TypedExprPtr> bucket_a_exprs;
    // Optional injectable evaluator for Bucket-A expressions (used in tests).
    IndexPredicateEvaluator index_evaluator;
    // Filter columns scanned in 4096-row dense chunks (or sparse Take when
    // Bucket-A produces a candidate subset).
    std::vector<std::shared_ptr<const MilvusColumnHandle>> filter_columns;
    facebook::velox::RowTypePtr filter_input_type;
    // Velox residual filter expression compiled via ExpressionEvaluator.
    facebook::velox::core::TypedExprPtr pushed_filter;
    // Optional Granularity-B SIMD fast path for single-column numeric range.
    std::optional<SimpleRangePredicate> simple_range_pred;
    // Whether MilvusDataSource applies MVCC/Delete in-place at execution time.
    bool apply_mvcc_in_scan{false};
    // Plan-time hint: true when the TableScan is planned as a single full
    // segment split [0, active_count), enabling zero-copy whole-bitmap handoff.
    bool single_full_split{false};
    // For kPushedDownRows (W4): maps each output channel to either:
    //  - reused filter column index (filter_col_idx >= 0), or
    //  - late-materialized lookup column index (late_col_idx >= 0), or
    //  - synthetic __segment_offset (both < 0).
    struct OutputSource {
        int32_t filter_col_idx{-1};
        int32_t late_col_idx{-1};
    };
    std::vector<std::shared_ptr<const MilvusColumnHandle>> late_columns;
    std::vector<OutputSource> output_sources;
};

class MilvusTableHandle
    : public facebook::velox::connector::ConnectorTableHandle {
 public:
    MilvusTableHandle(std::string table_name,
                      std::shared_ptr<SegmentExecution> execution,
                      PushedScanSpec pushed_spec = {},
                      std::string connector_id = kMilvusConnectorId)
        : ConnectorTableHandle(std::move(connector_id)),
          table_name_(std::move(table_name)),
          execution_(std::move(execution)),
          pushed_spec_(std::move(pushed_spec)) {
    }

    const std::string&
    name() const override {
        return table_name_;
    }

    std::string
    toString() const override {
        const char* access_path = "FullScan";
        if (pushed_spec_.mode == ScanOutputMode::kIndexOnlyBitmap) {
            access_path = "IndexOnly";
        } else if (!pushed_spec_.bucket_a_exprs.empty()) {
            access_path = (pushed_spec_.pushed_filter != nullptr ||
                           pushed_spec_.simple_range_pred.has_value())
                              ? "Index+Residual"
                              : "IndexOnly";
        } else if (pushed_spec_.pushed_filter != nullptr ||
                   pushed_spec_.simple_range_pred.has_value()) {
            access_path = "ResidualScan";
        }
        const char* mode_str = "LegacyRows";
        switch (pushed_spec_.mode) {
            case ScanOutputMode::kLegacyRows:
                mode_str = "LegacyRows";
                break;
            case ScanOutputMode::kIndexOnlyBitmap:
                mode_str = "IndexOnlyBitmap";
                break;
            case ScanOutputMode::kBitmapSlices:
                mode_str = "BitmapSlices";
                break;
            case ScanOutputMode::kPushedDownRows:
                mode_str = "PushedDownRows";
                break;
        }
        return fmt::format(
            "{}[access_path={}, mode={}, splits={}, pushed_index_preds={}]",
            table_name_,
            access_path,
            mode_str,
            pushed_spec_.single_full_split ? "single" : "multi",
            pushed_spec_.bucket_a_exprs.size());
    }

    const std::shared_ptr<SegmentExecution>&
    execution() const {
        return execution_;
    }

    const PushedScanSpec&
    pushedSpec() const {
        return pushed_spec_;
    }

 private:
    std::string table_name_;
    std::shared_ptr<SegmentExecution> execution_;
    PushedScanSpec pushed_spec_;
};

struct MilvusSplit : public facebook::velox::connector::ConnectorSplit {
    int64_t segment_id{0};
    int64_t start_offset{0};
    int64_t row_count{0};

    MilvusSplit(int64_t seg_id,
                int64_t start,
                int64_t count,
                std::string connector_id = kMilvusConnectorId)
        : ConnectorSplit(std::move(connector_id)),
          segment_id(seg_id),
          start_offset(start),
          row_count(count) {
    }

    std::string
    toString() const override {
        return fmt::format("[MilvusSplit seg={} range=[{}, {}))]",
                           segment_id,
                           start_offset,
                           start_offset + row_count);
    }
};

class MilvusDataSource : public facebook::velox::connector::DataSource {
 public:
    MilvusDataSource(
        const facebook::velox::RowTypePtr& output_type,
        const facebook::velox::connector::ConnectorTableHandlePtr& table_handle,
        const facebook::velox::connector::ColumnHandleMap& column_handles,
        facebook::velox::connector::ConnectorQueryCtx* connector_query_ctx);

    void
    addSplit(std::shared_ptr<facebook::velox::connector::ConnectorSplit> split)
        override;

    std::optional<facebook::velox::RowVectorPtr>
    next(uint64_t size, facebook::velox::ContinueFuture& future) override;

    void
    addDynamicFilter(
        facebook::velox::column_index_t /*outputChannel*/,
        const std::shared_ptr<facebook::velox::common::Filter>& /*filter*/)
        override {
    }

    uint64_t
    getCompletedBytes() override {
        return completed_bytes_;
    }

    uint64_t
    getCompletedRows() override {
        return completed_rows_;
    }

    std::unordered_map<std::string, facebook::velox::RuntimeMetric>
    getRuntimeStats() override;

    void
    cancel() override {
        cancelled_ = true;
    }

 private:
    void
    BindReaderIfNeeded();

    // Execution-time lazy evaluation of Bucket-A exact scalar-index predicates
    // (runs once per DataSource inside TableScan::getOutput(), covered by
    // Velox cancellation, error preservation, and OperatorStats).
    void
    EnsureBucketAEvaluated();

    // Execution-time lazy visibility computation (MVCC / Delete / TTL).
    void
    EnsureVisibilityLoaded();

    facebook::velox::RowVectorPtr
    BuildRowVector(const std::vector<int64_t>& offsets,
                   const MilvusRecordBatch* batch);

    std::optional<facebook::velox::RowVectorPtr>
    NextIndexOnlyBitmap();

    std::optional<facebook::velox::RowVectorPtr>
    NextBitmapSlice(uint64_t size);

    std::optional<facebook::velox::RowVectorPtr>
    NextPushedDownRows(uint64_t size);

    // Evaluates Bucket-A + pushed filter (+ optional MVCC) for [chunk_start,
    // chunk_start + chunk_rows) into passed_words (bit=1 means passed).
    int32_t
    EvaluateChunkPassedBits(
        int64_t chunk_start,
        int32_t chunk_rows,
        uint64_t* passed_words,
        bool apply_mvcc,
        const std::function<void(const MilvusRecordBatch&,
                                 const uint64_t*,
                                 int32_t)>& on_dense_hits = nullptr);

    facebook::velox::RowTypePtr output_type_;
    std::shared_ptr<const MilvusTableHandle> table_handle_;
    std::shared_ptr<SegmentExecution> execution_;
    facebook::velox::memory::MemoryPool* pool_{nullptr};
    facebook::velox::core::ExpressionEvaluator* expr_evaluator_{nullptr};

    ScanOutputMode mode_{ScanOutputMode::kLegacyRows};
    PushedScanSpec pushed_spec_;
    std::unique_ptr<facebook::velox::exec::ExprSet> compiled_filter_;
    facebook::velox::VectorPtr eval_result_;

    // Execution-time lazy state (evaluated on first next() call).
    bool bucket_a_evaluated_{false};
    std::shared_ptr<TargetBitmap> prefilter_excluded_;
    bool visibility_loaded_{false};
    std::shared_ptr<const TargetBitmap> vis_excluded_;
    int64_t index_eval_wall_nanos_{0};

    // Output channel layout matching output_type_ (kLegacyRows).
    std::vector<std::shared_ptr<const MilvusColumnHandle>> output_columns_;
    std::vector<size_t> physical_output_indices_;
    std::vector<int32_t> output_to_physical_;

    std::optional<MilvusSegmentReader> reader_;
    std::optional<MilvusSegmentReader::SegmentBatchCursor> cursor_;

    // Route A readers: filter columns (dense scan / sparse take) & late lookup.
    std::optional<MilvusSegmentReader> filter_reader_;
    std::optional<MilvusSegmentReader::SegmentBatchCursor> filter_cursor_;
    std::optional<MilvusSegmentReader> late_reader_;
    std::optional<MilvusSegmentReader::SegmentBatchCursor> dense_late_cursor_;

    bool split_active_{false};
    bool cancelled_{false};
    int64_t next_row_{0};
    int64_t end_row_{0};
    uint64_t completed_rows_{0};
    uint64_t completed_bytes_{0};
};

class MilvusConnector : public facebook::velox::connector::Connector {
 public:
    explicit MilvusConnector(const std::string& id) : Connector(id) {
    }

    std::unique_ptr<facebook::velox::connector::DataSource>
    createDataSource(
        const facebook::velox::RowTypePtr& output_type,
        const facebook::velox::connector::ConnectorTableHandlePtr& table_handle,
        const facebook::velox::connector::ColumnHandleMap& column_handles,
        facebook::velox::connector::ConnectorQueryCtx* connector_query_ctx)
        override;

    std::unique_ptr<facebook::velox::connector::DataSink>
    createDataSink(
        facebook::velox::RowTypePtr /*inputType*/,
        facebook::velox::connector::ConnectorInsertTableHandlePtr /*handle*/,
        facebook::velox::connector::ConnectorQueryCtx* /*ctx*/,
        facebook::velox::connector::CommitStrategy /*strategy*/) override {
        VELOX_UNSUPPORTED("MilvusConnector does not support DataSink");
    }
};

// Idempotent process-level registration of the read-only MilvusConnector.
void
RegisterMilvusConnector();

}  // namespace milvus::velox_backend
