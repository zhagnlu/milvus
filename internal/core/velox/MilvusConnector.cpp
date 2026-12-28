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

#include "MilvusConnector.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstring>
#include <mutex>

#include "VeloxVectorAdapter.h"
#include "segcore/SnapshotReader.h"
#include "velox/buffer/Buffer.h"
#include "velox/common/base/BitUtil.h"
#include "velox/vector/ConstantVector.h"
#include "velox/vector/DecodedVector.h"
#include "velox/vector/FlatVector.h"
#include "velox/vector/SelectivityVector.h"

namespace milvus::velox_backend {
namespace v = facebook::velox;

namespace {

// Zero-copy BufferView releaser keeping a Milvus TargetBitmap alive for the
// lifetime of a Velox FlatVector<bool>.
struct SharedBitmapReleaser {
    mutable std::shared_ptr<TargetBitmap> owner;

    void
    addRef() const {
    }

    void
    release() const {
        owner.reset();
    }
};

inline uint64_t
TailMask(int32_t rem_bits) {
    return (rem_bits >= 64) ? ~0ULL : ((1ULL << rem_bits) - 1ULL);
}

// Loads up to 64 bits from TargetBitmap starting at bit_offset (LSB-first).
// Fast path when (bit_offset & 63) == 0 and >= 64 bits remain.
inline uint64_t
LoadBitmapWord(const TargetBitmap& bm, int64_t bit_offset, int32_t count) {
    const int64_t total_bits = static_cast<int64_t>(bm.size());
    const int64_t total_bytes = (total_bits + 7) >> 3;
    const auto* bytes = reinterpret_cast<const uint8_t*>(bm.data());
    const int64_t byte_off = bit_offset >> 3;
    const int32_t bit_in_byte = static_cast<int32_t>(bit_offset & 7);

    uint64_t word = 0;
    if (bit_in_byte == 0 && byte_off + 8 <= total_bytes) {
        std::memcpy(&word, bytes + byte_off, sizeof(uint64_t));
    } else {
        const int32_t needed_bytes =
            static_cast<int32_t>((bit_in_byte + count + 7) >> 3);
        const int64_t avail = std::max<int64_t>(0, total_bytes - byte_off);
        const int32_t to_read =
            static_cast<int32_t>(std::min<int64_t>(needed_bytes, avail));
        uint64_t lo = 0;
        uint8_t hi = 0;
        if (to_read > 0) {
            const int32_t lo_bytes = std::min<int32_t>(to_read, 8);
            std::memcpy(&lo, bytes + byte_off, static_cast<size_t>(lo_bytes));
            if (to_read > 8) {
                hi = bytes[byte_off + 8];
            }
        }
        word = (lo >> bit_in_byte);
        if (bit_in_byte > 0 && to_read > 8) {
            word |= (static_cast<uint64_t>(hi) << (64 - bit_in_byte));
        }
    }
    if (count < 64) {
        word &= TailMask(count);
    }
    return word;
}

template <typename T, milvus::bitset::CompareOpType CmpOp>
void
EvalSimpleRangeTyped(const T* data,
                     const MilvusRecordBatch::Column& col,
                     int32_t n,
                     T threshold,
                     uint64_t* passed_words) {
    if (n <= 0) {
        return;
    }
    const int32_t num_words = (n + 63) >> 6;
    // Direct dispatch to Milvus hand-written AVX-512 / AVX2 bitset kernel.
    TargetBitmapView dst(passed_words, static_cast<size_t>(n));
    dst.inplace_compare_val<T, CmpOp>(
        data, static_cast<size_t>(n), threshold);

    if (col.validity) {
        if (col.validity.is_packed() &&
            ((col.validity.bit_offset() & 7) == 0)) {
            const uint8_t* valid_bytes =
                col.validity.packed_data() + (col.validity.bit_offset() >> 3);
            const int32_t full_words = n >> 6;
            for (int32_t w = 0; w < full_words; ++w) {
                uint64_t vw = 0;
                std::memcpy(&vw, valid_bytes + (w << 3), sizeof(uint64_t));
                passed_words[w] &= vw;
            }
            const int32_t rem = n & 63;
            if (rem > 0) {
                uint64_t vw = 0;
                const int32_t vbytes = (rem + 7) >> 3;
                std::memcpy(&vw,
                            valid_bytes + (full_words << 3),
                            static_cast<size_t>(vbytes));
                passed_words[full_words] &= vw;
            }
        } else {
            for (int32_t w = 0; w < num_words; ++w) {
                const int32_t base = w << 6;
                const int32_t len = std::min<int32_t>(64, n - base);
                uint64_t vw = 0;
                for (int32_t b = 0; b < len; ++b) {
                    vw |= static_cast<uint64_t>(col.validity[base + b]) << b;
                }
                passed_words[w] &= vw;
            }
        }
    }

    const int32_t rem = n & 63;
    if (rem > 0) {
        passed_words[num_words - 1] &= TailMask(rem);
    }
}

template <typename T>
void
DispatchSimpleRangeOp(const MilvusRecordBatch::Column& col,
                      int32_t n,
                      proto::plan::OpType op,
                      T threshold,
                      uint64_t* passed_words) {
    const T* data = col.values.data_as<T>();
    switch (op) {
        case proto::plan::OpType::GreaterThan:
            EvalSimpleRangeTyped<T, milvus::bitset::CompareOpType::GT>(
                data, col, n, threshold, passed_words);
            break;
        case proto::plan::OpType::GreaterEqual:
            EvalSimpleRangeTyped<T, milvus::bitset::CompareOpType::GE>(
                data, col, n, threshold, passed_words);
            break;
        case proto::plan::OpType::LessThan:
            EvalSimpleRangeTyped<T, milvus::bitset::CompareOpType::LT>(
                data, col, n, threshold, passed_words);
            break;
        case proto::plan::OpType::LessEqual:
            EvalSimpleRangeTyped<T, milvus::bitset::CompareOpType::LE>(
                data, col, n, threshold, passed_words);
            break;
        case proto::plan::OpType::Equal:
            EvalSimpleRangeTyped<T, milvus::bitset::CompareOpType::EQ>(
                data, col, n, threshold, passed_words);
            break;
        case proto::plan::OpType::NotEqual:
            EvalSimpleRangeTyped<T, milvus::bitset::CompareOpType::NE>(
                data, col, n, threshold, passed_words);
            break;
        default:
            VELOX_UNSUPPORTED("Unsupported simple range op");
    }
}

void
EvalSimpleRangePredicate(const SimpleRangePredicate& pred,
                         const MilvusRecordBatch::Column& col,
                         int32_t n,
                         uint64_t* passed_words) {
    switch (pred.target_type) {
        case TargetType::Int8:
            DispatchSimpleRangeOp<int8_t>(col,
                                          n,
                                          pred.op,
                                          static_cast<int8_t>(pred.int_val),
                                          passed_words);
            break;
        case TargetType::Int16:
            DispatchSimpleRangeOp<int16_t>(col,
                                           n,
                                           pred.op,
                                           static_cast<int16_t>(pred.int_val),
                                           passed_words);
            break;
        case TargetType::Int32:
            DispatchSimpleRangeOp<int32_t>(col,
                                           n,
                                           pred.op,
                                           static_cast<int32_t>(pred.int_val),
                                           passed_words);
            break;
        case TargetType::Int64:
            DispatchSimpleRangeOp<int64_t>(
                col, n, pred.op, pred.int_val, passed_words);
            break;
        case TargetType::Float:
            DispatchSimpleRangeOp<float>(col,
                                         n,
                                         pred.op,
                                         static_cast<float>(pred.float_val),
                                         passed_words);
            break;
        case TargetType::Double:
            DispatchSimpleRangeOp<double>(
                col, n, pred.op, pred.float_val, passed_words);
            break;
        default:
            VELOX_UNSUPPORTED("Unsupported simple range target type");
    }
}

// Extracts 3VL-normalized passed bits (bit=1 iff TRUE and NOT NULL) from any
// Velox boolean vector encoding (Flat / Constant / Dictionary).
void
ExtractVeloxBoolToPassedWords(const v::VectorPtr& vec,
                              int32_t n,
                              uint64_t* passed_words) {
    const int32_t num_words = (n + 63) >> 6;
    if (n <= 0 || vec == nullptr) {
        return;
    }

    if (vec->encoding() == v::VectorEncoding::Simple::FLAT) {
        auto* flat = vec->asFlatVector<bool>();
        const auto* vals = flat->rawValues<uint64_t>();
        const auto* nulls = flat->rawNulls();
        if (nulls == nullptr) {
            std::memcpy(passed_words,
                        vals,
                        static_cast<size_t>(num_words) * sizeof(uint64_t));
        } else {
            for (int32_t w = 0; w < num_words; ++w) {
                passed_words[w] = vals[w] & nulls[w];
            }
        }
    } else if (vec->encoding() == v::VectorEncoding::Simple::CONSTANT) {
        auto* cvec = vec->as<v::ConstantVector<bool>>();
        const uint64_t fill =
            (!cvec->isNullAt(0) && cvec->valueAt(0)) ? ~0ULL : 0ULL;
        for (int32_t w = 0; w < num_words; ++w) {
            passed_words[w] = fill;
        }
    } else {
        v::DecodedVector decoded(*vec);
        for (int32_t w = 0; w < num_words; ++w) {
            const int32_t base = w << 6;
            const int32_t len = std::min<int32_t>(64, n - base);
            uint64_t word = 0;
            for (int32_t b = 0; b < len; ++b) {
                const int32_t idx = base + b;
                if (!decoded.isNullAt(idx) && decoded.valueAt<bool>(idx)) {
                    word |= (1ULL << b);
                }
            }
            passed_words[w] = word;
        }
    }

    const int32_t rem = n & 63;
    if (rem > 0) {
        passed_words[num_words - 1] &= TailMask(rem);
    }
}

// Reusable typed staging buffer for non-nullable numeric filter columns
// compacted in L1 cache during W4 kPushedDownRows accumulation.
struct ReusedNumericStaging {
    TargetType type{TargetType::Int64};
    std::vector<int8_t> i8;
    std::vector<int16_t> i16;
    std::vector<int32_t> i32;
    std::vector<int64_t> i64;
    std::vector<float> f32;
    std::vector<double> f64;

    void
    Reserve(size_t n) {
        switch (type) {
            case TargetType::Int8:
                i8.reserve(n);
                break;
            case TargetType::Int16:
                i16.reserve(n);
                break;
            case TargetType::Int32:
                i32.reserve(n);
                break;
            case TargetType::Int64:
                i64.reserve(n);
                break;
            case TargetType::Float:
                f32.reserve(n);
                break;
            case TargetType::Double:
                f64.reserve(n);
                break;
            default:
                VELOX_UNSUPPORTED("Unsupported reused numeric type");
        }
    }

    void
    AppendFromBitset(const MilvusRecordBatch::Column& col,
                     const uint64_t* passed_words,
                     int32_t chunk_rows) {
        const int32_t num_words = (chunk_rows + 63) >> 6;
        auto append_typed = [&](auto& dst, auto* src) {
            for (int32_t w = 0; w < num_words; ++w) {
                uint64_t word = passed_words[w];
                const int32_t base = w << 6;
                while (word != 0) {
                    const int32_t bit = __builtin_ctzll(word);
                    dst.push_back(src[base + bit]);
                    word &= (word - 1);
                }
            }
        };
        switch (type) {
            case TargetType::Int8:
                append_typed(i8, col.values.data_as<int8_t>());
                break;
            case TargetType::Int16:
                append_typed(i16, col.values.data_as<int16_t>());
                break;
            case TargetType::Int32:
                append_typed(i32, col.values.data_as<int32_t>());
                break;
            case TargetType::Int64:
                append_typed(i64, col.values.data_as<int64_t>());
                break;
            case TargetType::Float:
                append_typed(f32, col.values.data_as<float>());
                break;
            case TargetType::Double:
                append_typed(f64, col.values.data_as<double>());
                break;
            default:
                VELOX_UNSUPPORTED("Unsupported reused numeric type");
        }
    }

    v::VectorPtr
    BuildFlatVector(v::memory::MemoryPool* pool) const {
        auto make_flat = [&](const auto& src) -> v::VectorPtr {
            using T = typename std::decay_t<decltype(src)>::value_type;
            const auto n = static_cast<v::vector_size_t>(src.size());
            auto vec = v::BaseVector::create<v::FlatVector<T>>(
                v::CppToType<T>::create(), n, pool);
            if (n > 0) {
                std::memcpy(vec->mutableRawValues(),
                            src.data(),
                            static_cast<size_t>(n) * sizeof(T));
            }
            return vec;
        };
        switch (type) {
            case TargetType::Int8:
                return make_flat(i8);
            case TargetType::Int16:
                return make_flat(i16);
            case TargetType::Int32:
                return make_flat(i32);
            case TargetType::Int64:
                return make_flat(i64);
            case TargetType::Float:
                return make_flat(f32);
            case TargetType::Double:
                return make_flat(f64);
            default:
                VELOX_UNSUPPORTED("Unsupported reused numeric type");
        }
    }
};

}  // namespace

MilvusDataSource::MilvusDataSource(
    const v::RowTypePtr& output_type,
    const v::connector::ConnectorTableHandlePtr& table_handle,
    const v::connector::ColumnHandleMap& column_handles,
    v::connector::ConnectorQueryCtx* connector_query_ctx)
    : output_type_(output_type),
      table_handle_(
          std::dynamic_pointer_cast<const MilvusTableHandle>(table_handle)),
      pool_(connector_query_ctx->memoryPool()),
      expr_evaluator_(connector_query_ctx->expressionEvaluator()) {
    VELOX_CHECK_NOT_NULL(table_handle_, "Expected MilvusTableHandle");
    execution_ = table_handle_->execution();
    VELOX_CHECK_NOT_NULL(execution_, "MilvusTableHandle missing execution");
    VELOX_CHECK_NOT_NULL(execution_->snapshot,
                         "MilvusDataSource requires a sealed ReadSnapshot");

    pushed_spec_ = table_handle_->pushedSpec();
    mode_ = pushed_spec_.mode;

    if (mode_ == ScanOutputMode::kLegacyRows) {
        output_columns_.reserve(output_type_->size());
        output_to_physical_.assign(output_type_->size(), -1);
        for (size_t i = 0; i < output_type_->size(); ++i) {
            const auto& col_name = output_type_->nameOf(i);
            auto it = column_handles.find(col_name);
            VELOX_CHECK(it != column_handles.end(),
                        "Missing ColumnHandle for '{}'",
                        col_name);
            auto col =
                std::dynamic_pointer_cast<const MilvusColumnHandle>(it->second);
            VELOX_CHECK_NOT_NULL(
                col, "Expected MilvusColumnHandle for '{}'", col_name);
            if (!col->isSegmentOffset()) {
                output_to_physical_[i] =
                    static_cast<int32_t>(physical_output_indices_.size());
                physical_output_indices_.push_back(i);
            }
            output_columns_.push_back(std::move(col));
        }
        BindReaderIfNeeded();
        return;
    }

    if (mode_ == ScanOutputMode::kIndexOnlyBitmap) {
        // Pure Bucket-A scalar-index access path: zero data column readers,
        // zero ExprSet compilation. Bucket A & MVCC are evaluated lazily on
        // first next() inside TableScan::getOutput().
        return;
    }

    // Route A (kBitmapSlices / kPushedDownRows): bind filter reader, optional
    // late lookup reader, and compile pushed residual filter (unless
    // Granularity-B SIMD fast path handles it). Bucket-A index evaluation and
    // MVCC visibility are deferred until next() so all I/O & compute are
    // accounted under Velox TableScan OperatorStats and cancellation.
    if (!pushed_spec_.filter_columns.empty()) {
        std::vector<segcore::ReaderProjection> fproj;
        fproj.reserve(pushed_spec_.filter_columns.size());
        for (const auto& col : pushed_spec_.filter_columns) {
            fproj.push_back({col->fieldId(), col->targetType()});
        }
        filter_reader_ = segcore::TryBindSegmentReader(
            &execution_->op_context, *execution_->snapshot, fproj);
        VELOX_CHECK(filter_reader_.has_value(),
                    "TryBindSegmentReader failed for Route A filter columns");
    }

    if (!pushed_spec_.late_columns.empty()) {
        std::vector<segcore::ReaderProjection> lproj;
        lproj.reserve(pushed_spec_.late_columns.size());
        for (const auto& col : pushed_spec_.late_columns) {
            lproj.push_back({col->fieldId(), col->targetType()});
        }
        late_reader_ = segcore::TryBindSegmentReader(
            &execution_->op_context, *execution_->snapshot, lproj);
        VELOX_CHECK(late_reader_.has_value(),
                    "TryBindSegmentReader failed for Route A late columns");
    }

    if (!pushed_spec_.simple_range_pred.has_value() &&
        pushed_spec_.pushed_filter != nullptr) {
        VELOX_CHECK_NOT_NULL(expr_evaluator_,
                             "ConnectorQueryCtx missing ExpressionEvaluator");
        compiled_filter_ = expr_evaluator_->compile(pushed_spec_.pushed_filter);
    }
}

void
MilvusDataSource::BindReaderIfNeeded() {
    if (physical_output_indices_.empty()) {
        return;
    }
    std::vector<segcore::ReaderProjection> projections;
    projections.reserve(physical_output_indices_.size());
    for (size_t out_idx : physical_output_indices_) {
        const auto& col = output_columns_[out_idx];
        projections.push_back({col->fieldId(), col->targetType()});
    }
    reader_ = segcore::TryBindSegmentReader(
        &execution_->op_context, *execution_->snapshot, projections);
    VELOX_CHECK(reader_.has_value(),
                "TryBindSegmentReader failed for requested columns");
}

void
MilvusDataSource::EnsureBucketAEvaluated() {
    if (bucket_a_evaluated_) {
        return;
    }
    bucket_a_evaluated_ = true;
    if (pushed_spec_.bucket_a_exprs.empty() || execution_->active_count <= 0) {
        return;
    }

    execution_->CheckCancelled();
    const auto t0 = std::chrono::steady_clock::now();

    if (pushed_spec_.index_evaluator) {
        prefilter_excluded_ = execution_->RunPreservingMilvusError([&]() {
            return pushed_spec_.index_evaluator(pushed_spec_.bucket_a_exprs,
                                                *execution_);
        });
        ++execution_->index_eval_invocations;
    } else {
        std::shared_ptr<TargetBitmap> combined;
        for (const auto& expr : pushed_spec_.bucket_a_exprs) {
            execution_->CheckCancelled();
            auto evaluated = execution_->RunPreservingMilvusError([&]() {
                return execution_->segment->TryEvaluateScalarIndexPredicate(
                    expr, &execution_->op_context, execution_->active_count);
            });
            VELOX_CHECK(
                evaluated.has_value(),
                "Bucket-A scalar index predicate failed during execution");
            ++execution_->index_eval_invocations;
            if (!combined) {
                combined = std::make_shared<TargetBitmap>(std::move(*evaluated));
            } else {
                TargetBitmapView dst(combined->data(), combined->size());
                TargetBitmapView src(evaluated->data(), evaluated->size());
                dst.inplace_or(src, execution_->active_count);
            }
        }
        prefilter_excluded_ = std::move(combined);
    }

    const auto t1 = std::chrono::steady_clock::now();
    index_eval_wall_nanos_ +=
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
}

void
MilvusDataSource::EnsureVisibilityLoaded() {
    if (visibility_loaded_) {
        return;
    }
    visibility_loaded_ = true;
    if (!pushed_spec_.apply_mvcc_in_scan) {
        return;
    }
    execution_->CheckCancelled();
    execution_->RunPreservingMilvusError(
        [&]() { execution_->EnsureVisibilityComputed(); });
    if (!execution_->all_rows_visible && execution_->visibility_excluded) {
        vis_excluded_ = execution_->visibility_excluded;
    }
}

std::unordered_map<std::string, v::RuntimeMetric>
MilvusDataSource::getRuntimeStats() {
    std::unordered_map<std::string, v::RuntimeMetric> stats;
    if (!pushed_spec_.bucket_a_exprs.empty()) {
        stats.emplace(
            "milvusPushedIndexPredicates",
            v::RuntimeMetric(
                static_cast<int64_t>(pushed_spec_.bucket_a_exprs.size())));
    }
    if (index_eval_wall_nanos_ > 0) {
        stats.emplace(
            "milvusIndexEvalWallNanos",
            v::RuntimeMetric(index_eval_wall_nanos_,
                             v::RuntimeCounter::Unit::kNanos));
    }
    return stats;
}

void
MilvusDataSource::addSplit(std::shared_ptr<v::connector::ConnectorSplit> split) {
    VELOX_CHECK(!split_active_,
                "MilvusDataSource::addSplit called while previous split active");
    auto milvus_split = std::dynamic_pointer_cast<const MilvusSplit>(split);
    VELOX_CHECK_NOT_NULL(milvus_split, "Expected MilvusSplit");
    VELOX_CHECK_EQ(milvus_split->segment_id,
                   execution_->segment->get_segment_id(),
                   "MilvusSplit segment_id mismatch");
    const int64_t active = execution_->active_count;
    VELOX_CHECK_GE(milvus_split->start_offset, 0);
    VELOX_CHECK_LE(milvus_split->start_offset, active);
    VELOX_CHECK_GE(milvus_split->row_count, 0);
    VELOX_CHECK_LE(milvus_split->row_count, active - milvus_split->start_offset);

    next_row_ = milvus_split->start_offset;
    end_row_ = milvus_split->start_offset + milvus_split->row_count;
    split_active_ = true;
    cursor_.reset();
    filter_cursor_.reset();
    dense_late_cursor_.reset();

    const bool has_bucket_a = !pushed_spec_.bucket_a_exprs.empty();

    if (mode_ == ScanOutputMode::kIndexOnlyBitmap) {
        return;
    }

    if (mode_ == ScanOutputMode::kLegacyRows) {
        if (!has_bucket_a && reader_.has_value() &&
            milvus_split->row_count > 0) {
            cursor_.emplace(reader_->OpenScan(
                next_row_, milvus_split->row_count, ScanPinPolicy::ResultOwned));
            execution_->used_dense_scan = true;
        }
        return;
    }

    if (!has_bucket_a && filter_reader_.has_value() &&
        milvus_split->row_count > 0) {
        // SimpleRangePredicate consumes raw values synchronously inside the
        // NextBatch callback and never retains col.owner, so CursorOwned avoids
        // per-batch CachingLayer GetChunk/make_shared<PinnedScanInput> lookups.
        const auto pin_policy = pushed_spec_.simple_range_pred.has_value()
                                    ? ScanPinPolicy::CursorOwned
                                    : ScanPinPolicy::ResultOwned;
        filter_cursor_.emplace(filter_reader_->OpenScan(
            next_row_, milvus_split->row_count, pin_policy));
        execution_->used_dense_scan = true;
    } else if (mode_ == ScanOutputMode::kPushedDownRows && !has_bucket_a &&
               pushed_spec_.pushed_filter == nullptr &&
               !pushed_spec_.simple_range_pred.has_value() &&
               late_reader_.has_value() && milvus_split->row_count > 0) {
        dense_late_cursor_.emplace(late_reader_->OpenScan(
            next_row_, milvus_split->row_count, ScanPinPolicy::ResultOwned));
    }
}

v::RowVectorPtr
MilvusDataSource::BuildRowVector(const std::vector<int64_t>& offsets,
                                 const MilvusRecordBatch* batch) {
    const auto num_rows = static_cast<v::vector_size_t>(offsets.size());
    std::vector<v::VectorPtr> children;
    children.reserve(output_columns_.size());

    const MilvusRecordBatch::Columns* native_cols = nullptr;
    v::RowVectorPtr arrow_rows;
    if (batch != nullptr) {
        if (auto* cols = std::get_if<MilvusRecordBatch::Columns>(&batch->data)) {
            native_cols = cols;
        } else {
            arrow_rows = VeloxVectorAdapter::Convert(*batch, *pool_);
        }
    }

    for (size_t i = 0; i < output_columns_.size(); ++i) {
        if (output_columns_[i]->isSegmentOffset()) {
            auto offset_vec = v::BaseVector::create<v::FlatVector<int64_t>>(
                v::BIGINT(), num_rows, pool_);
            for (v::vector_size_t r = 0; r < num_rows; ++r) {
                offset_vec->set(r, offsets[r]);
            }
            children.push_back(std::move(offset_vec));
        } else {
            const int32_t phys = output_to_physical_[i];
            if (native_cols != nullptr) {
                children.push_back(VeloxVectorAdapter::ConvertColumn(
                    (*native_cols)[phys], num_rows, *pool_));
            } else {
                VELOX_CHECK_NOT_NULL(arrow_rows);
                children.push_back(arrow_rows->childAt(phys));
            }
        }
    }

    return std::make_shared<v::RowVector>(
        pool_, output_type_, nullptr, num_rows, std::move(children));
}

std::optional<v::RowVectorPtr>
MilvusDataSource::NextIndexOnlyBitmap() {
    EnsureBucketAEvaluated();
    EnsureVisibilityLoaded();

    // Emit the entire split bitmap in ONE batch (up to 16M rows per vector).
    // Zero physical data column reads, zero row-offset construction!
    constexpr int64_t kMaxSingleBitmapBatch = 1LL << 24;

    while (next_row_ < end_row_) {
        if (cancelled_ || execution_->IsCancelled()) {
            split_active_ = false;
            execution_->CheckCancelled();
            return nullptr;
        }

        const int64_t chunk_start = next_row_;
        const int32_t n = static_cast<int32_t>(
            std::min<int64_t>(kMaxSingleBitmapBatch, end_row_ - next_row_));
        next_row_ = chunk_start + n;
        completed_rows_ += static_cast<uint64_t>(n);

        const int32_t num_words = (n + 63) >> 6;
        const bool apply_vis =
            pushed_spec_.apply_mvcc_in_scan && vis_excluded_ != nullptr;

        // Zero-copy fast path for full-segment single-split W2:
        // Wrap prefilter_excluded_ directly in a Velox BufferView when either:
        //   (a) no MVCC/Delete needs to be OR'd (even for shared read-only
        //       bitmaps/caches), or
        //   (b) prefilter_excluded_ is exclusively owned (use_count() == 1,
        //       e.g. fresh scalar-index evaluation), so MVCC is merged in-place
        //       on the exact same memory with 0 extra allocation & 0 memcpy.
        const bool full_segment_zero_start =
            (chunk_start == 0 && n == execution_->active_count &&
             prefilter_excluded_ != nullptr &&
             static_cast<int64_t>(prefilter_excluded_->size()) == n &&
             (reinterpret_cast<uintptr_t>(prefilter_excluded_->data()) %
              sizeof(uint64_t)) == 0 &&
             prefilter_excluded_->size_in_bytes() >=
                 static_cast<size_t>(num_words) * sizeof(uint64_t));

        if (full_segment_zero_start &&
            (!apply_vis || prefilter_excluded_.use_count() == 1)) {
            bool any_passed = false;
            if (apply_vis) {
                auto* excl_words =
                    reinterpret_cast<uint64_t*>(prefilter_excluded_->data());
                const auto* vis_words =
                    reinterpret_cast<const uint64_t*>(vis_excluded_->data());
                const int32_t full_w = n >> 6;
                uint64_t pass_accum = 0;
                int64_t mvcc_dropped = 0;
                for (int32_t w = 0; w < full_w; ++w) {
                    const uint64_t prev = excl_words[w];
                    const uint64_t vis = vis_words[w];
                    mvcc_dropped += __builtin_popcountll((~prev) & vis);
                    const uint64_t merged = prev | vis;
                    excl_words[w] = merged;
                    pass_accum |= ~merged;
                }
                const int32_t rem = n & 63;
                if (rem > 0) {
                    const uint64_t mask = TailMask(rem);
                    const uint64_t prev = excl_words[full_w] & mask;
                    const uint64_t vis = vis_words[full_w] & mask;
                    mvcc_dropped += __builtin_popcountll((~prev) & vis & mask);
                    const uint64_t merged = (prev | vis) & mask;
                    excl_words[full_w] = merged;
                    pass_accum |= (~merged) & mask;
                }
                if (mvcc_dropped > 0) {
                    execution_->mvcc_filtered_rows += mvcc_dropped;
                }
                any_passed = (pass_accum != 0);
            } else {
                TargetBitmapView view(prefilter_excluded_->data(),
                                      static_cast<size_t>(n));
                any_passed = !view.all();
            }

            if (!any_passed) {
                continue;
            }

            auto owned_bm = std::move(prefilter_excluded_);
            const auto* raw_ptr =
                reinterpret_cast<const uint8_t*>(owned_bm->data());
            const size_t raw_bytes = owned_bm->size_in_bytes();
            auto excl_buf = v::BufferView<SharedBitmapReleaser>::create(
                raw_ptr, raw_bytes, SharedBitmapReleaser{std::move(owned_bm)});
            execution_->used_zero_copy_index_bitmap = true;

            auto row_start_vec = std::make_shared<v::ConstantVector<int32_t>>(
                pool_,
                n,
                /*isNull=*/false,
                v::INTEGER(),
                0);
            auto excl_vec = std::make_shared<v::FlatVector<bool>>(
                pool_,
                v::BOOLEAN(),
                /*nulls=*/nullptr,
                n,
                std::move(excl_buf),
                std::vector<v::BufferPtr>{});

            return std::make_shared<v::RowVector>(
                pool_,
                output_type_,
                nullptr,
                n,
                std::vector<v::VectorPtr>{
                    std::move(row_start_vec), std::move(excl_vec)});
        }

        // General path: shared read-only prefilter bitmap with non-empty MVCC
        // deletes, or multi-split sliced range. Allocate 64-bit word-padded
        // buffer and fuse copy + MVCC OR into a single pass when aligned.
        auto excl_buf = v::AlignedBuffer::allocate<uint64_t>(num_words, pool_);
        auto* excl_words = excl_buf->asMutable<uint64_t>();

        bool any_passed = false;
        int64_t mvcc_dropped = 0;
        const bool aligned_chunk = ((chunk_start & 63) == 0);
        const int32_t full_w = n >> 6;
        const int32_t rem = n & 63;

        if (aligned_chunk) {
            const uint64_t* src_words =
                (prefilter_excluded_ != nullptr)
                    ? (reinterpret_cast<const uint64_t*>(
                           prefilter_excluded_->data()) +
                       (chunk_start >> 6))
                    : nullptr;
            const uint64_t* vis_words =
                apply_vis ? (reinterpret_cast<const uint64_t*>(
                                 vis_excluded_->data()) +
                             (chunk_start >> 6))
                          : nullptr;
            uint64_t pass_accum = 0;
            for (int32_t w = 0; w < full_w; ++w) {
                uint64_t excl = src_words ? src_words[w] : 0ULL;
                if (apply_vis) {
                    const uint64_t vis = vis_words[w];
                    mvcc_dropped += __builtin_popcountll((~excl) & vis);
                    excl |= vis;
                }
                excl_words[w] = excl;
                pass_accum |= ~excl;
            }
            if (rem > 0) {
                const uint64_t mask = TailMask(rem);
                uint64_t excl = (src_words ? src_words[full_w] : 0ULL) & mask;
                if (apply_vis) {
                    const uint64_t vis = vis_words[full_w] & mask;
                    mvcc_dropped += __builtin_popcountll((~excl) & vis & mask);
                    excl |= vis;
                }
                excl &= mask;
                excl_words[full_w] = excl;
                pass_accum |= (~excl) & mask;
            }
            any_passed = (pass_accum != 0);
        } else {
            uint64_t pass_accum = 0;
            for (int32_t w = 0; w < num_words; ++w) {
                const int32_t len = std::min<int32_t>(64, n - (w << 6));
                const uint64_t valid_mask = TailMask(len);
                uint64_t excl =
                    prefilter_excluded_ != nullptr
                        ? LoadBitmapWord(
                              *prefilter_excluded_, chunk_start + (w << 6), len)
                        : 0ULL;
                excl &= valid_mask;
                if (apply_vis) {
                    const uint64_t vis = LoadBitmapWord(
                        *vis_excluded_, chunk_start + (w << 6), len);
                    mvcc_dropped +=
                        __builtin_popcountll((~excl) & vis & valid_mask);
                    excl |= vis;
                }
                excl &= valid_mask;
                excl_words[w] = excl;
                pass_accum |= (~excl) & valid_mask;
            }
            any_passed = (pass_accum != 0);
        }

        if (mvcc_dropped > 0) {
            execution_->mvcc_filtered_rows += mvcc_dropped;
        }

        if (!any_passed) {
            // Skip emitting an all-excluded chunk (downstream exclude_bitset_
            // starts all-1s or short-circuits when zero batches arrive).
            continue;
        }

        auto row_start_vec = std::make_shared<v::ConstantVector<int32_t>>(
            pool_,
            n,
            /*isNull=*/false,
            v::INTEGER(),
            static_cast<int32_t>(chunk_start));
        auto excl_vec = std::make_shared<v::FlatVector<bool>>(
            pool_,
            v::BOOLEAN(),
            /*nulls=*/nullptr,
            n,
            std::move(excl_buf),
            std::vector<v::BufferPtr>{});

        return std::make_shared<v::RowVector>(
            pool_,
            output_type_,
            nullptr,
            n,
            std::vector<v::VectorPtr>{
                std::move(row_start_vec), std::move(excl_vec)});
    }

    split_active_ = false;
    return nullptr;
}

int32_t
MilvusDataSource::EvaluateChunkPassedBits(
    int64_t chunk_start,
    int32_t chunk_rows,
    uint64_t* passed_words,
    bool apply_mvcc,
    const std::function<void(const MilvusRecordBatch&,
                             const uint64_t*,
                             int32_t)>& on_dense_hits) {
    const int32_t num_words = (chunk_rows + 63) >> 6;
    std::memset(
        passed_words, 0, static_cast<size_t>(num_words) * sizeof(uint64_t));

    // Step 1: Check Bucket-A prefilter bitmap if present.
    if (prefilter_excluded_ != nullptr) {
        uint64_t bucket_a_pass[256];
        int32_t surv = 0;
        for (int32_t w = 0; w < num_words; ++w) {
            const int32_t len = std::min<int32_t>(64, chunk_rows - (w << 6));
            uint64_t excl = LoadBitmapWord(
                *prefilter_excluded_, chunk_start + (w << 6), len);
            uint64_t pass = (~excl) & TailMask(len);
            bucket_a_pass[w] = pass;
            surv += __builtin_popcountll(pass);
        }
        if (surv == 0) {
            return chunk_rows;
        }
        if (!filter_reader_.has_value()) {
            // No residual filter columns: Bucket A (+ optional MVCC) only.
            for (int32_t w = 0; w < num_words; ++w) {
                uint64_t pass = bucket_a_pass[w];
                if (apply_mvcc && vis_excluded_ != nullptr) {
                    const int32_t len =
                        std::min<int32_t>(64, chunk_rows - (w << 6));
                    uint64_t vis = LoadBitmapWord(
                        *vis_excluded_, chunk_start + (w << 6), len);
                    const uint64_t dropped = pass & vis;
                    execution_->mvcc_filtered_rows +=
                        __builtin_popcountll(dropped);
                    pass &= ~vis;
                }
                passed_words[w] = pass;
            }
            return chunk_rows;
        }

        // Sparse Take ONLY surviving Bucket-A rows inside this chunk.
        std::vector<int64_t> surv_offsets;
        surv_offsets.reserve(static_cast<size_t>(surv));
        for (int32_t w = 0; w < num_words; ++w) {
            uint64_t word = bucket_a_pass[w];
            const int32_t base = w << 6;
            while (word != 0) {
                const int32_t bit = __builtin_ctzll(word);
                surv_offsets.push_back(chunk_start + base + bit);
                word &= (word - 1);
            }
        }
        execution_->scanned_rows += surv;

        auto batch = execution_->RunPreservingMilvusError([&]() {
            return filter_reader_->Take(
                OffsetView::From(surv_offsets.data(), surv));
        });

        uint64_t sparse_passed[256];
        const int32_t sparse_words = (surv + 63) >> 6;
        std::memset(sparse_passed,
                    0,
                    static_cast<size_t>(sparse_words) * sizeof(uint64_t));

        if (pushed_spec_.simple_range_pred.has_value()) {
            const auto& cols = std::get<MilvusRecordBatch::Columns>(batch.data);
            EvalSimpleRangePredicate(
                *pushed_spec_.simple_range_pred,
                cols[pushed_spec_.simple_range_pred->filter_col_idx],
                surv,
                sparse_passed);
        } else {
            std::vector<v::VectorPtr> children;
            children.reserve(pushed_spec_.filter_columns.size());
            if (auto* cols =
                    std::get_if<MilvusRecordBatch::Columns>(&batch.data)) {
                for (size_t c = 0; c < cols->size(); ++c) {
                    children.push_back(VeloxVectorAdapter::ConvertColumn(
                        (*cols)[c], surv, *pool_));
                }
            } else {
                auto arrow_rows = VeloxVectorAdapter::Convert(batch, *pool_);
                for (size_t c = 0; c < arrow_rows->childrenSize(); ++c) {
                    children.push_back(arrow_rows->childAt(c));
                }
            }
            auto input_rv = std::make_shared<v::RowVector>(
                pool_,
                pushed_spec_.filter_input_type,
                nullptr,
                surv,
                std::move(children));
            v::SelectivityVector rows(surv);
            eval_result_.reset();
            expr_evaluator_->evaluate(
                compiled_filter_.get(), rows, *input_rv, eval_result_);
            ExtractVeloxBoolToPassedWords(eval_result_, surv, sparse_passed);
        }

        // Scatter sparse passed bits back to chunk-local positions + MVCC.
        for (int32_t sw = 0; sw < sparse_words; ++sw) {
            uint64_t word = sparse_passed[sw];
            const int32_t base = sw << 6;
            while (word != 0) {
                const int32_t bit = __builtin_ctzll(word);
                const int32_t idx = base + bit;
                const int64_t global_off =
                    surv_offsets[static_cast<size_t>(idx)];
                if (apply_mvcc && vis_excluded_ != nullptr &&
                    (*vis_excluded_)[static_cast<size_t>(global_off)]) {
                    ++execution_->mvcc_filtered_rows;
                } else {
                    const int32_t local_off =
                        static_cast<int32_t>(global_off - chunk_start);
                    passed_words[local_off >> 6] |= (1ULL << (local_off & 63));
                }
                word &= (word - 1);
            }
        }
        return chunk_rows;
    }

    // Step 2: Dense scan (no Bucket-A prefilter).
    if (!filter_reader_.has_value()) {
        for (int32_t w = 0; w < num_words; ++w) {
            const int32_t len = std::min<int32_t>(64, chunk_rows - (w << 6));
            uint64_t pass = TailMask(len);
            if (apply_mvcc && vis_excluded_ != nullptr) {
                uint64_t vis =
                    LoadBitmapWord(*vis_excluded_, chunk_start + (w << 6), len);
                execution_->mvcc_filtered_rows +=
                    __builtin_popcountll(pass & vis);
                pass &= ~vis;
            }
            passed_words[w] = pass;
        }
        return chunk_rows;
    }

    int32_t actual_rows = 0;
    const bool produced = execution_->RunPreservingMilvusError([&]() {
        return filter_cursor_->NextBatch(
            chunk_rows, [&](int64_t row_start, const MilvusRecordBatch& batch) {
                VELOX_CHECK_EQ(row_start, chunk_start);
                actual_rows = static_cast<int32_t>(batch.num_rows);
                execution_->scanned_rows += actual_rows;

                if (pushed_spec_.simple_range_pred.has_value()) {
                    const auto& cols =
                        std::get<MilvusRecordBatch::Columns>(batch.data);
                    EvalSimpleRangePredicate(
                        *pushed_spec_.simple_range_pred,
                        cols[pushed_spec_.simple_range_pred->filter_col_idx],
                        actual_rows,
                        passed_words);
                } else {
                    std::vector<v::VectorPtr> children;
                    children.reserve(pushed_spec_.filter_columns.size());
                    if (auto* cols = std::get_if<MilvusRecordBatch::Columns>(
                            &batch.data)) {
                        for (size_t c = 0; c < cols->size(); ++c) {
                            children.push_back(
                                VeloxVectorAdapter::ConvertColumn(
                                    (*cols)[c], actual_rows, *pool_));
                        }
                    } else {
                        auto arrow_rows =
                            VeloxVectorAdapter::Convert(batch, *pool_);
                        for (size_t c = 0; c < arrow_rows->childrenSize(); ++c) {
                            children.push_back(arrow_rows->childAt(c));
                        }
                    }
                    auto input_rv = std::make_shared<v::RowVector>(
                        pool_,
                        pushed_spec_.filter_input_type,
                        nullptr,
                        actual_rows,
                        std::move(children));
                    v::SelectivityVector rows(actual_rows);
                    eval_result_.reset();
                    expr_evaluator_->evaluate(
                        compiled_filter_.get(), rows, *input_rv, eval_result_);
                    ExtractVeloxBoolToPassedWords(
                        eval_result_, actual_rows, passed_words);
                }

                // In-place 64-bit AND NOT MVCC/Delete on the 512B bitmap.
                if (apply_mvcc && vis_excluded_ != nullptr) {
                    const int32_t aw = (actual_rows + 63) >> 6;
                    for (int32_t w = 0; w < aw; ++w) {
                        const int32_t len =
                            std::min<int32_t>(64, actual_rows - (w << 6));
                        uint64_t vis = LoadBitmapWord(
                            *vis_excluded_, row_start + (w << 6), len);
                        const uint64_t dropped = passed_words[w] & vis;
                        execution_->mvcc_filtered_rows +=
                            __builtin_popcountll(dropped);
                        passed_words[w] &= ~vis;
                    }
                }

                if (on_dense_hits) {
                    on_dense_hits(batch, passed_words, actual_rows);
                }
            });
    });

    return produced ? actual_rows : 0;
}

std::optional<v::RowVectorPtr>
MilvusDataSource::NextBitmapSlice(uint64_t size) {
    EnsureBucketAEvaluated();
    EnsureVisibilityLoaded();

    // Large-batch SIMD fast path for dense simple numeric range predicates:
    // scans raw chunks directly via Milvus AVX-512/AVX2 inplace_compare_val
    // into a single split-sized (up to 16M rows = 2 MB) excluded bitmap,
    // enabling zero-copy full-segment handoff to MilvusVectorSearchOperator.
    if (pushed_spec_.simple_range_pred.has_value() &&
        prefilter_excluded_ == nullptr && filter_cursor_.has_value()) {
        constexpr int64_t kMaxSimpleBitmapBatch = 1LL << 24;
        const bool apply_mvcc =
            pushed_spec_.apply_mvcc_in_scan && vis_excluded_ != nullptr;
        const auto& pred = *pushed_spec_.simple_range_pred;

        while (next_row_ < end_row_) {
            if (cancelled_ || execution_->IsCancelled()) {
                split_active_ = false;
                filter_cursor_.reset();
                execution_->CheckCancelled();
                return nullptr;
            }

            const int64_t batch_start = next_row_;
            const int32_t batch_rows = static_cast<int32_t>(std::min<int64_t>(
                kMaxSimpleBitmapBatch, end_row_ - next_row_));
            const int32_t total_words = (batch_rows + 63) >> 6;

            // Allocate 64-bit word-padded buffer so downstream Knowhere
            // BitsetView word reads are always bounds-safe. Skip full-buffer
            // memset since EvalSimpleRangePredicate overwrites every word.
            auto excl_buf =
                v::AlignedBuffer::allocate<uint64_t>(total_words, pool_);
            auto* excl_words = excl_buf->asMutable<uint64_t>();
            if (total_words > 0) {
                excl_words[total_words - 1] = 0ULL;
            }

            int32_t filled = 0;
            bool any_passed = false;
            std::vector<uint64_t> scratch_words;

            while (filled < batch_rows) {
                if (cancelled_ || execution_->IsCancelled()) {
                    split_active_ = false;
                    filter_cursor_.reset();
                    execution_->CheckCancelled();
                    return nullptr;
                }
                const int32_t rem_rows = batch_rows - filled;
                int32_t got = 0;
                const bool produced = execution_->RunPreservingMilvusError(
                    [&]() {
                        return filter_cursor_->NextBatch(
                            rem_rows,
                            [&](int64_t row_start,
                                const MilvusRecordBatch& batch) {
                                got = static_cast<int32_t>(batch.num_rows);
                                execution_->scanned_rows += got;
                                const auto& cols =
                                    std::get<MilvusRecordBatch::Columns>(
                                        batch.data);
                                const auto& col = cols[pred.filter_col_idx];
                                const int32_t nw = (got + 63) >> 6;

                                const bool dst_aligned = ((filled & 63) == 0);
                                uint64_t* target = nullptr;
                                if (dst_aligned) {
                                    target = excl_words + (filled >> 6);
                                } else {
                                    if (static_cast<int32_t>(
                                            scratch_words.size()) < nw) {
                                        scratch_words.resize(
                                            static_cast<size_t>(nw));
                                    }
                                    target = scratch_words.data();
                                }

                                EvalSimpleRangePredicate(
                                    pred, col, got, target);

                                // Invert passed -> excluded and OR MVCC/Delete.
                                const bool vis_word_aligned =
                                    apply_mvcc && ((row_start & 63) == 0);
                                const uint64_t* vis_raw =
                                    vis_word_aligned
                                        ? (reinterpret_cast<const uint64_t*>(
                                               vis_excluded_->data()) +
                                           (row_start >> 6))
                                        : nullptr;
                                const int32_t full_w = got >> 6;
                                uint64_t pass_accum = 0;
                                int64_t mvcc_dropped = 0;

                                for (int32_t w = 0; w < full_w; ++w) {
                                    uint64_t pass = target[w];
                                    if (apply_mvcc) {
                                        const uint64_t vis =
                                            vis_word_aligned
                                                ? vis_raw[w]
                                                : LoadBitmapWord(
                                                      *vis_excluded_,
                                                      row_start + (w << 6),
                                                      64);
                                        mvcc_dropped +=
                                            __builtin_popcountll(pass & vis);
                                        pass &= ~vis;
                                    }
                                    pass_accum |= pass;
                                    target[w] = ~pass;
                                }

                                const int32_t tail = got & 63;
                                if (tail > 0) {
                                    const uint64_t mask = TailMask(tail);
                                    uint64_t pass = target[full_w] & mask;
                                    if (apply_mvcc) {
                                        const uint64_t vis =
                                            vis_word_aligned
                                                ? (vis_raw[full_w] & mask)
                                                : LoadBitmapWord(
                                                      *vis_excluded_,
                                                      row_start + (full_w << 6),
                                                      tail);
                                        mvcc_dropped +=
                                            __builtin_popcountll(pass & vis);
                                        pass &= ~vis;
                                    }
                                    pass_accum |= pass;
                                    target[full_w] = (~pass) & mask;
                                }

                                if (mvcc_dropped > 0) {
                                    execution_->mvcc_filtered_rows +=
                                        mvcc_dropped;
                                }
                                if (pass_accum != 0) {
                                    any_passed = true;
                                }

                                if (!dst_aligned) {
                                    v::bits::copyBits(
                                        target,
                                        0,
                                        excl_words,
                                        static_cast<uint64_t>(filled),
                                        static_cast<uint64_t>(got));
                                }
                            });
                    });
                if (!produced || got <= 0) {
                    break;
                }
                filled += got;
            }

            if (filled <= 0) {
                split_active_ = false;
                filter_cursor_.reset();
                return nullptr;
            }

            next_row_ = batch_start + filled;
            completed_rows_ += static_cast<uint64_t>(filled);

            if (!any_passed) {
                continue;
            }

            auto row_start_vec = std::make_shared<v::ConstantVector<int32_t>>(
                pool_,
                filled,
                /*isNull=*/false,
                v::INTEGER(),
                static_cast<int32_t>(batch_start));
            auto excl_vec = std::make_shared<v::FlatVector<bool>>(
                pool_,
                v::BOOLEAN(),
                /*nulls=*/nullptr,
                filled,
                std::move(excl_buf),
                std::vector<v::BufferPtr>{});

            return std::make_shared<v::RowVector>(
                pool_,
                output_type_,
                nullptr,
                filled,
                std::vector<v::VectorPtr>{
                    std::move(row_start_vec), std::move(excl_vec)});
        }

        split_active_ = false;
        filter_cursor_.reset();
        return nullptr;
    }

    const int32_t max_chunk = static_cast<int32_t>(
        std::min<uint64_t>(size, static_cast<uint64_t>(4096)));

    uint64_t passed_words[64];
    while (next_row_ < end_row_) {
        if (cancelled_ || execution_->IsCancelled()) {
            split_active_ = false;
            filter_cursor_.reset();
            execution_->CheckCancelled();
            return nullptr;
        }
        const int64_t chunk_start = next_row_;
        const int32_t req = static_cast<int32_t>(
            std::min<int64_t>(max_chunk, end_row_ - next_row_));
        const int32_t n = EvaluateChunkPassedBits(
            chunk_start,
            req,
            passed_words,
            /*apply_mvcc=*/pushed_spec_.apply_mvcc_in_scan);
        if (n <= 0) {
            split_active_ = false;
            filter_cursor_.reset();
            return nullptr;
        }
        next_row_ = chunk_start + n;
        completed_rows_ += static_cast<uint64_t>(n);

        // If zero rows passed in this chunk, skip emitting completely (the
        // downstream exclude_bitset_ is already initialized to all-1s).
        const int32_t num_words = (n + 63) >> 6;
        uint64_t any_pass = 0;
        for (int32_t w = 0; w < num_words; ++w) {
            any_pass |= passed_words[w];
        }
        if (any_pass == 0) {
            continue;
        }

        // Emit ConstantVector<int32>(row_start) + FlatVector<bool>(512B excl).
        auto row_start_vec = std::make_shared<v::ConstantVector<int32_t>>(
            pool_,
            n,
            /*isNull=*/false,
            v::INTEGER(),
            static_cast<int32_t>(chunk_start));

        auto excl_buf = v::AlignedBuffer::allocate<bool>(n, pool_);
        auto* excl_words = excl_buf->asMutable<uint64_t>();
        for (int32_t w = 0; w < num_words; ++w) {
            excl_words[w] = ~passed_words[w];
        }
        const int32_t rem = n & 63;
        if (rem > 0) {
            excl_words[num_words - 1] &= TailMask(rem);
        }
        auto excl_vec = std::make_shared<v::FlatVector<bool>>(
            pool_,
            v::BOOLEAN(),
            /*nulls=*/nullptr,
            n,
            std::move(excl_buf),
            std::vector<v::BufferPtr>{});

        return std::make_shared<v::RowVector>(
            pool_,
            output_type_,
            nullptr,
            n,
            std::vector<v::VectorPtr>{
                std::move(row_start_vec), std::move(excl_vec)});
    }

    split_active_ = false;
    filter_cursor_.reset();
    return nullptr;
}

std::optional<v::RowVectorPtr>
MilvusDataSource::NextPushedDownRows(uint64_t size) {
    EnsureBucketAEvaluated();
    EnsureVisibilityLoaded();

    const int32_t target_rows = static_cast<int32_t>(
        std::min<uint64_t>(size, static_cast<uint64_t>(16384)));

    // Unfiltered + all_rows_visible fast path: stream directly from dense
    // OpenScan(ResultOwned) without building hit_offsets or calling Take.
    if (prefilter_excluded_ == nullptr && compiled_filter_ == nullptr &&
        !pushed_spec_.simple_range_pred.has_value() && vis_excluded_ == nullptr &&
        dense_late_cursor_.has_value()) {
        v::RowVectorPtr result;
        const bool produced = execution_->RunPreservingMilvusError([&]() {
            return dense_late_cursor_->NextBatch(
                target_rows,
                [&](int64_t row_start, const MilvusRecordBatch& batch) {
                    const auto num = static_cast<v::vector_size_t>(batch.num_rows);
                    const MilvusRecordBatch::Columns* native_cols = nullptr;
                    v::RowVectorPtr arrow_rows;
                    if (auto* cols = std::get_if<MilvusRecordBatch::Columns>(
                            &batch.data)) {
                        native_cols = cols;
                    } else {
                        arrow_rows = VeloxVectorAdapter::Convert(batch, *pool_);
                    }
                    std::vector<v::VectorPtr> children;
                    children.reserve(output_type_->size());
                    for (const auto& src : pushed_spec_.output_sources) {
                        if (src.late_col_idx >= 0) {
                            if (native_cols != nullptr) {
                                children.push_back(
                                    VeloxVectorAdapter::ConvertColumn(
                                        (*native_cols)[src.late_col_idx],
                                        num,
                                        *pool_));
                            } else {
                                VELOX_CHECK_NOT_NULL(arrow_rows);
                                children.push_back(
                                    arrow_rows->childAt(src.late_col_idx));
                            }
                        } else {
                            auto off_vec =
                                v::BaseVector::create<v::FlatVector<int64_t>>(
                                    v::BIGINT(), num, pool_);
                            auto* raw = off_vec->mutableRawValues();
                            for (v::vector_size_t r = 0; r < num; ++r) {
                                raw[r] = row_start + r;
                            }
                            children.push_back(std::move(off_vec));
                        }
                    }
                    result = std::make_shared<v::RowVector>(
                        pool_, output_type_, nullptr, num, std::move(children));
                    next_row_ = row_start + batch.num_rows;
                    completed_rows_ += static_cast<uint64_t>(batch.num_rows);
                    execution_->scanned_rows += batch.num_rows;
                    execution_->used_dense_scan = true;
                });
        });
        if (!produced) {
            split_active_ = false;
            dense_late_cursor_.reset();
            return nullptr;
        }
        return result;
    }

    const int32_t scan_chunk =
        pushed_spec_.simple_range_pred.has_value() ? 16384 : 4096;

    // Identify output channels that reuse non-nullable numeric filter columns.
    std::vector<std::pair<size_t, ReusedNumericStaging>> reused_staging;
    std::vector<int32_t> out_to_reused(pushed_spec_.output_sources.size(), -1);
    const bool dense_reuse_possible = (prefilter_excluded_ == nullptr);
    if (dense_reuse_possible) {
        for (size_t i = 0; i < pushed_spec_.output_sources.size(); ++i) {
            const auto& src = pushed_spec_.output_sources[i];
            if (src.filter_col_idx >= 0) {
                ReusedNumericStaging st;
                st.type = pushed_spec_.filter_columns[src.filter_col_idx]
                              ->targetType();
                st.Reserve(static_cast<size_t>(target_rows));
                out_to_reused[i] = static_cast<int32_t>(reused_staging.size());
                reused_staging.emplace_back(
                    static_cast<size_t>(src.filter_col_idx), std::move(st));
            }
        }
    }

    std::vector<int64_t> hit_offsets;
    hit_offsets.reserve(static_cast<size_t>(target_rows));

    uint64_t passed_words[256];
    while (next_row_ < end_row_ &&
           static_cast<int32_t>(hit_offsets.size()) < target_rows) {
        if (cancelled_ || execution_->IsCancelled()) {
            split_active_ = false;
            filter_cursor_.reset();
            dense_late_cursor_.reset();
            execution_->CheckCancelled();
            return nullptr;
        }
        const int64_t chunk_start = next_row_;
        const int32_t req = static_cast<int32_t>(
            std::min<int64_t>(scan_chunk, end_row_ - next_row_));

        auto compact_cb = [&](const MilvusRecordBatch& batch,
                              const uint64_t* pw,
                              int32_t actual_rows) {
            if (reused_staging.empty()) {
                return;
            }
            const auto& cols =
                std::get<MilvusRecordBatch::Columns>(batch.data);
            for (auto& [fidx, st] : reused_staging) {
                st.AppendFromBitset(cols[fidx], pw, actual_rows);
            }
        };

        const int32_t n = EvaluateChunkPassedBits(
            chunk_start,
            req,
            passed_words,
            /*apply_mvcc=*/pushed_spec_.apply_mvcc_in_scan,
            reused_staging.empty()
                ? std::function<void(const MilvusRecordBatch&,
                                     const uint64_t*,
                                     int32_t)>{}
                : std::function<void(const MilvusRecordBatch&,
                                     const uint64_t*,
                                     int32_t)>(compact_cb));
        if (n <= 0) {
            break;
        }
        next_row_ = chunk_start + n;

        const int32_t num_words = (n + 63) >> 6;
        for (int32_t w = 0; w < num_words; ++w) {
            uint64_t word = passed_words[w];
            const int32_t base = w << 6;
            while (word != 0) {
                const int32_t bit = __builtin_ctzll(word);
                hit_offsets.push_back(chunk_start + base + bit);
                word &= (word - 1);
            }
        }
    }

    if (hit_offsets.empty()) {
        split_active_ = false;
        filter_cursor_.reset();
        dense_late_cursor_.reset();
        return nullptr;
    }

    const auto num_hits = static_cast<v::vector_size_t>(hit_offsets.size());
    completed_rows_ += static_cast<uint64_t>(num_hits);

    // Perform ONE batched Take for all late-materialized output columns.
    std::optional<MilvusRecordBatch> late_batch;
    const MilvusRecordBatch::Columns* late_native = nullptr;
    v::RowVectorPtr late_arrow;
    if (late_reader_.has_value()) {
        late_batch.emplace(execution_->RunPreservingMilvusError([&]() {
            return late_reader_->Take(
                OffsetView::From(hit_offsets.data(), num_hits));
        }));
        execution_->lookup_rows += num_hits;
        if (auto* cols =
                std::get_if<MilvusRecordBatch::Columns>(&late_batch->data)) {
            late_native = cols;
        } else {
            late_arrow = VeloxVectorAdapter::Convert(*late_batch, *pool_);
        }
    }

    // If sparse Bucket-A prevented dense filter-column compaction, fetch any
    // filter_col_idx columns via one batched Take from filter_reader_.
    std::optional<MilvusRecordBatch> sparse_reused_batch;
    const MilvusRecordBatch::Columns* sparse_reused_native = nullptr;
    if (!dense_reuse_possible && filter_reader_.has_value()) {
        bool need_sparse_filter_out = false;
        for (const auto& src : pushed_spec_.output_sources) {
            if (src.filter_col_idx >= 0) {
                need_sparse_filter_out = true;
                break;
            }
        }
        if (need_sparse_filter_out) {
            sparse_reused_batch.emplace(
                execution_->RunPreservingMilvusError([&]() {
                    return filter_reader_->Take(
                        OffsetView::From(hit_offsets.data(), num_hits));
                }));
            sparse_reused_native = std::get_if<MilvusRecordBatch::Columns>(
                &sparse_reused_batch->data);
        }
    }

    std::vector<v::VectorPtr> children;
    children.reserve(output_type_->size());
    for (size_t i = 0; i < pushed_spec_.output_sources.size(); ++i) {
        const auto& src = pushed_spec_.output_sources[i];
        if (out_to_reused[i] >= 0) {
            children.push_back(
                reused_staging[out_to_reused[i]].second.BuildFlatVector(pool_));
        } else if (src.filter_col_idx >= 0) {
            VELOX_CHECK_NOT_NULL(sparse_reused_native);
            children.push_back(VeloxVectorAdapter::ConvertColumn(
                (*sparse_reused_native)[src.filter_col_idx], num_hits, *pool_));
        } else if (src.late_col_idx >= 0) {
            if (late_native != nullptr) {
                children.push_back(VeloxVectorAdapter::ConvertColumn(
                    (*late_native)[src.late_col_idx], num_hits, *pool_));
            } else {
                VELOX_CHECK_NOT_NULL(late_arrow);
                children.push_back(late_arrow->childAt(src.late_col_idx));
            }
        } else {
            auto off_vec = v::BaseVector::create<v::FlatVector<int64_t>>(
                v::BIGINT(), num_hits, pool_);
            std::memcpy(off_vec->mutableRawValues(),
                        hit_offsets.data(),
                        static_cast<size_t>(num_hits) * sizeof(int64_t));
            children.push_back(std::move(off_vec));
        }
    }

    return std::make_shared<v::RowVector>(
        pool_, output_type_, nullptr, num_hits, std::move(children));
}

std::optional<v::RowVectorPtr>
MilvusDataSource::next(uint64_t size, v::ContinueFuture& /*future*/) {
    if (!split_active_) {
        return nullptr;
    }
    if (cancelled_ || execution_->IsCancelled()) {
        split_active_ = false;
        cursor_.reset();
        filter_cursor_.reset();
        dense_late_cursor_.reset();
        execution_->CheckCancelled();
        return nullptr;
    }
    if (next_row_ >= end_row_) {
        split_active_ = false;
        cursor_.reset();
        filter_cursor_.reset();
        dense_late_cursor_.reset();
        return nullptr;
    }

    if (mode_ == ScanOutputMode::kIndexOnlyBitmap) {
        return NextIndexOnlyBitmap();
    }
    if (mode_ == ScanOutputMode::kBitmapSlices) {
        return NextBitmapSlice(size);
    }
    if (mode_ == ScanOutputMode::kPushedDownRows) {
        return NextPushedDownRows(size);
    }

    EnsureBucketAEvaluated();

    const uint64_t clamped =
        std::min<uint64_t>(size, static_cast<uint64_t>(INT32_MAX));
    VELOX_CHECK_GT(clamped, 0, "MilvusDataSource::next requires size > 0");
    const int64_t max_rows =
        std::min<int64_t>(static_cast<int64_t>(clamped), end_row_ - next_row_);

    // Legacy Path 1: Sparse Bucket-A scalar-index pushdown.
    if (prefilter_excluded_ != nullptr) {
        std::vector<int64_t> offsets;
        offsets.reserve(static_cast<size_t>(std::min<int64_t>(max_rows, 4096)));
        const auto& excluded = *prefilter_excluded_;
        while (next_row_ < end_row_ &&
               static_cast<int64_t>(offsets.size()) < max_rows) {
            if (!excluded[next_row_]) {
                offsets.push_back(next_row_);
            }
            ++next_row_;
        }
        if (offsets.empty()) {
            split_active_ = false;
            return nullptr;
        }
        completed_rows_ += offsets.size();
        execution_->scanned_rows += static_cast<int64_t>(offsets.size());

        if (!reader_.has_value()) {
            return BuildRowVector(offsets, nullptr);
        }
        auto batch = execution_->RunPreservingMilvusError([&]() {
            return reader_->Take(
                OffsetView::From(offsets.data(), offsets.size()));
        });
        return BuildRowVector(offsets, &batch);
    }

    // Legacy Path 2: Dense scan.
    if (!reader_.has_value()) {
        std::vector<int64_t> offsets(static_cast<size_t>(max_rows));
        for (int64_t i = 0; i < max_rows; ++i) {
            offsets[static_cast<size_t>(i)] = next_row_ + i;
        }
        next_row_ += max_rows;
        completed_rows_ += static_cast<uint64_t>(max_rows);
        execution_->scanned_rows += max_rows;
        return BuildRowVector(offsets, nullptr);
    }

    v::RowVectorPtr result;
    const bool produced = execution_->RunPreservingMilvusError([&]() {
        return cursor_->NextBatch(
            max_rows, [&](int64_t row_start, const MilvusRecordBatch& batch) {
                std::vector<int64_t> offsets(
                    static_cast<size_t>(batch.num_rows));
                for (int64_t i = 0; i < batch.num_rows; ++i) {
                    offsets[static_cast<size_t>(i)] = row_start + i;
                }
                result = BuildRowVector(offsets, &batch);
                next_row_ = row_start + batch.num_rows;
                completed_rows_ += static_cast<uint64_t>(batch.num_rows);
                execution_->scanned_rows += batch.num_rows;
            });
    });

    if (!produced) {
        split_active_ = false;
        cursor_.reset();
        return nullptr;
    }
    return result;
}

std::unique_ptr<v::connector::DataSource>
MilvusConnector::createDataSource(
    const v::RowTypePtr& output_type,
    const v::connector::ConnectorTableHandlePtr& table_handle,
    const v::connector::ColumnHandleMap& column_handles,
    v::connector::ConnectorQueryCtx* connector_query_ctx) {
    return std::make_unique<MilvusDataSource>(
        output_type, table_handle, column_handles, connector_query_ctx);
}

void
RegisterMilvusConnector() {
    static std::once_flag once;
    std::call_once(once, []() {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
        if (!v::connector::hasConnector(kMilvusConnectorId)) {
            v::connector::registerConnector(
                std::make_shared<MilvusConnector>(kMilvusConnectorId));
        }
#pragma GCC diagnostic pop
    });
}

}  // namespace milvus::velox_backend
