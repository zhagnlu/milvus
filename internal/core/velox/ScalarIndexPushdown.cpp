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

#include "SegmentExecution.h"

#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "exec/expression/IndexPathSelection.h"
#include "index/contracts/query/INullReader.h"
#include "index/contracts/query/IScalarPredicateReader.h"

namespace milvus::velox_backend {
namespace {

std::optional<index::CompareOp>
ToIndexCompareOp(proto::plan::OpType op) {
    switch (op) {
        case proto::plan::OpType::Equal:
            return index::CompareOp::Equal;
        case proto::plan::OpType::NotEqual:
            return index::CompareOp::NotEqual;
        case proto::plan::OpType::GreaterThan:
            return index::CompareOp::GreaterThan;
        case proto::plan::OpType::GreaterEqual:
            return index::CompareOp::GreaterEqual;
        case proto::plan::OpType::LessThan:
            return index::CompareOp::LessThan;
        case proto::plan::OpType::LessEqual:
            return index::CompareOp::LessEqual;
        default:
            return std::nullopt;
    }
}

template <typename T>
std::optional<T>
ExtractScalarLiteral(const proto::plan::GenericValue& val) {
    if constexpr (std::is_same_v<T, bool>) {
        if (!val.has_bool_val()) {
            return std::nullopt;
        }
        return val.bool_val();
    } else if constexpr (std::is_integral_v<T>) {
        if (!val.has_int64_val()) {
            return std::nullopt;
        }
        const int64_t v = val.int64_val();
        if (v < static_cast<int64_t>(std::numeric_limits<T>::min()) ||
            v > static_cast<int64_t>(std::numeric_limits<T>::max())) {
            return std::nullopt;
        }
        return static_cast<T>(v);
    } else if constexpr (std::is_floating_point_v<T>) {
        T out{};
        if (val.has_float_val()) {
            out = static_cast<T>(val.float_val());
        } else if (val.has_int64_val()) {
            out = static_cast<T>(val.int64_val());
        } else {
            return std::nullopt;
        }
        if (std::isnan(out)) {
            return std::nullopt;
        }
        return out;
    } else {
        return std::nullopt;
    }
}

// Convert a 1=hit bitmap returned by IScalarPredicateReader into a 1=excluded
// bitmap (null-rejecting top-level AND semantics: NULLs are always excluded).
std::optional<TargetBitmap>
FinalizeHitBitmapToExcluded(TargetBitmap hits,
                            const index::IIndexReaderBase* base_reader,
                            int64_t active_count) {
    if (static_cast<int64_t>(hits.size()) != active_count) {
        return std::nullopt;
    }
    if (const auto* null_reader =
            dynamic_cast<const index::INullReader*>(base_reader)) {
        auto not_null = null_reader->IsNotNull();
        if (static_cast<int64_t>(not_null.size()) != active_count) {
            return std::nullopt;
        }
        TargetBitmapView hview(hits.data(), hits.size());
        TargetBitmapView nview(not_null.data(), not_null.size());
        hview.inplace_and(nview, active_count);
    }
    hits.flip();
    return hits;
}

template <typename T>
std::optional<TargetBitmap>
EvalUnaryTyped(const index::IIndexReaderBase* base_reader,
               proto::plan::OpType op,
               const proto::plan::GenericValue& val,
               int64_t active_count) {
    auto cmp_op = ToIndexCompareOp(op);
    if (!cmp_op) {
        return std::nullopt;
    }
    if constexpr (std::is_same_v<T, std::string_view>) {
        if (!val.has_string_val()) {
            return std::nullopt;
        }
        auto* reader =
            dynamic_cast<const index::IScalarPredicateReader<std::string_view>*>(
                base_reader);
        if (!reader) {
            return std::nullopt;
        }
        const std::string& s = val.string_val();
        return FinalizeHitBitmapToExcluded(
            reader->Range(std::string_view(s), *cmp_op),
            base_reader,
            active_count);
    } else {
        auto literal = ExtractScalarLiteral<T>(val);
        if (!literal) {
            return std::nullopt;
        }
        auto* reader =
            dynamic_cast<const index::IScalarPredicateReader<T>*>(base_reader);
        if (!reader) {
            return std::nullopt;
        }
        return FinalizeHitBitmapToExcluded(
            reader->Range(*literal, *cmp_op), base_reader, active_count);
    }
}

template <typename T>
std::optional<TargetBitmap>
EvalBinaryRangeTyped(const index::IIndexReaderBase* base_reader,
                     const proto::plan::GenericValue& lo_val,
                     bool lo_inc,
                     const proto::plan::GenericValue& hi_val,
                     bool hi_inc,
                     int64_t active_count) {
    if constexpr (std::is_same_v<T, std::string_view>) {
        if (!lo_val.has_string_val() || !hi_val.has_string_val()) {
            return std::nullopt;
        }
        auto* reader =
            dynamic_cast<const index::IScalarPredicateReader<std::string_view>*>(
                base_reader);
        if (!reader) {
            return std::nullopt;
        }
        return FinalizeHitBitmapToExcluded(
            reader->Range(std::string_view(lo_val.string_val()),
                          lo_inc,
                          std::string_view(hi_val.string_val()),
                          hi_inc),
            base_reader,
            active_count);
    } else {
        auto lo = ExtractScalarLiteral<T>(lo_val);
        auto hi = ExtractScalarLiteral<T>(hi_val);
        if (!lo || !hi) {
            return std::nullopt;
        }
        auto* reader =
            dynamic_cast<const index::IScalarPredicateReader<T>*>(base_reader);
        if (!reader) {
            return std::nullopt;
        }
        return FinalizeHitBitmapToExcluded(
            reader->Range(*lo, lo_inc, *hi, hi_inc), base_reader, active_count);
    }
}

template <typename T>
std::optional<TargetBitmap>
EvalTermTyped(const index::IIndexReaderBase* base_reader,
              const std::vector<proto::plan::GenericValue>& vals,
              int64_t active_count) {
    if constexpr (std::is_same_v<T, std::string_view>) {
        auto* reader =
            dynamic_cast<const index::IScalarPredicateReader<std::string_view>*>(
                base_reader);
        if (!reader) {
            return std::nullopt;
        }
        std::vector<std::string_view> views;
        views.reserve(vals.size());
        for (const auto& v : vals) {
            if (!v.has_string_val()) {
                return std::nullopt;
            }
            views.emplace_back(v.string_val());
        }
        return FinalizeHitBitmapToExcluded(
            reader->In(views.size(), views.data()), base_reader, active_count);
    } else {
        auto* reader =
            dynamic_cast<const index::IScalarPredicateReader<T>*>(base_reader);
        if (!reader) {
            return std::nullopt;
        }
        auto parsed = std::make_unique<T[]>(vals.size());
        for (size_t i = 0; i < vals.size(); ++i) {
            auto lit = ExtractScalarLiteral<T>(vals[i]);
            if (!lit) {
                return std::nullopt;
            }
            parsed[i] = *lit;
        }
        return FinalizeHitBitmapToExcluded(
            reader->In(vals.size(), parsed.get()),
            base_reader,
            active_count);
    }
}

bool
CanExtractScalarLiteral(DataType dt, const proto::plan::GenericValue& val) {
    switch (dt) {
        case DataType::BOOL:
            return ExtractScalarLiteral<bool>(val).has_value();
        case DataType::INT8:
            return ExtractScalarLiteral<int8_t>(val).has_value();
        case DataType::INT16:
            return ExtractScalarLiteral<int16_t>(val).has_value();
        case DataType::INT32:
            return ExtractScalarLiteral<int32_t>(val).has_value();
        case DataType::INT64:
        case DataType::TIMESTAMPTZ:
            return ExtractScalarLiteral<int64_t>(val).has_value();
        case DataType::FLOAT:
            return ExtractScalarLiteral<float>(val).has_value();
        case DataType::DOUBLE:
            return ExtractScalarLiteral<double>(val).has_value();
        case DataType::VARCHAR:
        case DataType::STRING:
            return val.has_string_val();
        default:
            return false;
    }
}

bool
HasExactScalarPredicateCapability(const segcore::SegmentInternalInterface* seg,
                                  OpContext* op_context,
                                  FieldId field_id,
                                  DataType value_type) {
    exec::ExprIndexRequirement req;
    req.field_id = field_id;
    req.reader = exec::RequiredReader::Predicate;
    req.value_type = value_type;
    req.is_json_field = false;
    // Bucket A only accepts exact scalar indexes (caps.exact == true).
    req.accepts_candidates = false;
    req.require_nested = false;

    auto capabilities = seg->ResolveIndexCapability(op_context, field_id);
    auto decision = exec::DetermineExecPath(req, capabilities);
    return decision.path == exec::ExprExecPath::ScalarIndex &&
           decision.key.has_value();
}

index::IIndexReaderBasePtr
ResolveExactScalarPredicateReader(const segcore::SegmentInternalInterface* seg,
                                  OpContext* op_context,
                                  FieldId field_id,
                                  DataType value_type) {
    exec::ExprIndexRequirement req;
    req.field_id = field_id;
    req.reader = exec::RequiredReader::Predicate;
    req.value_type = value_type;
    req.is_json_field = false;
    // Bucket A only accepts exact scalar indexes (caps.exact == true).
    req.accepts_candidates = false;
    req.require_nested = false;

    auto capabilities = seg->ResolveIndexCapability(op_context, field_id);
    auto decision = exec::DetermineExecPath(req, capabilities);
    if (decision.path != exec::ExprExecPath::ScalarIndex ||
        !decision.key.has_value()) {
        return nullptr;
    }
    return seg->CreateIndexReader(op_context, *decision.key);
}

}  // namespace

bool
MilvusSegmentBackend::CanPushDownScalarIndexPredicate(
    const expr::TypedExprPtr& expr,
    milvus::OpContext* op_context) const {
    if (!expr || seg_->type() != SegmentType::Sealed) {
        return false;
    }

    if (auto* unary =
            dynamic_cast<const expr::UnaryRangeFilterExpr*>(expr.get())) {
        if (!unary->column_.nested_path_.empty() ||
            unary->column_.element_level_) {
            return false;
        }
        if (!ToIndexCompareOp(unary->op_type_).has_value() ||
            !CanExtractScalarLiteral(unary->column_.data_type_, unary->val_)) {
            return false;
        }
        return HasExactScalarPredicateCapability(seg_,
                                                 op_context,
                                                 unary->column_.field_id_,
                                                 unary->column_.data_type_);
    }

    if (auto* range =
            dynamic_cast<const expr::BinaryRangeFilterExpr*>(expr.get())) {
        if (!range->column_.nested_path_.empty() ||
            range->column_.element_level_) {
            return false;
        }
        if (range->column_.data_type_ == DataType::BOOL) {
            return false;
        }
        if (!CanExtractScalarLiteral(range->column_.data_type_,
                                     range->lower_val_) ||
            !CanExtractScalarLiteral(range->column_.data_type_,
                                     range->upper_val_)) {
            return false;
        }
        return HasExactScalarPredicateCapability(seg_,
                                                 op_context,
                                                 range->column_.field_id_,
                                                 range->column_.data_type_);
    }

    if (auto* term = dynamic_cast<const expr::TermFilterExpr*>(expr.get())) {
        if (!term->column_.nested_path_.empty() ||
            term->column_.element_level_ || term->is_in_field_) {
            return false;
        }
        if (term->vals_.empty()) {
            return true;
        }
        for (const auto& v : term->vals_) {
            if (!CanExtractScalarLiteral(term->column_.data_type_, v)) {
                return false;
            }
        }
        return HasExactScalarPredicateCapability(seg_,
                                                 op_context,
                                                 term->column_.field_id_,
                                                 term->column_.data_type_);
    }

    return false;
}

std::optional<TargetBitmap>
MilvusSegmentBackend::TryEvaluateScalarIndexPredicate(
    const expr::TypedExprPtr& expr,
    milvus::OpContext* op_context,
    int64_t active_count) const {
    if (!expr || active_count <= 0 || seg_->type() != SegmentType::Sealed) {
        return std::nullopt;
    }

    if (auto* unary =
            dynamic_cast<const expr::UnaryRangeFilterExpr*>(expr.get())) {
        if (!unary->column_.nested_path_.empty() ||
            unary->column_.element_level_) {
            return std::nullopt;
        }
        auto reader = ResolveExactScalarPredicateReader(
            seg_, op_context, unary->column_.field_id_, unary->column_.data_type_);
        if (!reader) {
            return std::nullopt;
        }
        switch (unary->column_.data_type_) {
            case DataType::BOOL:
                return EvalUnaryTyped<bool>(
                    reader.get(), unary->op_type_, unary->val_, active_count);
            case DataType::INT8:
                return EvalUnaryTyped<int8_t>(
                    reader.get(), unary->op_type_, unary->val_, active_count);
            case DataType::INT16:
                return EvalUnaryTyped<int16_t>(
                    reader.get(), unary->op_type_, unary->val_, active_count);
            case DataType::INT32:
                return EvalUnaryTyped<int32_t>(
                    reader.get(), unary->op_type_, unary->val_, active_count);
            case DataType::INT64:
            case DataType::TIMESTAMPTZ:
                return EvalUnaryTyped<int64_t>(
                    reader.get(), unary->op_type_, unary->val_, active_count);
            case DataType::FLOAT:
                return EvalUnaryTyped<float>(
                    reader.get(), unary->op_type_, unary->val_, active_count);
            case DataType::DOUBLE:
                return EvalUnaryTyped<double>(
                    reader.get(), unary->op_type_, unary->val_, active_count);
            case DataType::VARCHAR:
            case DataType::STRING:
                return EvalUnaryTyped<std::string_view>(
                    reader.get(), unary->op_type_, unary->val_, active_count);
            default:
                return std::nullopt;
        }
    }

    if (auto* range =
            dynamic_cast<const expr::BinaryRangeFilterExpr*>(expr.get())) {
        if (!range->column_.nested_path_.empty() ||
            range->column_.element_level_) {
            return std::nullopt;
        }
        auto reader = ResolveExactScalarPredicateReader(
            seg_, op_context, range->column_.field_id_, range->column_.data_type_);
        if (!reader) {
            return std::nullopt;
        }
        switch (range->column_.data_type_) {
            case DataType::INT8:
                return EvalBinaryRangeTyped<int8_t>(reader.get(),
                                                    range->lower_val_,
                                                    range->lower_inclusive_,
                                                    range->upper_val_,
                                                    range->upper_inclusive_,
                                                    active_count);
            case DataType::INT16:
                return EvalBinaryRangeTyped<int16_t>(reader.get(),
                                                     range->lower_val_,
                                                     range->lower_inclusive_,
                                                     range->upper_val_,
                                                     range->upper_inclusive_,
                                                     active_count);
            case DataType::INT32:
                return EvalBinaryRangeTyped<int32_t>(reader.get(),
                                                     range->lower_val_,
                                                     range->lower_inclusive_,
                                                     range->upper_val_,
                                                     range->upper_inclusive_,
                                                     active_count);
            case DataType::INT64:
            case DataType::TIMESTAMPTZ:
                return EvalBinaryRangeTyped<int64_t>(reader.get(),
                                                     range->lower_val_,
                                                     range->lower_inclusive_,
                                                     range->upper_val_,
                                                     range->upper_inclusive_,
                                                     active_count);
            case DataType::FLOAT:
                return EvalBinaryRangeTyped<float>(reader.get(),
                                                   range->lower_val_,
                                                   range->lower_inclusive_,
                                                   range->upper_val_,
                                                   range->upper_inclusive_,
                                                   active_count);
            case DataType::DOUBLE:
                return EvalBinaryRangeTyped<double>(reader.get(),
                                                    range->lower_val_,
                                                    range->lower_inclusive_,
                                                    range->upper_val_,
                                                    range->upper_inclusive_,
                                                    active_count);
            case DataType::VARCHAR:
            case DataType::STRING:
                return EvalBinaryRangeTyped<std::string_view>(
                    reader.get(),
                    range->lower_val_,
                    range->lower_inclusive_,
                    range->upper_val_,
                    range->upper_inclusive_,
                    active_count);
            default:
                return std::nullopt;
        }
    }

    if (auto* term = dynamic_cast<const expr::TermFilterExpr*>(expr.get())) {
        if (!term->column_.nested_path_.empty() ||
            term->column_.element_level_ || term->is_in_field_) {
            return std::nullopt;
        }
        if (term->vals_.empty()) {
            return TargetBitmap(active_count, true);
        }
        auto reader = ResolveExactScalarPredicateReader(
            seg_, op_context, term->column_.field_id_, term->column_.data_type_);
        if (!reader) {
            return std::nullopt;
        }
        switch (term->column_.data_type_) {
            case DataType::BOOL:
                return EvalTermTyped<bool>(
                    reader.get(), term->vals_, active_count);
            case DataType::INT8:
                return EvalTermTyped<int8_t>(
                    reader.get(), term->vals_, active_count);
            case DataType::INT16:
                return EvalTermTyped<int16_t>(
                    reader.get(), term->vals_, active_count);
            case DataType::INT32:
                return EvalTermTyped<int32_t>(
                    reader.get(), term->vals_, active_count);
            case DataType::INT64:
            case DataType::TIMESTAMPTZ:
                return EvalTermTyped<int64_t>(
                    reader.get(), term->vals_, active_count);
            case DataType::FLOAT:
                return EvalTermTyped<float>(
                    reader.get(), term->vals_, active_count);
            case DataType::DOUBLE:
                return EvalTermTyped<double>(
                    reader.get(), term->vals_, active_count);
            case DataType::VARCHAR:
            case DataType::STRING:
                return EvalTermTyped<std::string_view>(
                    reader.get(), term->vals_, active_count);
            default:
                return std::nullopt;
        }
    }

    return std::nullopt;
}

}  // namespace milvus::velox_backend
