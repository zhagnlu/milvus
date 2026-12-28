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

#include "MilvusVeloxPlanTranslator.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <simdjson.h>
#include <unordered_map>
#include <unordered_set>

#include "MilvusConnector.h"
#include "MilvusLookupNode.h"
#include "MilvusMvccNode.h"
#include "MilvusVectorSearchNode.h"
#include "common/Json.h"
#include "expr/ITypeExpr.h"
#include "pb/plan.pb.h"
namespace milvus::proto::plan {
class PercentileScan;
}
#include "plan/PlanNode.h"
#include "segcore/SnapshotReader.h"
#include "velox/common/memory/Memory.h"
#include "velox/core/Expressions.h"
#include "velox/exec/Aggregate.h"
#include "velox/expression/RegisterSpecialForm.h"
#include "velox/functions/Udf.h"
#include "velox/functions/lib/aggregates/MinMaxAggregateBase.h"
#include "velox/functions/prestosql/Arithmetic.h"
#include "velox/functions/prestosql/Comparisons.h"
#include "velox/functions/prestosql/aggregates/CountAggregate.h"
#include "velox/functions/prestosql/aggregates/SumAggregate.h"

namespace milvus::velox_backend {
namespace v = facebook::velox;

namespace {

template <typename T>
struct NeqFunction {
    VELOX_DEFINE_FUNCTION_TYPES(T);

    template <typename TInput>
    FOLLY_ALWAYS_INLINE void
    call(bool& out, const TInput& lhs, const TInput& rhs) {
        if constexpr (std::is_floating_point_v<TInput>) {
            out = !v::util::floating_point::NaNAwareEquals<TInput>{}(lhs, rhs);
            return;
        }
        out = (lhs != rhs);
    }
};

template <typename T>
struct NotFunction {
    VELOX_DEFINE_FUNCTION_TYPES(T);

    FOLLY_ALWAYS_INLINE void
    call(bool& out, const bool& input) {
        out = !input;
    }
};

template <typename T>
struct IsNullFunction {
    VELOX_DEFINE_FUNCTION_TYPES(T);

    template <typename TInput>
    FOLLY_ALWAYS_INLINE void
    callNullable(bool& out, const TInput* input) {
        out = (input == nullptr);
    }
};

template <typename T>
struct IsNotNullFunction {
    VELOX_DEFINE_FUNCTION_TYPES(T);

    template <typename TInput>
    FOLLY_ALWAYS_INLINE void
    callNullable(bool& out, const TInput* input) {
        out = (input != nullptr);
    }
};

// Custom Milvus scalar function registered directly into Velox:
// Evaluates Milvus JSON_CONTAINS(json_col[pointer], string_val) using simdjson.
template <typename T>
struct MilvusJsonContainsStrFunction {
    VELOX_DEFINE_FUNCTION_TYPES(T);

    FOLLY_ALWAYS_INLINE void
    call(bool& out,
         const arg_type<v::Varchar>& json_doc,
         const arg_type<v::Varchar>& json_pointer,
         const arg_type<v::Varchar>& target) {
        out = false;
        if (json_doc.empty()) {
            return;
        }
        thread_local simdjson::dom::parser parser;
        simdjson::padded_string padded(json_doc.data(), json_doc.size());
        simdjson::dom::element root;
        if (parser.parse(padded).get(root) != simdjson::SUCCESS) {
            return;
        }
        simdjson::dom::element elem = root;
        if (!json_pointer.empty()) {
            std::string_view ptr(json_pointer.data(), json_pointer.size());
            if (root.at_pointer(ptr).get(elem) != simdjson::SUCCESS) {
                return;
            }
        }
        simdjson::dom::array arr;
        if (elem.get_array().get(arr) != simdjson::SUCCESS) {
            return;
        }
        const std::string_view needle(target.data(), target.size());
        for (simdjson::dom::element item : arr) {
            std::string_view s;
            if (item.get_string().get(s) == simdjson::SUCCESS && s == needle) {
                out = true;
                return;
            }
        }
    }
};

template <typename T>
void
RegisterComparisonAndNullForType() {
    v::registerFunction<v::functions::EqFunction, bool, T, T>({"eq"});
    v::registerFunction<NeqFunction, bool, T, T>({"neq"});
    v::registerFunction<v::functions::LtFunction, bool, T, T>({"lt"});
    v::registerFunction<v::functions::LteFunction, bool, T, T>({"lte"});
    v::registerFunction<v::functions::GtFunction, bool, T, T>({"gt"});
    v::registerFunction<v::functions::GteFunction, bool, T, T>({"gte"});
    v::registerFunction<IsNullFunction, bool, T>({"milvus_is_null"});
    v::registerFunction<IsNotNullFunction, bool, T>({"milvus_is_not_null"});
}

template <typename T>
void
RegisterArithmeticForType() {
    v::registerFunction<v::functions::PlusFunction, T, T, T>({"plus"});
    v::registerFunction<v::functions::MinusFunction, T, T, T>({"minus"});
    v::registerFunction<v::functions::MultiplyFunction, T, T, T>({"multiply"});
}

std::optional<std::pair<TargetType, v::TypePtr>>
MapMilvusDataType(DataType dt) {
    switch (dt) {
        case DataType::BOOL:
            return std::make_pair(TargetType::Bool, v::BOOLEAN());
        case DataType::INT8:
            return std::make_pair(TargetType::Int8, v::TINYINT());
        case DataType::INT16:
            return std::make_pair(TargetType::Int16, v::SMALLINT());
        case DataType::INT32:
            return std::make_pair(TargetType::Int32, v::INTEGER());
        case DataType::INT64:
            return std::make_pair(TargetType::Int64, v::BIGINT());
        case DataType::FLOAT:
            return std::make_pair(TargetType::Float, v::REAL());
        case DataType::DOUBLE:
            return std::make_pair(TargetType::Double, v::DOUBLE());
        case DataType::VARCHAR:
        case DataType::STRING:
            return std::make_pair(TargetType::StringView, v::VARCHAR());
        case DataType::JSON:
            return std::make_pair(TargetType::Json, v::VARCHAR());
        default:
            return std::nullopt;
    }
}

std::optional<std::string>
MapCompareOp(proto::plan::OpType op) {
    switch (op) {
        case proto::plan::OpType::Equal:
            return "eq";
        case proto::plan::OpType::NotEqual:
            return "neq";
        case proto::plan::OpType::GreaterThan:
            return "gt";
        case proto::plan::OpType::GreaterEqual:
            return "gte";
        case proto::plan::OpType::LessThan:
            return "lt";
        case proto::plan::OpType::LessEqual:
            return "lte";
        default:
            return std::nullopt;
    }
}

std::optional<std::string>
MapArithOp(proto::plan::ArithOpType op) {
    switch (op) {
        case proto::plan::ArithOpType::Add:
            return "plus";
        case proto::plan::ArithOpType::Sub:
            return "minus";
        case proto::plan::ArithOpType::Mul:
            return "multiply";
        default:
            return std::nullopt;
    }
}

v::core::TypedExprPtr
MakeConstantForType(DataType dt, const proto::plan::GenericValue& val) {
    switch (dt) {
        case DataType::BOOL:
            if (!val.has_bool_val()) {
                return nullptr;
            }
            return std::make_shared<v::core::ConstantTypedExpr>(
                v::BOOLEAN(), v::variant(val.bool_val()));
        case DataType::INT8: {
            if (!val.has_int64_val()) {
                return nullptr;
            }
            const int64_t x = val.int64_val();
            if (x < std::numeric_limits<int8_t>::min() ||
                x > std::numeric_limits<int8_t>::max()) {
                return nullptr;
            }
            return std::make_shared<v::core::ConstantTypedExpr>(
                v::TINYINT(), v::variant(static_cast<int8_t>(x)));
        }
        case DataType::INT16: {
            if (!val.has_int64_val()) {
                return nullptr;
            }
            const int64_t x = val.int64_val();
            if (x < std::numeric_limits<int16_t>::min() ||
                x > std::numeric_limits<int16_t>::max()) {
                return nullptr;
            }
            return std::make_shared<v::core::ConstantTypedExpr>(
                v::SMALLINT(), v::variant(static_cast<int16_t>(x)));
        }
        case DataType::INT32: {
            if (!val.has_int64_val()) {
                return nullptr;
            }
            const int64_t x = val.int64_val();
            if (x < std::numeric_limits<int32_t>::min() ||
                x > std::numeric_limits<int32_t>::max()) {
                return nullptr;
            }
            return std::make_shared<v::core::ConstantTypedExpr>(
                v::INTEGER(), v::variant(static_cast<int32_t>(x)));
        }
        case DataType::INT64:
            if (!val.has_int64_val()) {
                return nullptr;
            }
            return std::make_shared<v::core::ConstantTypedExpr>(
                v::BIGINT(), v::variant(val.int64_val()));
        case DataType::FLOAT: {
            double d = 0.0;
            if (val.has_float_val()) {
                d = val.float_val();
            } else if (val.has_int64_val()) {
                d = static_cast<double>(val.int64_val());
            } else {
                return nullptr;
            }
            return std::make_shared<v::core::ConstantTypedExpr>(
                v::REAL(), v::variant(static_cast<float>(d)));
        }
        case DataType::DOUBLE: {
            double d = 0.0;
            if (val.has_float_val()) {
                d = val.float_val();
            } else if (val.has_int64_val()) {
                d = static_cast<double>(val.int64_val());
            } else {
                return nullptr;
            }
            return std::make_shared<v::core::ConstantTypedExpr>(
                v::DOUBLE(), v::variant(d));
        }
        case DataType::VARCHAR:
        case DataType::STRING:
            if (!val.has_string_val()) {
                return nullptr;
            }
            return std::make_shared<v::core::ConstantTypedExpr>(
                v::VARCHAR(), v::variant(val.string_val()));
        default:
            return nullptr;
    }
}

void
FlattenTopLevelAnd(const expr::TypedExprPtr& expr,
                   std::vector<expr::TypedExprPtr>& out) {
    if (!expr) {
        return;
    }
    if (auto* bin = dynamic_cast<const expr::LogicalBinaryExpr*>(expr.get())) {
        if (bin->op_type_ == expr::LogicalBinaryExpr::OpType::And) {
            FlattenTopLevelAnd(bin->inputs()[0], out);
            FlattenTopLevelAnd(bin->inputs()[1], out);
            return;
        }
    }
    out.push_back(expr);
}

bool
CanPushDownToScalarIndex(const expr::TypedExprPtr& expr,
                         const SegmentExecutionBackend* segment) {
    if (!expr || !segment) {
        return false;
    }
    if (auto* unary =
            dynamic_cast<const expr::UnaryRangeFilterExpr*>(expr.get())) {
        return unary->column_.nested_path_.empty() &&
               !unary->column_.element_level_ &&
               segment->HasIndex(unary->column_.field_id_);
    }
    if (auto* bin =
            dynamic_cast<const expr::BinaryRangeFilterExpr*>(expr.get())) {
        return bin->column_.nested_path_.empty() &&
               !bin->column_.element_level_ &&
               segment->HasIndex(bin->column_.field_id_);
    }
    if (auto* term = dynamic_cast<const expr::TermFilterExpr*>(expr.get())) {
        return term->column_.nested_path_.empty() &&
               !term->column_.element_level_ &&
               segment->HasIndex(term->column_.field_id_);
    }
    return false;
}

// Pure plan-time Bucket-A vs Bucket-C classification (ZERO index I/O, ZERO
// reader creation, ZERO bitmap evaluation). Actual Bucket-A index evaluation
// runs at execution time inside MilvusDataSource::next() under Velox
// OperatorStats and cancellation.
struct BucketClassifyResult {
    std::vector<expr::TypedExprPtr> bucket_a_exprs;
    std::vector<expr::TypedExprPtr> bucket_c_exprs;
};

BucketClassifyResult
ClassifyBucketA(const std::vector<expr::TypedExprPtr>& conjuncts,
                SegmentExecution& execution,
                const TranslatorOptions& options) {
    BucketClassifyResult res;
    for (const auto& c : conjuncts) {
        if (dynamic_cast<const expr::AlwaysTrueExpr*>(c.get())) {
            continue;
        }
        if (options.enable_index_pushdown) {
            if (options.index_evaluator) {
                if (CanPushDownToScalarIndex(c, execution.segment.get())) {
                    res.bucket_a_exprs.push_back(c);
                    continue;
                }
            } else {
                if (execution.segment->CanPushDownScalarIndexPredicate(
                        c, &execution.op_context)) {
                    res.bucket_a_exprs.push_back(c);
                    continue;
                }
            }
        }
        res.bucket_c_exprs.push_back(c);
    }
    return res;
}

class ExprTranslator {
 public:
    explicit ExprTranslator(const SchemaPtr& schema) : schema_(schema) {
    }

    v::core::TypedExprPtr
    Translate(const expr::TypedExprPtr& expr) {
        if (!expr) {
            return nullptr;
        }
        if (dynamic_cast<const expr::AlwaysTrueExpr*>(expr.get())) {
            return std::make_shared<v::core::ConstantTypedExpr>(
                v::BOOLEAN(), v::variant(true));
        }
        if (auto* bin =
                dynamic_cast<const expr::LogicalBinaryExpr*>(expr.get())) {
            auto lhs = Translate(bin->inputs()[0]);
            auto rhs = Translate(bin->inputs()[1]);
            if (!lhs || !rhs) {
                return nullptr;
            }
            const std::string op =
                (bin->op_type_ == expr::LogicalBinaryExpr::OpType::And)
                    ? "and"
                    : "or";
            return std::make_shared<v::core::CallTypedExpr>(
                v::BOOLEAN(), op, std::vector<v::core::TypedExprPtr>{lhs, rhs});
        }
        if (auto* un =
                dynamic_cast<const expr::LogicalUnaryExpr*>(expr.get())) {
            if (un->op_type_ !=
                expr::LogicalUnaryExpr::OpType::LogicalNot) {
                return nullptr;
            }
            auto child = Translate(un->inputs()[0]);
            if (!child) {
                return nullptr;
            }
            return std::make_shared<v::core::CallTypedExpr>(
                v::BOOLEAN(), "not", std::vector<v::core::TypedExprPtr>{child});
        }
        if (auto* unary =
                dynamic_cast<const expr::UnaryRangeFilterExpr*>(expr.get())) {
            if (!unary->column_.nested_path_.empty() ||
                unary->column_.element_level_) {
                return nullptr;
            }
            auto op = MapCompareOp(unary->op_type_);
            if (!op) {
                return nullptr;
            }
            auto field = RegisterColumn(
                unary->column_.field_id_, unary->column_.data_type_);
            auto constant =
                MakeConstantForType(unary->column_.data_type_, unary->val_);
            if (!field || !constant) {
                return nullptr;
            }
            return std::make_shared<v::core::CallTypedExpr>(
                v::BOOLEAN(),
                *op,
                std::vector<v::core::TypedExprPtr>{field, constant});
        }
        if (auto* range =
                dynamic_cast<const expr::BinaryRangeFilterExpr*>(expr.get())) {
            if (!range->column_.nested_path_.empty() ||
                range->column_.element_level_) {
                return nullptr;
            }
            auto field = RegisterColumn(
                range->column_.field_id_, range->column_.data_type_);
            auto lo = MakeConstantForType(range->column_.data_type_,
                                          range->lower_val_);
            auto hi = MakeConstantForType(range->column_.data_type_,
                                          range->upper_val_);
            if (!field || !lo || !hi) {
                return nullptr;
            }
            auto lo_cmp = std::make_shared<v::core::CallTypedExpr>(
                v::BOOLEAN(),
                range->lower_inclusive_ ? "gte" : "gt",
                std::vector<v::core::TypedExprPtr>{field, lo});
            auto hi_cmp = std::make_shared<v::core::CallTypedExpr>(
                v::BOOLEAN(),
                range->upper_inclusive_ ? "lte" : "lt",
                std::vector<v::core::TypedExprPtr>{field, hi});
            return std::make_shared<v::core::CallTypedExpr>(
                v::BOOLEAN(),
                "and",
                std::vector<v::core::TypedExprPtr>{lo_cmp, hi_cmp});
        }
        if (auto* arith = dynamic_cast<const expr::BinaryArithOpEvalRangeExpr*>(
                expr.get())) {
            if (!arith->column_.nested_path_.empty() ||
                arith->column_.element_level_) {
                return nullptr;
            }
            auto cmp_op = MapCompareOp(arith->op_type_);
            auto arith_op = MapArithOp(arith->arith_op_type_);
            if (!cmp_op || !arith_op) {
                return nullptr;
            }
            auto field = RegisterColumn(
                arith->column_.field_id_, arith->column_.data_type_);
            auto rhs = MakeConstantForType(arith->column_.data_type_,
                                           arith->right_operand_);
            auto val = MakeConstantForType(arith->column_.data_type_,
                                           arith->value_);
            if (!field || !rhs || !val) {
                return nullptr;
            }
            auto arith_call = std::make_shared<v::core::CallTypedExpr>(
                field->type(),
                *arith_op,
                std::vector<v::core::TypedExprPtr>{field, rhs});
            return std::make_shared<v::core::CallTypedExpr>(
                v::BOOLEAN(),
                *cmp_op,
                std::vector<v::core::TypedExprPtr>{arith_call, val});
        }
        if (auto* cmp = dynamic_cast<const expr::CompareExpr*>(expr.get())) {
            if (cmp->left_data_type_ != cmp->right_data_type_) {
                return nullptr;
            }
            auto op = MapCompareOp(cmp->op_type_);
            if (!op) {
                return nullptr;
            }
            auto lhs =
                RegisterColumn(cmp->left_field_id_, cmp->left_data_type_);
            auto rhs =
                RegisterColumn(cmp->right_field_id_, cmp->right_data_type_);
            if (!lhs || !rhs) {
                return nullptr;
            }
            return std::make_shared<v::core::CallTypedExpr>(
                v::BOOLEAN(),
                *op,
                std::vector<v::core::TypedExprPtr>{lhs, rhs});
        }
        if (auto* null_expr = dynamic_cast<const expr::NullExpr*>(expr.get())) {
            if (!null_expr->column_.nested_path_.empty() ||
                null_expr->column_.element_level_) {
                return nullptr;
            }
            auto field = RegisterColumn(
                null_expr->column_.field_id_, null_expr->column_.data_type_);
            if (!field) {
                return nullptr;
            }
            const std::string fn =
                (null_expr->op_ == proto::plan::NullExpr_NullOp_IsNull)
                    ? "milvus_is_null"
                    : "milvus_is_not_null";
            return std::make_shared<v::core::CallTypedExpr>(
                v::BOOLEAN(), fn, std::vector<v::core::TypedExprPtr>{field});
        }
        if (auto* jc =
                dynamic_cast<const expr::JsonContainsExpr*>(expr.get())) {
            if (jc->column_.data_type_ != DataType::JSON ||
                jc->op_ != proto::plan::JSONContainsExpr_JSONOp_Contains ||
                jc->vals_.size() != 1 || !jc->vals_[0].has_string_val()) {
                return nullptr;
            }
            auto field =
                RegisterColumn(jc->column_.field_id_, DataType::JSON);
            if (!field) {
                return nullptr;
            }
            const std::string pointer =
                milvus::Json::pointer(jc->column_.nested_path_);
            auto ptr_const = std::make_shared<v::core::ConstantTypedExpr>(
                v::VARCHAR(), v::variant(pointer));
            auto val_const = std::make_shared<v::core::ConstantTypedExpr>(
                v::VARCHAR(), v::variant(jc->vals_[0].string_val()));
            return std::make_shared<v::core::CallTypedExpr>(
                v::BOOLEAN(),
                "milvus_json_contains_str",
                std::vector<v::core::TypedExprPtr>{
                    field, ptr_const, val_const});
        }
        return nullptr;
    }

    struct ScannedField {
        FieldId field_id;
        std::string col_name;
        TargetType target_type;
        v::TypePtr velox_type;
    };

    const std::vector<ScannedField>&
    requiredFields() const {
        return fields_;
    }

 private:
    v::core::FieldAccessTypedExprPtr
    RegisterColumn(FieldId field_id, DataType dt) {
        auto mapped = MapMilvusDataType(dt);
        if (!mapped) {
            return nullptr;
        }
        auto it = field_index_.find(field_id.get());
        if (it != field_index_.end()) {
            const auto& f = fields_[it->second];
            return std::make_shared<v::core::FieldAccessTypedExpr>(
                f.velox_type, f.col_name);
        }
        std::string name = "f_" + std::to_string(field_id.get());
        if (schema_ && schema_->get_fields().count(field_id)) {
            name = schema_->operator[](field_id).get_name().get();
        }
        field_index_[field_id.get()] = fields_.size();
        fields_.push_back(
            {field_id, name, mapped->first, mapped->second});
        return std::make_shared<v::core::FieldAccessTypedExpr>(
            mapped->second, name);
    }

    SchemaPtr schema_;
    std::unordered_map<int64_t, size_t> field_index_;
    std::vector<ScannedField> fields_;
};

}  // namespace

void
EnsureVeloxRuntimeInitialized() {
    static std::once_flag once;
    std::call_once(once, []() {
        if (!v::memory::MemoryManager::testInstance()) {
            v::memory::MemoryManager::initialize({});
        }
        v::exec::registerFunctionCallToSpecialForms();

        RegisterComparisonAndNullForType<bool>();
        RegisterComparisonAndNullForType<int8_t>();
        RegisterComparisonAndNullForType<int16_t>();
        RegisterComparisonAndNullForType<int32_t>();
        RegisterComparisonAndNullForType<int64_t>();
        RegisterComparisonAndNullForType<float>();
        RegisterComparisonAndNullForType<double>();
        RegisterComparisonAndNullForType<v::Varchar>();

        RegisterArithmeticForType<int8_t>();
        RegisterArithmeticForType<int16_t>();
        RegisterArithmeticForType<int32_t>();
        RegisterArithmeticForType<int64_t>();
        RegisterArithmeticForType<float>();
        RegisterArithmeticForType<double>();

        v::registerFunction<NotFunction, bool, bool>({"not"});
        v::registerFunction<MilvusJsonContainsStrFunction,
                            bool,
                            v::Varchar,
                            v::Varchar,
                            v::Varchar>({"milvus_json_contains_str"});

        // Register SQL aggregate functions: count, sum, min, max.
        v::aggregate::prestosql::registerCountAggregate(
            {"count"}, /*withCompanionFunctions=*/false, /*overwrite=*/false);
        v::aggregate::prestosql::registerSumAggregate(
            {"sum"}, /*withCompanionFunctions=*/false, /*overwrite=*/false);
        {
            auto min_max_sigs = []() {
                std::vector<std::shared_ptr<v::exec::AggregateFunctionSignature>>
                    sigs;
                sigs.push_back(v::exec::AggregateFunctionSignatureBuilder()
                                   .orderableTypeVariable("T")
                                   .returnType("T")
                                   .intermediateType("T")
                                   .argumentType("T")
                                   .build());
                return sigs;
            };
            v::exec::registerAggregateFunction(
                std::vector<std::string>{"min"},
                min_max_sigs(),
                v::functions::aggregate::getMinFunctionFactory(
                    "min",
                    v::CompareFlags::NullHandlingMode::kNullAsIndeterminate,
                    v::TimestampPrecision::kMilliseconds),
                {.orderSensitive = false, .ignoreNullInputs = true},
                /*registerCompanionFunctions=*/false,
                /*overwrite=*/false);
            v::exec::registerAggregateFunction(
                std::vector<std::string>{"max"},
                min_max_sigs(),
                v::functions::aggregate::getMaxFunctionFactory(
                    "max",
                    v::CompareFlags::NullHandlingMode::kNullAsIndeterminate,
                    v::TimestampPrecision::kMilliseconds),
                {.orderSensitive = false, .ignoreNullInputs = true},
                /*registerCompanionFunctions=*/false,
                /*overwrite=*/false);
        }

        RegisterMilvusConnector();
        RegisterMilvusOperators();
    });
}

std::vector<std::pair<int64_t, int64_t>>
ComputePlannedSplits(int64_t active_count,
                     bool force_single_split,
                     const SplitPlanConfig& config) {
    if (!config.explicit_ranges.empty()) {
        return config.explicit_ranges;
    }
    if (active_count <= 0) {
        return {{0, 0}};
    }

    int32_t num_splits = 1;
    if (!force_single_split) {
        switch (config.policy) {
            case SplitPolicy::kSingle:
                num_splits = 1;
                break;
            case SplitPolicy::kMulti:
                num_splits = std::max<int32_t>(1, config.target_split_count);
                break;
            case SplitPolicy::kAuto:
                if (config.target_split_count > 1 &&
                    active_count >= config.auto_multi_split_min_rows) {
                    num_splits = config.target_split_count;
                }
                break;
        }
    }

    if (num_splits <= 1 || active_count <= 64) {
        return {{0, active_count}};
    }

    // Align every split boundary to 64 rows (64-bit bitmap word boundary) so
    // downstream bitmap assembly stays on fast word-aligned memcpy paths.
    const int64_t raw_chunk =
        (active_count + static_cast<int64_t>(num_splits) - 1) /
        static_cast<int64_t>(num_splits);
    const int64_t aligned_chunk = ((raw_chunk + 63) / 64) * 64;

    std::vector<std::pair<int64_t, int64_t>> ranges;
    ranges.reserve(static_cast<size_t>(num_splits));
    for (int64_t start = 0; start < active_count; start += aligned_chunk) {
        ranges.emplace_back(start,
                            std::min<int64_t>(aligned_chunk,
                                              active_count - start));
    }
    return ranges;
}

std::optional<TranslatedVectorPlan>
TranslateVectorPlan(const query::VectorPlanNode& plan,
                    const std::shared_ptr<SegmentExecution>& execution,
                    const TranslatorOptions& options) {
    EnsureVeloxRuntimeInitialized();

    if (!execution || !execution->segment || !execution->snapshot) {
        return std::nullopt;
    }
    if (execution->segment->type() != SegmentType::Sealed) {
        return std::nullopt;
    }
    if (plan.search_info_.iterative_filter_execution ||
        plan.search_info_.has_group_by() ||
        plan.search_info_.element_level() ||
        plan.search_info_.iterator_v2_info_.has_value() ||
        plan.search_info_.materialized_view_involved ||
        plan.search_info_.json_path_.has_value() ||
        plan.search_info_.global_refine_enable_) {
        return std::nullopt;
    }
    if (execution->placeholder_group != nullptr &&
        !execution->placeholder_group->empty() &&
        execution->placeholder_group->at(0).element_level_) {
        return std::nullopt;
    }
    if (execution->schema &&
        execution->schema->get_ttl_field_id().has_value()) {
        return std::nullopt;
    }

    // Walk Milvus plan chain bottom-up from root:
    // Expects: [FilterBitsNode] -> MvccNode -> VectorSearchNode
    auto vs_node =
        std::dynamic_pointer_cast<const plan::VectorSearchNode>(plan.plannodes_);
    if (!vs_node || vs_node->sources().size() != 1) {
        return std::nullopt;
    }
    auto mvcc_node =
        std::dynamic_pointer_cast<const plan::MvccNode>(vs_node->sources()[0]);
    if (!mvcc_node) {
        return std::nullopt;
    }

    std::shared_ptr<const plan::FilterBitsNode> filter_node;
    if (!mvcc_node->sources().empty()) {
        if (mvcc_node->sources().size() != 1) {
            return std::nullopt;
        }
        filter_node = std::dynamic_pointer_cast<const plan::FilterBitsNode>(
            mvcc_node->sources()[0]);
        if (!filter_node || !filter_node->sources().empty()) {
            return std::nullopt;
        }
    }

    // Step 1: Flatten top-level AND conjuncts.
    std::vector<expr::TypedExprPtr> conjuncts;
    if (filter_node) {
        FlattenTopLevelAnd(filter_node->filter(), conjuncts);
    }

    // Step 2: Pure plan-time bucket classification (ZERO index evaluation).
    auto split = ClassifyBucketA(conjuncts, *execution, options);
    auto& bucket_a_exprs = split.bucket_a_exprs;
    auto& bucket_c_exprs = split.bucket_c_exprs;

    TranslatedVectorPlan out;
    out.pushed_index_predicates = bucket_a_exprs.size();
    out.residual_predicates = bucket_c_exprs.size();

    // W1 Fast path: NO scalar predicates at all -> MilvusSearchSourceNode.
    if (bucket_a_exprs.empty() && bucket_c_exprs.empty()) {
        out.root = std::make_shared<MilvusSearchSourceNode>(
            "milvus_search_source_0",
            execution,
            /*apply_visibility=*/true,
            options.emit_search_row_vector);
        out.used_fast_path = true;
        return out;
    }

    // W2 Method 1: pure Bucket-A scalar index (no residual predicates) ->
    // standard Velox TableScan[kIndexOnlyBitmap] -> MilvusVectorSearchNode.
    // Index evaluation happens at execution time inside MilvusDataSource::next()
    // and emits ONE whole-split bitmap batch with zero physical column scans.
    if (bucket_c_exprs.empty()) {
        // Pure scalar index returns a segment-wide bitmap in one shot, so
        // plan-time policy forces a single full-segment split unless caller
        // explicitly injected custom split_ranges.
        out.planned_splits = ComputePlannedSplits(
            execution->active_count,
            /*force_single_split=*/true,
            options.split_plan);
        out.is_single_split =
            (out.planned_splits.size() == 1 &&
             out.planned_splits[0].first == 0 &&
             out.planned_splits[0].second == execution->active_count);

        PushedScanSpec spec;
        spec.mode = ScanOutputMode::kIndexOnlyBitmap;
        spec.bucket_a_exprs = std::move(bucket_a_exprs);
        spec.index_evaluator = options.index_evaluator;
        spec.apply_mvcc_in_scan = !options.preserve_pre_mvcc_for_cache;
        spec.single_full_split = out.is_single_split;

        auto scan_row_type = v::ROW(
            {kBatchRowStartColumnName, kExcludedBitmapColumnName},
            {v::INTEGER(), v::BOOLEAN()});
        v::connector::ColumnHandleMap empty_assignments;
        auto table_handle = std::make_shared<MilvusTableHandle>(
            "milvus_segment_" +
                std::to_string(execution->segment->get_segment_id()),
            execution,
            std::move(spec));

        const v::core::PlanNodeId scan_id = "milvus_table_scan_0";
        auto scan_node = std::make_shared<v::core::TableScanNode>(
            scan_id,
            std::move(scan_row_type),
            std::move(table_handle),
            empty_assignments);
        auto vector_search_node = std::make_shared<MilvusVectorSearchNode>(
            "milvus_vector_search_1",
            std::move(scan_node),
            /*offset_channel=*/0,
            execution,
            /*apply_visibility=*/options.preserve_pre_mvcc_for_cache,
            options.emit_search_row_vector,
            /*bitmap_input_mode=*/true);

        out.root = std::move(vector_search_node);
        out.table_scan_node_id = scan_id;
        out.used_fast_path = false;
        out.used_index_only_scan = true;
        return out;
    }

    // Step 3: Translate residual Bucket-C expressions into Velox ITypedExpr.
    ExprTranslator expr_translator(execution->schema);
    std::vector<v::core::TypedExprPtr> velox_conjuncts;
    velox_conjuncts.reserve(bucket_c_exprs.size());
    for (const auto& c : bucket_c_exprs) {
        auto translated = expr_translator.Translate(c);
        if (!translated) {
            return std::nullopt;
        }
        velox_conjuncts.push_back(std::move(translated));
    }

    v::core::TypedExprPtr filter_expr = velox_conjuncts[0];
    if (velox_conjuncts.size() > 1) {
        filter_expr = std::make_shared<v::core::CallTypedExpr>(
            v::BOOLEAN(), "and", std::move(velox_conjuncts));
    }

    // Verify every required physical column is readable via SnapshotReader.
    const auto& req_fields = expr_translator.requiredFields();
    if (!req_fields.empty()) {
        std::vector<segcore::ReaderProjection> check_proj;
        check_proj.reserve(req_fields.size());
        for (const auto& f : req_fields) {
            check_proj.push_back({f.field_id, f.target_type});
        }
        auto bound = segcore::TryBindSegmentReader(
            &execution->op_context, *execution->snapshot, check_proj);
        if (!bound.has_value()) {
            return std::nullopt;
        }
    }

    // Helper: extract Granularity-B SIMD simple range predicate when enabled.
    auto try_extract_simple_range =
        [&](const std::vector<expr::TypedExprPtr>& exprs,
            const std::vector<ExprTranslator::ScannedField>& fcols)
        -> std::optional<SimpleRangePredicate> {
        if (!options.enable_simd_fast_path || exprs.size() != 1 ||
            fcols.size() != 1) {
            return std::nullopt;
        }
        auto* unary =
            dynamic_cast<const expr::UnaryRangeFilterExpr*>(exprs[0].get());
        if (!unary || !unary->column_.nested_path_.empty() ||
            unary->column_.element_level_) {
            return std::nullopt;
        }
        if (unary->column_.field_id_ != fcols[0].field_id) {
            return std::nullopt;
        }
        if (!MapCompareOp(unary->op_type_).has_value()) {
            return std::nullopt;
        }
        SimpleRangePredicate p;
        p.filter_col_idx = 0;
        p.target_type = fcols[0].target_type;
        p.op = unary->op_type_;
        switch (p.target_type) {
            case TargetType::Int8:
            case TargetType::Int16:
            case TargetType::Int32:
            case TargetType::Int64:
                if (!unary->val_.has_int64_val()) {
                    return std::nullopt;
                }
                p.int_val = unary->val_.int64_val();
                return p;
            case TargetType::Float:
            case TargetType::Double:
                if (unary->val_.has_float_val()) {
                    p.float_val = unary->val_.float_val();
                } else if (unary->val_.has_int64_val()) {
                    p.float_val = static_cast<double>(unary->val_.int64_val());
                } else {
                    return std::nullopt;
                }
                return p;
            default:
                return std::nullopt;
        }
    };

    if (options.use_route_a) {
        // W3 Route A: TableScan[kBitmapSlices] -> MilvusVectorSearchNode.
        // Zero __segment_offset creation, zero separate FilterNode!
        out.planned_splits = ComputePlannedSplits(
            execution->active_count,
            /*force_single_split=*/false,
            options.split_plan);
        out.is_single_split =
            (out.planned_splits.size() == 1 &&
             out.planned_splits[0].first == 0 &&
             out.planned_splits[0].second == execution->active_count);

        PushedScanSpec spec;
        spec.mode = ScanOutputMode::kBitmapSlices;
        spec.bucket_a_exprs = std::move(bucket_a_exprs);
        spec.index_evaluator = options.index_evaluator;
        spec.pushed_filter = filter_expr;
        spec.simple_range_pred =
            try_extract_simple_range(bucket_c_exprs, req_fields);
        spec.apply_mvcc_in_scan = !options.preserve_pre_mvcc_for_cache;
        spec.single_full_split = out.is_single_split;

        std::vector<std::string> fnames;
        std::vector<v::TypePtr> ftypes;
        for (const auto& f : req_fields) {
            fnames.push_back(f.col_name);
            ftypes.push_back(f.velox_type);
            spec.filter_columns.push_back(std::make_shared<MilvusColumnHandle>(
                f.col_name, f.field_id, f.target_type, f.velox_type));
            out.scanned_physical_fields.push_back(f.field_id);
        }
        spec.filter_input_type = v::ROW(std::move(fnames), std::move(ftypes));

        auto scan_row_type = v::ROW(
            {kBatchRowStartColumnName, kExcludedBitmapColumnName},
            {v::INTEGER(), v::BOOLEAN()});
        v::connector::ColumnHandleMap empty_assignments;
        auto table_handle = std::make_shared<MilvusTableHandle>(
            "milvus_segment_" +
                std::to_string(execution->segment->get_segment_id()),
            execution,
            std::move(spec));

        const v::core::PlanNodeId scan_id = "milvus_table_scan_0";
        auto scan_node = std::make_shared<v::core::TableScanNode>(
            scan_id,
            std::move(scan_row_type),
            std::move(table_handle),
            empty_assignments);
        auto vector_search_node = std::make_shared<MilvusVectorSearchNode>(
            "milvus_vector_search_1",
            std::move(scan_node),
            /*offset_channel=*/0,
            execution,
            /*apply_visibility=*/options.preserve_pre_mvcc_for_cache,
            options.emit_search_row_vector,
            /*bitmap_input_mode=*/true);

        out.root = std::move(vector_search_node);
        out.table_scan_node_id = scan_id;
        out.used_fast_path = false;
        return out;
    }

    // Step 4 (Legacy Option B): TableScanNode -> FilterNode -> MilvusVectorSearchNode.
    out.planned_splits = ComputePlannedSplits(
        execution->active_count,
        /*force_single_split=*/false,
        options.split_plan);
    out.is_single_split =
        (out.planned_splits.size() == 1 &&
         out.planned_splits[0].first == 0 &&
         out.planned_splits[0].second == execution->active_count);

    std::vector<std::string> scan_names;
    std::vector<v::TypePtr> scan_types;
    v::connector::ColumnHandleMap assignments;

    // Channel 0 is always the synthetic __segment_offset column.
    scan_names.push_back(kSegmentOffsetColumnName);
    scan_types.push_back(v::BIGINT());
    assignments[kSegmentOffsetColumnName] = MilvusColumnHandle::SegmentOffset();

    for (const auto& f : req_fields) {
        scan_names.push_back(f.col_name);
        scan_types.push_back(f.velox_type);
        assignments[f.col_name] = std::make_shared<MilvusColumnHandle>(
            f.col_name, f.field_id, f.target_type, f.velox_type);
        out.scanned_physical_fields.push_back(f.field_id);
    }

    auto scan_row_type = v::ROW(std::move(scan_names), std::move(scan_types));
    PushedScanSpec legacy_spec;
    legacy_spec.mode = ScanOutputMode::kLegacyRows;
    legacy_spec.bucket_a_exprs = std::move(bucket_a_exprs);
    legacy_spec.index_evaluator = options.index_evaluator;
    auto table_handle = std::make_shared<MilvusTableHandle>(
        "milvus_segment_" +
            std::to_string(execution->segment->get_segment_id()),
        execution,
        std::move(legacy_spec));

    const v::core::PlanNodeId scan_id = "milvus_table_scan_0";
    auto scan_node = std::make_shared<v::core::TableScanNode>(
        scan_id, std::move(scan_row_type), std::move(table_handle), assignments);
    auto velox_filter_node = std::make_shared<v::core::FilterNode>(
        "velox_filter_1", std::move(filter_expr), std::move(scan_node));
    auto vector_search_node = std::make_shared<MilvusVectorSearchNode>(
        "milvus_vector_search_2",
        std::move(velox_filter_node),
        /*offset_channel=*/0,
        execution,
        /*apply_visibility=*/true,
        options.emit_search_row_vector,
        /*bitmap_input_mode=*/false);

    out.root = std::move(vector_search_node);
    out.table_scan_node_id = scan_id;
    out.used_fast_path = false;
    return out;
}

std::optional<TranslatedRetrievePlan>
TranslateRetrievePlan(const query::RetrievePlanNode& plan,
                      const std::shared_ptr<SegmentExecution>& execution,
                      const TranslatorOptions& options) {
    EnsureVeloxRuntimeInitialized();

    if (!execution || !execution->segment || !execution->snapshot ||
        !execution->schema) {
        return std::nullopt;
    }
    if (execution->segment->type() != SegmentType::Sealed) {
        return std::nullopt;
    }
    if (execution->schema->get_ttl_field_id().has_value()) {
        return std::nullopt;
    }
    if (!plan.plannodes_ || plan.has_percentile_ ||
        plan.query_iterator_cursor_.has_value()) {
        return std::nullopt;
    }

    // Walk Milvus retrieve plan chain top-down:
    // [OrderByNode] -> [AggregationNode] -> ProjectNode -> MvccNode -> [FilterBitsNode]
    plan::PlanNodePtr cur = plan.plannodes_;
    std::shared_ptr<const plan::OrderByNode> order_node;
    if (auto ord = std::dynamic_pointer_cast<const plan::OrderByNode>(cur)) {
        if (ord->sources().size() != 1) {
            return std::nullopt;
        }
        order_node = std::move(ord);
        cur = order_node->sources()[0];
    }

    std::shared_ptr<const plan::AggregationNode> agg_node;
    if (auto agg =
            std::dynamic_pointer_cast<const plan::AggregationNode>(cur)) {
        if (agg->sources().size() != 1) {
            return std::nullopt;
        }
        agg_node = std::move(agg);
        cur = agg_node->sources()[0];
    }

    auto proj_node = std::dynamic_pointer_cast<const plan::ProjectNode>(cur);
    if (!proj_node || proj_node->sources().size() != 1) {
        return std::nullopt;
    }
    cur = proj_node->sources()[0];

    auto mvcc_node = std::dynamic_pointer_cast<const plan::MvccNode>(cur);
    if (!mvcc_node) {
        return std::nullopt;
    }

    std::shared_ptr<const plan::FilterBitsNode> filter_node;
    if (!mvcc_node->sources().empty()) {
        if (mvcc_node->sources().size() != 1) {
            return std::nullopt;
        }
        filter_node = std::dynamic_pointer_cast<const plan::FilterBitsNode>(
            mvcc_node->sources()[0]);
        if (!filter_node || !filter_node->sources().empty()) {
            return std::nullopt;
        }
    }

    // Step 1: Flatten top-level AND conjuncts and classify Bucket A / Bucket C
    // (pure plan-time classification, ZERO index evaluation).
    std::vector<expr::TypedExprPtr> conjuncts;
    if (filter_node) {
        FlattenTopLevelAnd(filter_node->filter(), conjuncts);
    }

    auto split = ClassifyBucketA(conjuncts, *execution, options);
    auto& bucket_a_exprs = split.bucket_a_exprs;
    auto& bucket_c_exprs = split.bucket_c_exprs;

    // Step 2: Translate residual Bucket-C filter expressions.
    ExprTranslator expr_translator(execution->schema);
    v::core::TypedExprPtr filter_expr;
    if (!bucket_c_exprs.empty()) {
        std::vector<v::core::TypedExprPtr> velox_conjuncts;
        velox_conjuncts.reserve(bucket_c_exprs.size());
        for (const auto& c : bucket_c_exprs) {
            auto translated = expr_translator.Translate(c);
            if (!translated) {
                return std::nullopt;
            }
            velox_conjuncts.push_back(std::move(translated));
        }
        filter_expr = (velox_conjuncts.size() == 1)
                          ? velox_conjuncts[0]
                          : std::make_shared<v::core::CallTypedExpr>(
                                v::BOOLEAN(), "and", std::move(velox_conjuncts));
    }

    // Step 3: Collect projected columns from ProjectNode.
    struct ProjectedField {
        FieldId field_id;
        std::string name;
        DataType milvus_type;
        TargetType target_type;
        v::TypePtr velox_type;
    };
    const auto& proj_ids = proj_node->FieldsToProject();
    const auto proj_out_type = proj_node->output_type();
    if (!proj_out_type || proj_ids.size() != proj_out_type->column_count()) {
        return std::nullopt;
    }
    std::vector<ProjectedField> proj_fields;
    proj_fields.reserve(proj_ids.size());
    std::vector<segcore::ReaderProjection> all_read_checks;
    std::unordered_set<int64_t> checked_fids;
    for (size_t i = 0; i < proj_ids.size(); ++i) {
        const FieldId fid = proj_ids[i];
        const DataType dt = proj_out_type->column_type(i);
        auto mapped = MapMilvusDataType(dt);
        if (!mapped) {
            return std::nullopt;
        }
        proj_fields.push_back({fid,
                               proj_out_type->name_of(i),
                               dt,
                               mapped->first,
                               mapped->second});
        if (checked_fids.insert(fid.get()).second) {
            all_read_checks.push_back({fid, mapped->first});
        }
    }
    for (const auto& f : expr_translator.requiredFields()) {
        if (checked_fids.insert(f.field_id.get()).second) {
            all_read_checks.push_back({f.field_id, f.target_type});
        }
    }
    if (!all_read_checks.empty()) {
        auto bound = segcore::TryBindSegmentReader(
            &execution->op_context, *execution->snapshot, all_read_checks);
        if (!bound.has_value()) {
            return std::nullopt;
        }
    }

    TranslatedRetrievePlan out;
    out.pushed_index_predicates = bucket_a_exprs.size();
    out.residual_predicates = bucket_c_exprs.size();
    out.planned_splits = ComputePlannedSplits(
        execution->active_count,
        /*force_single_split=*/false,
        options.split_plan);
    out.is_single_split =
        (out.planned_splits.size() == 1 &&
         out.planned_splits[0].first == 0 &&
         out.planned_splits[0].second == execution->active_count);

    int next_node_idx = 0;
    auto next_id = [&](const std::string& prefix) {
        return prefix + "_" + std::to_string(next_node_idx++);
    };

    const v::core::PlanNodeId scan_id = next_id("milvus_table_scan");
    out.table_scan_node_id = scan_id;
    v::core::PlanNodePtr vnode;

    if (options.use_route_a) {
        // Route A (W4): push Bucket-A index + residual filter + in-place
        // 64-bit MVCC + batched late-mat Take directly into MilvusDataSource.
        // Zero plan-time MVCC or index evaluation; eliminates FilterNode,
        // MilvusMvccNode, MilvusLookupNode, and __segment_offset!
        out.used_mvcc_operator = false;

        PushedScanSpec spec;
        spec.mode = ScanOutputMode::kPushedDownRows;
        spec.bucket_a_exprs = std::move(bucket_a_exprs);
        spec.index_evaluator = options.index_evaluator;
        spec.pushed_filter = filter_expr;
        spec.apply_mvcc_in_scan = true;
        spec.single_full_split = out.is_single_split;

        std::vector<std::string> fnames;
        std::vector<v::TypePtr> ftypes;
        std::unordered_map<int64_t, int32_t> fid_to_filter_idx;
        for (const auto& f : expr_translator.requiredFields()) {
            const auto fidx = static_cast<int32_t>(spec.filter_columns.size());
            fnames.push_back(f.col_name);
            ftypes.push_back(f.velox_type);
            spec.filter_columns.push_back(std::make_shared<MilvusColumnHandle>(
                f.col_name, f.field_id, f.target_type, f.velox_type));
            fid_to_filter_idx[f.field_id.get()] = fidx;
            out.scanned_physical_fields.push_back(f.field_id);
        }
        spec.filter_input_type = v::ROW(std::move(fnames), std::move(ftypes));

        // Optional Granularity-B SIMD fast path for single-column numeric range.
        if (options.enable_simd_fast_path && bucket_c_exprs.size() == 1 &&
            spec.filter_columns.size() == 1) {
            auto* unary = dynamic_cast<const expr::UnaryRangeFilterExpr*>(
                bucket_c_exprs[0].get());
            if (unary && unary->column_.nested_path_.empty() &&
                !unary->column_.element_level_ &&
                unary->column_.field_id_ == spec.filter_columns[0]->fieldId() &&
                MapCompareOp(unary->op_type_).has_value()) {
                SimpleRangePredicate p;
                p.filter_col_idx = 0;
                p.target_type = spec.filter_columns[0]->targetType();
                p.op = unary->op_type_;
                bool ok = false;
                if (p.target_type == TargetType::Int8 ||
                    p.target_type == TargetType::Int16 ||
                    p.target_type == TargetType::Int32 ||
                    p.target_type == TargetType::Int64) {
                    if (unary->val_.has_int64_val()) {
                        p.int_val = unary->val_.int64_val();
                        ok = true;
                    }
                } else if (p.target_type == TargetType::Float ||
                           p.target_type == TargetType::Double) {
                    if (unary->val_.has_float_val()) {
                        p.float_val = unary->val_.float_val();
                        ok = true;
                    } else if (unary->val_.has_int64_val()) {
                        p.float_val =
                            static_cast<double>(unary->val_.int64_val());
                        ok = true;
                    }
                }
                if (ok) {
                    spec.simple_range_pred = p;
                }
            }
        }

        auto is_reusable_numeric = [&](const ProjectedField& pf) {
            if (execution->schema &&
                execution->schema->get_fields().count(pf.field_id) &&
                (*execution->schema)[pf.field_id].is_nullable()) {
                return false;
            }
            switch (pf.target_type) {
                case TargetType::Int8:
                case TargetType::Int16:
                case TargetType::Int32:
                case TargetType::Int64:
                case TargetType::Float:
                case TargetType::Double:
                    return true;
                default:
                    return false;
            }
        };

        std::vector<std::string> out_names;
        std::vector<v::TypePtr> out_types;
        std::unordered_map<int64_t, int32_t> fid_to_late_idx;
        for (const auto& pf : proj_fields) {
            out_names.push_back(pf.name);
            out_types.push_back(pf.velox_type);
            auto fit = fid_to_filter_idx.find(pf.field_id.get());
            if (fit != fid_to_filter_idx.end() && is_reusable_numeric(pf)) {
                spec.output_sources.push_back({fit->second, -1});
            } else {
                auto lit = fid_to_late_idx.find(pf.field_id.get());
                int32_t lidx = 0;
                if (lit == fid_to_late_idx.end()) {
                    lidx = static_cast<int32_t>(spec.late_columns.size());
                    spec.late_columns.push_back(
                        std::make_shared<MilvusColumnHandle>(
                            pf.name, pf.field_id, pf.target_type, pf.velox_type));
                    fid_to_late_idx[pf.field_id.get()] = lidx;
                    if (filter_expr != nullptr ||
                        !spec.bucket_a_exprs.empty()) {
                        out.lookup_physical_fields.push_back(pf.field_id);
                    } else {
                        out.scanned_physical_fields.push_back(pf.field_id);
                    }
                } else {
                    lidx = lit->second;
                }
                spec.output_sources.push_back({-1, lidx});
            }
        }
        if (out_names.empty()) {
            out_names.push_back(kSegmentOffsetColumnName);
            out_types.push_back(v::BIGINT());
            spec.output_sources.push_back({-1, -1});
        }
        out.used_late_materialization =
            (filter_expr != nullptr || !spec.bucket_a_exprs.empty()) &&
            !spec.late_columns.empty();

        auto route_a_row_type =
            v::ROW(std::move(out_names), std::move(out_types));
        v::connector::ColumnHandleMap empty_assignments;
        auto route_a_handle = std::make_shared<MilvusTableHandle>(
            "milvus_segment_" +
                std::to_string(execution->segment->get_segment_id()),
            execution,
            std::move(spec));
        vnode = std::make_shared<v::core::TableScanNode>(
            scan_id,
            std::move(route_a_row_type),
            std::move(route_a_handle),
            empty_assignments);
    } else {
        // Legacy Option B: Check visibility upfront so all_rows_visible omits
        // MilvusMvccNode completely.
        std::vector<ProjectedField> late_lookup_fields;
        if (filter_expr != nullptr && options.enable_late_materialization) {
            std::unordered_set<int64_t> filter_fids;
            for (const auto& f : expr_translator.requiredFields()) {
                filter_fids.insert(f.field_id.get());
            }
            for (const auto& pf : proj_fields) {
                if (!filter_fids.count(pf.field_id.get())) {
                    late_lookup_fields.push_back(pf);
                }
            }
        }
        const bool use_late_mat =
            (filter_expr != nullptr) && !late_lookup_fields.empty();

        execution->EnsureVisibilityComputed();
        const bool needs_mvcc = !execution->all_rows_visible &&
                                execution->visibility_excluded != nullptr;

        out.used_late_materialization = use_late_mat;
        out.used_mvcc_operator = needs_mvcc;

        std::vector<std::string> scan_names;
        std::vector<v::TypePtr> scan_types;
        v::connector::ColumnHandleMap assignments;
        std::unordered_map<int64_t, uint32_t> scanned_fid_to_channel;

        auto add_scan_col = [&](const std::string& name,
                                FieldId fid,
                                TargetType target_type,
                                const v::TypePtr& vtype) -> uint32_t {
            auto it = scanned_fid_to_channel.find(fid.get());
            if (it != scanned_fid_to_channel.end()) {
                return it->second;
            }
            const auto ch = static_cast<uint32_t>(scan_names.size());
            scan_names.push_back(name);
            scan_types.push_back(vtype);
            assignments[name] = std::make_shared<MilvusColumnHandle>(
                name, fid, target_type, vtype);
            scanned_fid_to_channel[fid.get()] = ch;
            out.scanned_physical_fields.push_back(fid);
            return ch;
        };

        if (use_late_mat || needs_mvcc) {
            scan_names.push_back(kSegmentOffsetColumnName);
            scan_types.push_back(v::BIGINT());
            assignments[kSegmentOffsetColumnName] =
                MilvusColumnHandle::SegmentOffset();
        }

        if (use_late_mat) {
            for (const auto& f : expr_translator.requiredFields()) {
                add_scan_col(
                    f.col_name, f.field_id, f.target_type, f.velox_type);
            }
        } else {
            for (const auto& f : expr_translator.requiredFields()) {
                add_scan_col(
                    f.col_name, f.field_id, f.target_type, f.velox_type);
            }
            for (const auto& pf : proj_fields) {
                add_scan_col(
                    pf.name, pf.field_id, pf.target_type, pf.velox_type);
            }
            if (scan_names.empty()) {
                scan_names.push_back(kSegmentOffsetColumnName);
                scan_types.push_back(v::BIGINT());
                assignments[kSegmentOffsetColumnName] =
                    MilvusColumnHandle::SegmentOffset();
            }
        }

        auto scan_row_type =
            v::ROW(std::move(scan_names), std::move(scan_types));
        PushedScanSpec legacy_spec;
        legacy_spec.mode = ScanOutputMode::kLegacyRows;
        legacy_spec.bucket_a_exprs = std::move(bucket_a_exprs);
        legacy_spec.index_evaluator = options.index_evaluator;
        auto table_handle = std::make_shared<MilvusTableHandle>(
            "milvus_segment_" +
                std::to_string(execution->segment->get_segment_id()),
            execution,
            std::move(legacy_spec));

        vnode = std::make_shared<v::core::TableScanNode>(
            scan_id,
            std::move(scan_row_type),
            std::move(table_handle),
            assignments);

        if (filter_expr != nullptr) {
            vnode = std::make_shared<v::core::FilterNode>(
                next_id("velox_filter"),
                std::move(filter_expr),
                std::move(vnode));
        }

        if (needs_mvcc) {
            vnode = std::make_shared<MilvusMvccNode>(
                next_id("milvus_mvcc"),
                std::move(vnode),
                /*offset_channel=*/0,
                execution);
        }

        // Step 5: Materialize exact ProjectNode output columns.
        if (use_late_mat) {
            std::vector<LookupColumnSpec> lookup_specs;
            std::vector<LookupOutputBinding> bindings;
            std::unordered_map<int64_t, uint32_t> lookup_fid_to_idx;
            bindings.reserve(proj_fields.size());

            for (const auto& pf : proj_fields) {
                auto scan_it = scanned_fid_to_channel.find(pf.field_id.get());
                if (scan_it != scanned_fid_to_channel.end()) {
                    bindings.push_back(LookupOutputBinding::PassThrough(
                        scan_it->second, pf.name));
                } else {
                    auto lit = lookup_fid_to_idx.find(pf.field_id.get());
                    uint32_t lidx = 0;
                    if (lit == lookup_fid_to_idx.end()) {
                        lidx = static_cast<uint32_t>(lookup_specs.size());
                        lookup_specs.push_back(
                            {pf.name, pf.field_id, pf.target_type, pf.velox_type});
                        lookup_fid_to_idx[pf.field_id.get()] = lidx;
                        out.lookup_physical_fields.push_back(pf.field_id);
                    } else {
                        lidx = lit->second;
                    }
                    bindings.push_back(
                        LookupOutputBinding::Lookup(lidx, pf.name));
                }
            }
            vnode = std::make_shared<MilvusLookupNode>(
                next_id("milvus_lookup"),
                std::move(vnode),
                /*offset_channel=*/0,
                execution,
                std::move(lookup_specs),
                std::move(bindings));
        } else if (!proj_fields.empty()) {
            const auto& cur_type = vnode->outputType();
            bool matches_exact = (cur_type->size() == proj_fields.size());
            if (matches_exact) {
                for (size_t i = 0; i < proj_fields.size(); ++i) {
                    if (cur_type->nameOf(i) != proj_fields[i].name) {
                        matches_exact = false;
                        break;
                    }
                }
            }
            if (!matches_exact) {
                std::vector<std::string> out_names;
                std::vector<v::core::TypedExprPtr> out_exprs;
                out_names.reserve(proj_fields.size());
                out_exprs.reserve(proj_fields.size());
                for (const auto& pf : proj_fields) {
                    const uint32_t ch =
                        scanned_fid_to_channel.at(pf.field_id.get());
                    out_names.push_back(pf.name);
                    out_exprs.push_back(
                        std::make_shared<v::core::FieldAccessTypedExpr>(
                            cur_type->childAt(ch), cur_type->nameOf(ch)));
                }
                vnode = std::make_shared<v::core::ProjectNode>(
                    next_id("velox_project"),
                    std::move(out_names),
                    std::move(out_exprs),
                    std::move(vnode));
            }
        }
    }

    // Step 6: Optional AggregationNode translation.
    if (agg_node != nullptr) {
        const auto& cur_type = vnode->outputType();
        const auto& milvus_keys = agg_node->GroupingKeys();
        const auto& milvus_aggs = agg_node->aggregates();
        const auto agg_out_type = agg_node->output_type();
        if (!agg_out_type ||
            agg_out_type->column_count() !=
                milvus_keys.size() + milvus_aggs.size()) {
            return std::nullopt;
        }

        // Check if any SUM(FLOAT) needs widening cast to DOUBLE to match Milvus
        // SumAggregate<float, double, double> semantics.
        std::unordered_map<std::string, std::string> widened_float_cols;
        for (const auto& agg : milvus_aggs) {
            if (agg.call_ && agg.call_->fun_name() == "sum" &&
                agg.call_->inputs().size() == 1) {
                auto* fa = dynamic_cast<const expr::FieldAccessTypeExpr*>(
                    agg.call_->inputs()[0].get());
                if (!fa || !cur_type->containsChild(fa->name())) {
                    return std::nullopt;
                }
                if (cur_type->findChild(fa->name())->isReal()) {
                    widened_float_cols[fa->name()] =
                        "__widen_dbl_" + fa->name();
                }
            }
        }
        if (!widened_float_cols.empty()) {
            std::vector<std::string> pnames;
            std::vector<v::core::TypedExprPtr> pexprs;
            for (uint32_t i = 0; i < cur_type->size(); ++i) {
                pnames.push_back(cur_type->nameOf(i));
                pexprs.push_back(
                    std::make_shared<v::core::FieldAccessTypedExpr>(
                        cur_type->childAt(i), cur_type->nameOf(i)));
            }
            for (const auto& [src_col, dst_col] : widened_float_cols) {
                auto src_fa = std::make_shared<v::core::FieldAccessTypedExpr>(
                    cur_type->findChild(src_col), src_col);
                pnames.push_back(dst_col);
                pexprs.push_back(std::make_shared<v::core::CastTypedExpr>(
                    v::DOUBLE(),
                    std::vector<v::core::TypedExprPtr>{src_fa},
                    /*isTryCast=*/false));
            }
            vnode = std::make_shared<v::core::ProjectNode>(
                next_id("velox_agg_widen"),
                std::move(pnames),
                std::move(pexprs),
                std::move(vnode));
        }

        const auto& agg_in_type = vnode->outputType();
        std::vector<v::core::FieldAccessTypedExprPtr> vkeys;
        vkeys.reserve(milvus_keys.size());
        for (const auto& k : milvus_keys) {
            if (!k || !agg_in_type->containsChild(k->name())) {
                return std::nullopt;
            }
            vkeys.push_back(std::make_shared<v::core::FieldAccessTypedExpr>(
                agg_in_type->findChild(k->name()), k->name()));
        }

        std::vector<std::string> agg_names;
        std::vector<v::core::AggregationNode::Aggregate> vaggs;
        agg_names.reserve(milvus_aggs.size());
        vaggs.reserve(milvus_aggs.size());

        for (size_t i = 0; i < milvus_aggs.size(); ++i) {
            const auto& ma = milvus_aggs[i];
            if (!ma.call_ || ma.percentile_ != nullptr) {
                return std::nullopt;
            }
            const std::string& fn = ma.call_->fun_name();
            if (fn != "count" && fn != "sum" && fn != "min" && fn != "max") {
                return std::nullopt;
            }
            std::vector<v::core::TypedExprPtr> args;
            std::vector<v::TypePtr> raw_input_types;
            for (const auto& inp : ma.call_->inputs()) {
                auto* fa =
                    dynamic_cast<const expr::FieldAccessTypeExpr*>(inp.get());
                if (!fa) {
                    return std::nullopt;
                }
                std::string col_name = fa->name();
                if (fn == "sum") {
                    auto wit = widened_float_cols.find(col_name);
                    if (wit != widened_float_cols.end()) {
                        col_name = wit->second;
                    }
                }
                if (!agg_in_type->containsChild(col_name)) {
                    return std::nullopt;
                }
                auto vtype = agg_in_type->findChild(col_name);
                args.push_back(std::make_shared<v::core::FieldAccessTypedExpr>(
                    vtype, col_name));
                raw_input_types.push_back(vtype);
            }

            v::TypePtr ret_type;
            if (fn == "count") {
                if (args.size() > 1) {
                    return std::nullopt;
                }
                ret_type = v::BIGINT();
            } else if (fn == "sum") {
                if (args.size() != 1) {
                    return std::nullopt;
                }
                const auto kind = raw_input_types[0]->kind();
                if (kind == v::TypeKind::TINYINT ||
                    kind == v::TypeKind::SMALLINT ||
                    kind == v::TypeKind::INTEGER ||
                    kind == v::TypeKind::BIGINT) {
                    ret_type = v::BIGINT();
                } else if (kind == v::TypeKind::DOUBLE) {
                    ret_type = v::DOUBLE();
                } else {
                    return std::nullopt;
                }
            } else {
                // min / max
                if (args.size() != 1) {
                    return std::nullopt;
                }
                ret_type = raw_input_types[0];
            }

            v::core::AggregationNode::Aggregate va;
            va.call = std::make_shared<v::core::CallTypedExpr>(
                ret_type, fn, std::move(args));
            va.rawInputTypes = std::move(raw_input_types);
            vaggs.push_back(std::move(va));
            agg_names.push_back(
                agg_out_type->name_of(milvus_keys.size() + i));
        }

        vnode = std::make_shared<v::core::AggregationNode>(
            next_id("velox_agg"),
            v::core::AggregationNode::Step::kSingle,
            std::move(vkeys),
            /*preGroupedKeys=*/std::vector<v::core::FieldAccessTypedExprPtr>{},
            std::move(agg_names),
            std::move(vaggs),
            /*ignoreNullKeys=*/false,
            /*noGroupsSpanBatches=*/false,
            std::move(vnode));
        out.has_aggregation = true;
    }

    // Step 7: Optional OrderByNode / TopNNode translation.
    if (order_node != nullptr) {
        const auto& cur_type = vnode->outputType();
        const auto& mkeys = order_node->SortingKeys();
        const auto& morders = order_node->SortingOrders();
        if (mkeys.empty() || mkeys.size() != morders.size()) {
            return std::nullopt;
        }
        std::vector<v::core::FieldAccessTypedExprPtr> vkeys;
        std::vector<v::core::SortOrder> vorders;
        vkeys.reserve(mkeys.size());
        vorders.reserve(morders.size());
        for (size_t i = 0; i < mkeys.size(); ++i) {
            const auto& k = mkeys[i];
            if (!k || !cur_type->containsChild(k->name())) {
                return std::nullopt;
            }
            vkeys.push_back(std::make_shared<v::core::FieldAccessTypedExpr>(
                cur_type->findChild(k->name()), k->name()));
            vorders.emplace_back(morders[i].ascending, morders[i].nulls_first);
        }

        const int64_t limit = order_node->Limit();
        if (limit > 0) {
            vnode = std::make_shared<v::core::TopNNode>(
                next_id("velox_topn"),
                std::move(vkeys),
                std::move(vorders),
                limit,
                /*isPartial=*/false,
                std::move(vnode));
            out.used_top_n = true;
        } else {
            vnode = std::make_shared<v::core::OrderByNode>(
                next_id("velox_order_by"),
                std::move(vkeys),
                std::move(vorders),
                /*isPartial=*/false,
                std::move(vnode));
        }
        out.has_order_by = true;
    }

    out.root = std::move(vnode);
    return out;
}

v::core::PlanNodePtr
AttachLookupFields(const v::core::PlanNodeId& id,
                   v::core::PlanNodePtr source,
                   const std::shared_ptr<SegmentExecution>& execution,
                   const std::vector<FieldId>& lookup_fields) {
    VELOX_CHECK_NOT_NULL(source);
    VELOX_CHECK_NOT_NULL(execution);
    VELOX_CHECK_NOT_NULL(execution->schema);

    const auto& src_type = source->outputType();
    const auto offset_ch = src_type->getChildIdx(kSegmentOffsetColumnName);

    std::vector<LookupColumnSpec> specs;
    std::vector<LookupOutputBinding> bindings;
    bindings.reserve(src_type->size() + lookup_fields.size());

    for (uint32_t i = 0; i < src_type->size(); ++i) {
        bindings.push_back(
            LookupOutputBinding::PassThrough(i, src_type->nameOf(i)));
    }
    for (FieldId fid : lookup_fields) {
        const auto& fmeta = (*execution->schema)[fid];
        auto mapped = MapMilvusDataType(fmeta.get_data_type());
        VELOX_CHECK(mapped.has_value(),
                    "Unsupported lookup field type for field {}",
                    fid.get());
        const auto lidx = static_cast<uint32_t>(specs.size());
        const std::string col_name = fmeta.get_name().get();
        specs.push_back({col_name, fid, mapped->first, mapped->second});
        bindings.push_back(LookupOutputBinding::Lookup(lidx, col_name));
    }

    return std::make_shared<MilvusLookupNode>(id,
                                              std::move(source),
                                              offset_ch,
                                              execution,
                                              std::move(specs),
                                              std::move(bindings));
}

}  // namespace milvus::velox_backend
