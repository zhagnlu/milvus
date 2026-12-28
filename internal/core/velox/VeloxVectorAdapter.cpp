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
#include <arrow/array/concatenate.h>
#include <arrow/c/bridge.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>

#include "common/Json.h"
#include "mmap/MilvusSegmentReader.h"
#include "velox/buffer/Buffer.h"
#include "velox/common/base/BitUtil.h"
#include "velox/vector/FlatVector.h"
#include "velox/vector/arrow/Bridge.h"

namespace milvus::velox_backend {
namespace {
namespace v = facebook::velox;
using Column = MilvusRecordBatch::Column;

// Releaser that pins a Milvus PinWrapper/OwnedTakeData/StringOwner inside a
// Velox BufferView until the last Velox vector referencing it is destroyed.
struct SharedPtrReleaser {
    mutable std::shared_ptr<void> owner;

    void
    addRef() const {
    }

    void
    release() const {
        owner.reset();
    }
};

// Build a Velox nulls buffer (LSB-first, 1 = non-null, 0 = null).
// Returns nullptr when all rows are valid. Uses zero-copy BufferView when the
// packed validity bitmap is owned, byte-aligned, 8-byte aligned, and covers a
// multiple of 64 bits (so Velox 64-bit word reads never over-read the tail).
v::BufferPtr
BuildNullsBuffer(const Column& col,
                 int32_t size,
                 v::memory::MemoryPool& pool) {
    if (!col.validity || size <= 0) {
        return nullptr;
    }

    if (col.validity.is_packed()) {
        const int64_t bit_off = col.validity.bit_offset();
        if ((bit_off & 7) == 0) {
            const uint8_t* packed = col.validity.packed_data() + (bit_off >> 3);
            const size_t nbytes = v::bits::nbytes(size);
            if (col.owner != nullptr &&
                (reinterpret_cast<uintptr_t>(packed) % sizeof(uint64_t)) == 0 &&
                (size % 64) == 0) {
                return v::BufferView<SharedPtrReleaser>::create(
                    packed, nbytes, SharedPtrReleaser{col.owner});
            }
            auto nulls =
                v::AlignedBuffer::allocate<bool>(size, &pool, v::bits::kNotNull);
            std::memcpy(nulls->asMutable<uint8_t>(), packed, nbytes);
            return nulls;
        }
    }

    bool has_null = false;
    for (int32_t i = 0; i < size; ++i) {
        if (!col.validity[i]) {
            has_null = true;
            break;
        }
    }
    if (!has_null) {
        return nullptr;
    }

    auto nulls =
        v::AlignedBuffer::allocate<bool>(size, &pool, v::bits::kNotNull);
    auto* raw_nulls = nulls->asMutable<uint64_t>();
    for (int32_t i = 0; i < size; ++i) {
        if (!col.validity[i]) {
            v::bits::setNull(raw_nulls, i, true);
        }
    }
    return nulls;
}

template <typename T>
v::VectorPtr
ConvertNumeric(const Column& col, int32_t size, v::memory::MemoryPool& pool) {
    auto type = v::CppToType<T>::create();
    if (!size) {
        return v::BaseVector::create<v::FlatVector<T>>(type, 0, &pool);
    }
    VELOX_CHECK_GE(col.values.offset, 0);
    const auto* raw_bytes =
        reinterpret_cast<const uint8_t*>(col.values.data_as<T>());
    const size_t byte_len = static_cast<size_t>(size) * sizeof(T);

    // L4 zero-copy fast path: wrap the pinned chunk/take buffer directly in a
    // Velox BufferView when ownership is retained and pointer alignment meets
    // FlatVector's VELOX_DCHECK_BUFFER_ALIGNED(values_, T) requirement.
    if (col.owner != nullptr &&
        (reinterpret_cast<uintptr_t>(raw_bytes) % sizeof(T)) == 0) {
        auto values = v::BufferView<SharedPtrReleaser>::create(
            raw_bytes, byte_len, SharedPtrReleaser{col.owner});
        auto nulls = BuildNullsBuffer(col, size, pool);
        return std::make_shared<v::FlatVector<T>>(
            &pool,
            std::move(type),
            std::move(nulls),
            size,
            std::move(values),
            std::vector<v::BufferPtr>{});
    }

    // Fallback copy path: borrowed view without owner or unaligned nullable
    // chunk payload (where packed validity bitmap precedes raw values).
    auto values = v::AlignedBuffer::allocate<T>(size, &pool);
    std::memcpy(values->template asMutable<uint8_t>(), raw_bytes, byte_len);
    auto nulls = BuildNullsBuffer(col, size, pool);
    return std::make_shared<v::FlatVector<T>>(
        &pool,
        std::move(type),
        std::move(nulls),
        size,
        std::move(values),
        std::vector<v::BufferPtr>{});
}

v::VectorPtr
ConvertBool(const Column& col, int32_t size, v::memory::MemoryPool& pool) {
    // Milvus stores bool as 1 byte/row whereas Velox FlatVector<bool> stores
    // 1 bit/row (LSB-first), so bit-packing into AlignedBuffer<bool> is needed.
    auto out = v::BaseVector::create<v::FlatVector<bool>>(
        v::BOOLEAN(), size, &pool);
    if (!size) {
        return out;
    }
    VELOX_CHECK_GE(col.values.offset, 0);
    const auto* data =
        reinterpret_cast<const uint8_t*>(col.values.data_as<bool>());
    for (int32_t i = 0; i < size; ++i) {
        if (col.validity && !col.validity[i]) {
            out->setNull(i, true);
            continue;
        }
        bool value = false;
        std::memcpy(&value, data + i * sizeof(bool), sizeof(bool));
        out->set(i, value);
    }
    return out;
}

template <typename T>
v::VectorPtr
ConvertStringLike(const Column& col,
                  int32_t size,
                  v::memory::MemoryPool& pool) {
    auto out = v::BaseVector::create<v::FlatVector<v::StringView>>(
        v::VARCHAR(), size, &pool);
    if (!size) {
        return out;
    }
    VELOX_CHECK_GE(col.values.offset, 0);
    const auto* data = col.values.data_as<T>();

    // Zero-copy string/JSON payload path: retain col.owner (e.g. StringOwner /
    // JsonOwner holding PinWrapper<Chunk*> or OwnedTakeData) as a shared string
    // buffer on the FlatVector covering the real [min_ptr, max_end) payload
    // span so FlatVector<StringView>::validate() succeeds and out-of-line bytes
    // are never copied into Velox's StringBuffer pool.
    if (col.owner != nullptr) {
        const uint8_t* min_ptr = nullptr;
        const uint8_t* max_end = nullptr;
        size_t total_non_inline_bytes = 0;
        for (int32_t i = 0; i < size; ++i) {
            if (col.validity && !col.validity[i]) {
                continue;
            }
            std::string_view sv = data[i];
            VELOX_CHECK_LE(sv.size(), INT32_MAX);
            if (!v::StringView::isInline(static_cast<uint32_t>(sv.size()))) {
                const auto* p = reinterpret_cast<const uint8_t*>(sv.data());
                const auto* end = p + sv.size();
                if (min_ptr == nullptr || p < min_ptr) {
                    min_ptr = p;
                }
                if (max_end == nullptr || end > max_end) {
                    max_end = end;
                }
                total_non_inline_bytes += sv.size();
            }
        }

        // Only attach a single covering BufferView when all non-inline strings
        // live inside a bounded contiguous region (e.g. one StringChunk or a
        // contiguous OwnedTakeData buffer). Scattered heap allocations (e.g.
        // std::string vectors in tests or disjoint take buffers) fall back to
        // copying so no unrelated address range is ever claimed.
        const bool can_zero_copy =
            (min_ptr == nullptr) ||
            (max_end >= min_ptr &&
             static_cast<size_t>(max_end - min_ptr) <=
                 total_non_inline_bytes * 4 + 64 * 1024);

        if (can_zero_copy) {
            if (min_ptr != nullptr) {
                auto pin_buf = v::BufferView<SharedPtrReleaser>::create(
                    min_ptr,
                    static_cast<size_t>(max_end - min_ptr),
                    SharedPtrReleaser{col.owner});
                out->addStringBuffer(pin_buf);
            }
            for (int32_t i = 0; i < size; ++i) {
                if (col.validity && !col.validity[i]) {
                    out->setNull(i, true);
                    continue;
                }
                std::string_view sv = data[i];
                out->setNoCopy(
                    i,
                    sv.empty() ? v::StringView()
                               : v::StringView(sv.data(),
                                               static_cast<int32_t>(sv.size())));
            }
            return out;
        }
    }

    // Fallback copy path when the caller holds only a transient borrowed view.
    for (int32_t i = 0; i < size; ++i) {
        if (col.validity && !col.validity[i]) {
            out->setNull(i, true);
            continue;
        }
        std::string_view sv = data[i];
        VELOX_CHECK_LE(sv.size(), INT32_MAX);
        out->set(i,
                 sv.empty()
                     ? v::StringView()
                     : v::StringView(sv.data(),
                                     static_cast<int32_t>(sv.size())));
    }
    return out;
}

v::VectorPtr
ConvertColumnImpl(const Column& col, int32_t size, v::memory::MemoryPool& pool) {
    switch (col.values.target_type) {
        case TargetType::Bool:
            return ConvertBool(col, size, pool);
        case TargetType::Int8:
            return ConvertNumeric<int8_t>(col, size, pool);
        case TargetType::Int16:
            return ConvertNumeric<int16_t>(col, size, pool);
        case TargetType::Int32:
            return ConvertNumeric<int32_t>(col, size, pool);
        case TargetType::Int64:
            return ConvertNumeric<int64_t>(col, size, pool);
        case TargetType::Float:
            return ConvertNumeric<float>(col, size, pool);
        case TargetType::Double:
            return ConvertNumeric<double>(col, size, pool);
        case TargetType::StringView:
            return ConvertStringLike<std::string_view>(col, size, pool);
        case TargetType::Json:
            return ConvertStringLike<milvus::Json>(col, size, pool);
        default:
            VELOX_UNSUPPORTED("Unsupported native column type");
    }
}

v::RowVectorPtr
Import(const arrow::RecordBatch& batch, v::memory::MemoryPool& pool) {
    auto validation = batch.Validate();
    VELOX_CHECK(validation.ok(), "{}", validation.ToString());
    arrow::ArrayVector arrays;
    arrays.reserve(static_cast<size_t>(batch.num_columns()));
    bool needs_normalize = false;
    for (const auto& col : batch.columns()) {
        switch (col->type_id()) {
            case arrow::Type::BOOL:
            case arrow::Type::INT8:
            case arrow::Type::INT16:
            case arrow::Type::INT32:
            case arrow::Type::INT64:
            case arrow::Type::FLOAT:
            case arrow::Type::DOUBLE:
            case arrow::Type::STRING:
                break;
            default:
                VELOX_UNSUPPORTED("Unsupported Arrow column type");
        }
        // Zero-copy fast path for zero-offset Arrow columns: Velox Bridge
        // imports offset==0 arrays directly as owner without copying buffers.
        // Only slice-shifted columns (offset != 0) require Concatenate.
        if (col->offset() == 0) {
            arrays.push_back(col);
        } else {
            needs_normalize = true;
            auto result = arrow::Concatenate({col});
            VELOX_CHECK(result.ok(), "{}", result.status().ToString());
            arrays.push_back(std::move(result).ValueOrDie());
        }
    }
    const arrow::RecordBatch* to_export = &batch;
    std::shared_ptr<arrow::RecordBatch> normalized;
    if (needs_normalize) {
        normalized = arrow::RecordBatch::Make(
            batch.schema(), batch.num_rows(), std::move(arrays));
        to_export = normalized.get();
    }
    ArrowSchema schema{};
    ArrowArray array{};
    auto status = arrow::ExportRecordBatch(*to_export, &array, &schema);
    VELOX_CHECK(status.ok(), "{}", status.ToString());
    return std::static_pointer_cast<v::RowVector>(
        v::importFromArrowAsOwner(schema, array, &pool));
}
}  // namespace

v::VectorPtr
VeloxVectorAdapter::ConvertColumn(const MilvusRecordBatch::Column& col,
                                  int32_t size,
                                  v::memory::MemoryPool& pool) {
    return ConvertColumnImpl(col, size, pool);
}

v::RowVectorPtr
VeloxVectorAdapter::Convert(const MilvusRecordBatch& batch,
                            v::memory::MemoryPool& pool) {
    VELOX_CHECK_GE(batch.num_rows, 0);
    VELOX_CHECK_LE(batch.num_rows, INT32_MAX);
    if (auto source =
            std::get_if<std::shared_ptr<arrow::RecordBatch>>(&batch.data)) {
        VELOX_CHECK(*source && (*source)->num_rows() == batch.num_rows);
        return Import(**source, pool);
    }
    std::vector<v::VectorPtr> children;
    std::vector<std::string> names;
    std::vector<v::TypePtr> types;
    for (const auto& col : std::get<MilvusRecordBatch::Columns>(batch.data)) {
        children.push_back(ConvertColumnImpl(col, batch.num_rows, pool));
        names.push_back("c" + std::to_string(names.size()));
        types.push_back(children.back()->type());
    }
    return std::make_shared<v::RowVector>(
        &pool,
        v::ROW(std::move(names), std::move(types)),
        nullptr,
        batch.num_rows,
        std::move(children));
}
}  // namespace milvus::velox_backend
