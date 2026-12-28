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

// Compilation isolation boundary: this header intentionally does NOT include
// any Velox headers so src/query/ExecPlanNodeVisitor.cpp never sees Velox
// types, macros, or SIMD compiler flags.

#include <folly/CancellationToken.h>

#include <optional>

#include "common/QueryResult.h"
#include "common/Schema.h"
#include "common/Tracer.h"
#include "common/Types.h"
#include "query/PlanImpl.h"
#include "query/PlanNode.h"
#include "segcore/SegmentInterface.h"

namespace milvus::velox_backend {

// Runtime switch controlling whether ExecPlanNodeVisitor::visit(VectorPlanNode&)
// attempts execution through Velox MilvusTaskRunner before falling back to
// native ExecuteTask. Can also be toggled via env MILVUS_ENABLE_VELOX_SEARCH=1.
bool
IsVeloxVectorSearchEnabled();

void
SetVeloxVectorSearchEnabled(bool enabled);

struct ScopedVeloxVectorSearchToggle {
    explicit ScopedVeloxVectorSearchToggle(bool enabled)
        : prev_(IsVeloxVectorSearchEnabled()) {
        SetVeloxVectorSearchEnabled(enabled);
    }
    ~ScopedVeloxVectorSearchToggle() {
        SetVeloxVectorSearchEnabled(prev_);
    }

 private:
    bool prev_;
};

// Telemetry counters for verifying Velox dispatch vs fallback in integration
// tests without leaking Velox internals across the query boundary.
struct VeloxBridgeStats {
    int64_t velox_executed{0};
    int64_t velox_fast_path{0};
    int64_t velox_index_only_scan{0};
    int64_t velox_pushed_index_predicates{0};
    int64_t velox_residual_predicates{0};
    int64_t velox_fallback_to_native{0};
};

VeloxBridgeStats
GetVeloxBridgeStats();

void
ResetVeloxBridgeStats();

// Attempts to execute a Milvus VectorPlanNode via MilvusTaskRunner (with real
// IScalarPredicateReader Bucket-A pushdown). Returns std::nullopt when the
// Capability Gate rejects the plan (caller falls back to native ExecuteTask).
std::optional<SearchResult>
TryExecuteVectorPlanWithVelox(const query::VectorPlanNode& node,
                              const segcore::SegmentInternalInterface* segment,
                              const SchemaPtr& read_schema,
                              const query::PlaceholderGroup* placeholder_group,
                              Timestamp query_timestamp,
                              Timestamp collection_ttl_timestamp,
                              const folly::CancellationToken& cancel_token,
                              const milvus::tracer::SpanPtr& trace_span,
                              const tracer::TraceContext* trace_ctx = nullptr);

}  // namespace milvus::velox_backend
