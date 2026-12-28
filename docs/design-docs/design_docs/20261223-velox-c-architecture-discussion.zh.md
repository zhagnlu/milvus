# Velox 接入 Milvus 方案 C：架构与关键机制讨论纪要（阶段性存档）

> **状态**：架构路线已拍板（Checkpoint: 2026-12-25）  
> **定位**：汇总方案 C 的整体架构定案（单引擎路线 A + 方式 1 统一 `TableScan` 索引下推）、全执行模式覆盖评估、爆搜与索引查询形态、标量侧 `MilvusConnector` 设计、向量侧“Blocking Operator + Source 快路径”统一模型、`-O3` 实测验证数据，以及 P0/P1 风险清单。  
> **相关参考**：
> - `~/milvus-velox-c/docs/design-docs/design_docs/20261217-velox-c.zh.md`
> - `~/milvus-velox-a/docs/design-docs/design_docs/20261217-velox-coverage.zh.md`
> - `~/milvus-velox/docs/benchmark-results/20261216-velox-p1/report.md`
> - `~/milvus-velox/docs/benchmark-results/20261214-velox-o3/report.md`
> - `docs/benchmark-results/20261213-velox-p0/report.md`

---

## 0. 当前进展与本次存档范围

- **战略定案（2026-12-25 拍板，唯一开发模式）**：
  - **放弃永久双轨，锁定单引擎路线 A**：最终清零老 `exec/`（过渡期老引擎仅冻结兜底，不再加新功能）；`MilvusTableScan`（`MilvusDataSource`）作为全段唯一标量读列、索引、MVCC 与过滤入口，向量检索算子绝不碰标量过滤逻辑。
  - **标量索引采用“方式 1”（统一 `TableScan` + 计划期/执行期严格分离）**：借鉴 Velox 官方（Hive/Iceberg）及 ClickHouse/Doris 列存主流模式，不另造独立 `IndexScan` `SourceOperator`，也不在计划翻译期提前执行标量索引；`TranslatePlan` 仅做纯元数据分类并将谓词登记在 `MilvusTableHandle`，执行期由 `TableScan → MilvusDataSource::next()` 统一查标量索引 / `ExprCache`（W2 纯索引按 Split 仅吐 1 批整段位图给 `MilvusVectorSearchNode`），完整纳入 Velox `OperatorStats`、取消与错误码治理。
  - **过滤执行采用“Scan 内联快路径 + Velox `ExprSet` 通用兜底”单一统一模式**（`~/milvus-velox-c/internal/core/velox/VeloxExecutionBridge.cpp:97-99` 默认 `use_route_a = true, enable_simd_fast_path = true`）：对高频简单单列数值谓词在 `MilvusDataSource` 内部直接扫原始列内存出位图（跳过 `ExprCompiler` 与 `RowVector` 打包，后续接入 Milvus AVX2/AVX-512 bitset kernel）；对复杂/多列/字符串/JSON/UDF 表达式在同一个 `MilvusDataSource` 内自动回退 Velox `ExprSet` 求值。基准表中的“纯 `ExprSet`”仅为消融开关（`enable_simd_fast_path = false`），非独立产品路线。
- **代码侧已有基础（`~/milvus-velox-c/internal/core/`）**：
  - L4：`src/mmap/MilvusSegmentReader.{h,cpp}`、`src/segcore/SnapshotReader.h`（目前仅支持 Sealed）、`velox/VeloxVectorAdapter.{h,cpp}`；
  - L3（已落地方式 1 + 路线 A 核心雏形）：`velox/MilvusConnector.{h,cpp}`（`kIndexOnlyBitmap` / `kBitmapSlices` / `kPushedDownRows` 三模式 + 执行期 Bucket-A `ScalarIndexPushdown.cpp` + SIMD 简单范围快路径 + 攒批 `Take`）、`velox/MilvusVectorSearchNode.{h,cpp}`（`bitmap_mode` 字块拷贝 + 纯 W1 `MilvusSearchSourceNode`）、`velox/MilvusVeloxPlanTranslator.{h,cpp}`（纯计划期分类）、`velox/MilvusTaskRunner.{h,cpp}`、`velox/VeloxExecutionBridge.{h,cpp}`；
  - **尚未完成**：Growing 段 `SegmentReadSnapshot`、`ExprResCacheManager` Domain 3 接线、L4 零拷贝 `BufferView` / `Utf8View` 完整去税、以及 master 单进程全量干净构建。
- **设计侧已完成对齐**：
  1. 整体 L1–L4 分层架构、四个关键设计边界与单引擎路线 A + 方式 1 定案；
  2. Milvus 现有 5 大执行模式的覆盖评估；
  3. 向量侧 & 标量侧的“爆搜 vs 索引查询”执行形态；
  4. 标量侧 `MilvusConnector` 与标量索引 / `ExprCache` / MVCC / Delete / TTL / JSON Shredding 的配合细节；
  5. 向量侧 W1–W4 统一计划树（`TableScan` 位图模式 + Blocking `VectorSearch` + W1 `SearchSource`）与 1–5 ms 短查询底噪防线。
- **已完成首轮 10 万行 `-O3` 同台实测与真 AVX SIMD 落地（见第 5.3 节）**：已完成 `VeloxFilterVectorSearchTest` 8/8 通过、`VeloxRealSegmentIntegrationTest` `-O3` 编译通过，并在 `MilvusDataSource` 中落地 Milvus 原生 AVX-512/AVX2 `TargetBitmapView::inplace_compare_val` + `CursorOwned` + 大块位图直出 + 线程级 `QueryCtx` 复用。最新实测：**W3a/b/c 简单过滤+HNSW 相对旧 Option B 提速 3.07x–6.92x，相对非 Velox 原生老模式差距从 `+558–580 µs` 骤降至 `+68–83 µs`（纯过滤 100K 行降至 `145 µs`，已快于裸 C++ 标量扫描）**；**W4c 高命中聚合已反超非 Velox 老模式 1.33x（`3035.2 µs` vs `4037.5 µs`）**。
- **后续聚焦（见第 7 节）**：继续消减剩余两块差距（扩展 Scan 内联 AVX SIMD 快路径至 `AND`/算术范围组合谓词 + 兜底 `ExprSet` 路径去 `ResultOwned`/4K 往返税，以及 `W4b` 字符串晚物化优化），同时推进三大 P0 底座（`SegmentExecution` 异步/资源/错误治理 → L4 完整去税 → master 单进程全量干净构建）。

---

## 1. 方案 C 整体架构

**核心定位**：Milvus 保留分布式控制面、元数据、快照、存储、索引、Knowhere 与跨节点归并；Velox Task/Driver 接管单 Segment（以及后续单 Worker 跨 Segment）的数据面执行流水线，做到数据 **“入口转一次，段内全程按 RowVector 流转”**。

### 1.1 分层架构图

```text
┌───────────────────────────────────────────────────────────────────────────┐
│  L1 · Milvus 分布式控制面（保持不变）                                        │
│  Proxy（SQL/DQL 绑定、全局归并、DISTINCT 折叠、最终排序分页、REST 格式化）      │
│    ↕ 现有 gRPC / 状态页（保留路由与完整性校验，不引入跨节点 Hash Shuffle）       │
│  Delegator / QueryNode（Shard/Segment 调度、读租约、Snapshot、取消、预算）     │
└────────────────────────────────────┬──────────────────────────────────────┘
                                     │ ExecPlanNodeVisitor::visit(...)
                                     ▼
┌───────────────────────────────────────────────────────────────────────────┐
│  L2 · 段内分流与编译隔离边界（Capability Gate）                               │
│  执行前一次性校验整棵 Plan、表达式、选项、快照覆盖与预算：                       │
│   ├─ 不满足能力 / 未知节点或选项 / Growing（首期） ──▶ 原 Milvus ExecuteTask   │
│   └─ 整片段支持 ──▶ MilvusTaskRunner（独立目标 internal/core/velox/）         │
└────────────────────────────────────┬──────────────────────────────────────┘
                                     ▼
┌───────────────────────────────────────────────────────────────────────────┐
│  L3 · Velox 段内执行平面（单引擎路线 A + 方式 1，段内唯一 Driver 调度）       │
│                                                                           │
│  [W4：纯 SQL / Query / 聚合（标准 Velox 算子为主）]                         │
│    MilvusTableScan [mode=PushedDownRows]                                  │
│      (执行期 Bucket-A 索引 + ExprSet/SIMD + 原地 64-bit MVCC + 攒批 Take)  │
│      → HashAggregation / OrderBy / TopN（复用 Velox 内存仲裁 & Spill）     │
│                                                                           │
│  [W2/W3：带标量过滤的向量检索（方式 1 + 路线 A，0 行号构造）]               │
│    • W2（纯标量索引 / ExprCache，无残余表达式）：                          │
│        MilvusTableScan [access_path=IndexOnly, mode=IndexOnlyBitmap]      │
│          (执行期查索引，按 Split 仅吐 1 批整段/分片位图，0 数据列扫)        │
│        → MilvusVectorSearchNode (Blocking: 字块 memcpy 进 bitset 调 Knowhere)│
│    • W3（残余标量过滤 / 混合索引 + 残余过滤）：                            │
│        MilvusTableScan [mode=BitmapSlices]                                │
│          (执行期索引剪枝 + 4096 批 ExprSet/SIMD + 原地 MVCC，吐 512B 位图) │
│        → MilvusVectorSearchNode (Blocking: 字块 memcpy 进 bitset 调 Knowhere)│
│                                                                           │
│  [W1 & 迭代/分组检索快路径：MilvusSearchSourceNode]                        │
│    • W1（无任何标量过滤，仅 MVCC/空位图）或 Iterative / SearchGroupBy：     │
│        MilvusSearchSourceNode（零 Pre-Filter 扫描代码，直接调 Knowhere）   │
│      → 统一产出标准 RowVector(__query_id, __segment_offset, __distance, …) │
│      → 下游直接接标准 Velox：Lookup / FilterProject / Agg / TopN / Join    │
│                                                                           │
│  [出口] MilvusResultSink → RetrieveResult / 规范化状态列 / SearchResult      │
└────────────────────────────────────┬──────────────────────────────────────┘
                                     │ Pull: NextBatch / Take
                                     ▼
┌───────────────────────────────────────────────────────────────────────────┐
│  L4 · 共用存储读取与向量适配层（不侵入底层格式）                                │
│    VeloxVectorAdapter（RowVector 构造：零拷贝借用 / ArrowBridge / 字典）       │
│      ↑                                                                    │
│    MilvusSegmentReader（SegmentBatchCursor::NextBatch + 保序 Take）         │
│      ↑                                                                    │
│    SnapshotReader（绑定固定 SegmentReadSnapshot + ColumnInterface）          │
│      ↑                                                                    │
│    RawColumn / VortexColumn / JSON Shredding / 标量索引                     │
└───────────────────────────────────────────────────────────────────────────┘
```

### 1.2 四个关键设计边界

1. **编译与符号隔离**：Velox 源码、头文件、SIMD 参数收敛在 `internal/core/velox/` 可选编译目标中，`segcore/query` 只接触不透明句柄和后端无关的计划/结果结构。
2. **Connector 对象归属**：
   - `MilvusConnector`：进程级只读注册，不持请求状态；
   - `MilvusTableHandle` / `MilvusColumnHandle`：计划期只读共享，不存裸指针；
   - `SegmentExecution`：单请求创建，托管读租约、快照、`OpContext`、取消和预算，寿命严格覆盖整个 Task；
   - `MilvusSplit` / `MilvusDataSource`：驱动 `SegmentBatchCursor::NextBatch` 或保序 `Take`，输出带隐藏 `__segment_offset` 的 `RowVector`。
3. **跨层状态解耦**：段内聚合输出规范化状态列（或同 Worker 内传 C++ 批次句柄做跨段归并），不把 Velox accumulator 内存布局当成跨节点线协议。
4. **混合型定位**：架构上不是“纯标准 Velox 关系算子硬套全场景”，而是 **“标准 Velox 算子 + 索引下推的 `MilvusConnector` + 收口向量检索的 `MilvusSearchSource` + 专有函数插件”**。

---

## 2. 功能覆盖全景：能否覆盖 Milvus 现有所有执行模式？

对照 master 计划生成（`internal/core/src/query/PlanProto.cpp:723-1060`）与覆盖清单（`20261217-velox-coverage.zh.md`），Milvus 段内执行共有 5 大类模式：

| 执行模式 | Milvus 现有计划形态 | 在方案 C 中的落点 | 覆盖评估与核心前提 |
|---|---|---|---|
| **1. 普通 Query / SQL 检索与聚合**（Filter、COUNT、Project、ORDER BY、GROUP BY/Agg、SQL 聚合） | `FilterBits → Mvcc → [Project] → [Agg] → [OrderBy]` | 标准路径：`MilvusTableScan → FilterProject →（低选择率 MilvusLookup）→ HashAgg / OrderBy / TopN` | **最贴合，可全覆盖**。前提：补齐标量索引下推、JSON Shredding 缺值回读、MVCC/Delete/TTL/Namespace 语义；Variance(`m2`)/Percentile 等多阶段聚合需对齐 reducer 状态协议。 |
| **2. Vector Search（Pre-Filter 前置过滤）** | `FilterBits → Mvcc → [ElementFilterBits] → VectorSearch → [SearchGroupBy] → [Rescores]` | 混合路径：标量索引 / Velox 过滤产出段级排除 Bitset → `MilvusSearchSource` 调 Knowhere → 下游接 Velox 补列/后处理 | **可覆盖，但不能拆成纯关系算子**。需要段级 Barrier（全过滤完才调一次 Knowhere），并保留 MaterializedView、`SearchGroupBy`（含 `StrictGroupSearch` 二次重搜回调）和 SearchIterator V2。 |
| **3. Vector Search（Iterative Filter 迭代过滤）** | `Mvcc → VectorSearch(iterator) → [IterativeElementFilter] → IterativeFilter` | 单 Source 收口：`MilvusSearchSource` 内部持有每个 `nq` 的 Knowhere iterator，循环拉候选 → `Take` 标量列 → 调 Velox `ExprSet` 过滤 → 够 K 后吐出 `RowVector` | **可覆盖，Velox 做外框 + 表达式内核**。数据流方向与 DAG 相反（反向补取 + 乱序/重复偏移 + 多 `nq` 独立游标），强拆成标准 Filter 会破坏语义。 |
| **4. Element-Level**（Struct Array / 视频帧元素级） | 在 Query / Pre-Filter / Iterative 中插入 `ElementFilterBitsNode` 或 `IterativeElementFilterNode` | 在 `RowVector` / `MilvusSearchSource` 中显式携带双偏移 `(doc_offset, element_offset)`，复用 `RowBitsetToElementBitset` 与文档级 TTL | **可覆盖，但实现细节重**。需守住文档级 TTL、空元素、同文档多命中去重与 `QueryIterator` 元素游标。 |
| **5. 特殊算子、长尾表达式与 Growing 段** | `RandomSampleNode`、`RescoresNode`、`calc_distance`、Growing 段、GIS/Tantivy/FMIndex/N-gram/Bloom/Roaring/JsonContains、`ExprCache` | 拆分处理：Growing 补齐 `MilvusSegmentReader`；索引类下推到 Connector/Source；无索引专有函数注册为 Velox Custom Function；Rescores/RandomSample 可用 Velox 表达式/Filter 实现 | **决定能否“100% 替代老引擎”的真正门槛**。不是架构做不到，而是迁移工作量与验证矩阵长（`check_velox_coverage.py` 列出 70+ 项）。 |

> **控制面能力天然保留**：Hybrid 多路融合、跨 Shard Reduce、QueryIterator/SearchIterator 跨段分页、FunctionChain 本来就在 QueryNode Delegator / Proxy 层，方案 C 不动它们。

---

## 3. 爆搜 vs 索引查询在方案 C 中的执行形态

### 3.1 向量检索层：向量索引查询 vs 向量爆搜（Brute-Force）

参考现状分流位置：`ChunkedSegmentSealedImpl.cpp:4379-4505`、`SearchOnSealed.cpp:48-410`、`SearchOnGrowing.cpp:190-275`。两者在方案 C 中**统一收口于 `MilvusSearchSource`**：

```text
                       ┌── 有标量过滤（Pre-Filter）：
                       │     标量索引 / Velox FilterProject ──▶ 段级 Barrier 合成排除 Bitset
                       │
                       ├── 无标量过滤（全可见）：
                       │     空 Bitset（快路径，直接跳过标量扫描）
                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  MilvusSearchSource（对外统一产出标准 RowVector: query_id, __seg_offset, dist） │
│                                                                              │
│  ┌───────────────────────────────┐    ┌────────────────────────────────────┐ │
│  │ 路径 1：向量索引查询            │    │ 路径 2：向量爆搜（Brute-Force）      │ │
│  │ • 调 IVectorReader / Knowhere │    │ • 复用 Knowhere BruteForceSearch   │ │
│  │ • 吃 Bitset 直接图/倒排剪枝    │    │ • 按 chunk 扫 raw vector + p2l     │ │
│  │ • Iterative 时持有 index iter │    │ • Iterative 时持有 chunk heap iter │ │
│  │ • Iterator V2 走 CachedIter   │    │ • 支持 10+ 向量类型 / GEMM / BM25   │ │
│  └──────────────┬────────────────┘    └─────────────────┬──────────────────┘ │
│                 └───────────────────┬───────────────────┘                    │
│                                     ▼                                        │
│         [若是 Iterative 模式：拉候选偏移 → Take 标量列 → Velox ExprSet 过滤]    │
└─────────────────────────────────────┬────────────────────────────────────────┘
                                      ▼ 标准 RowVector
              下游全标准 Velox：Lookup(补输出列) → Rescores → Agg / OrderBy / TopN
```

**为什么向量爆搜也收口在 `MilvusSearchSource` 调 Knowhere，而不是做成纯 Velox `TableScan(vector) → DistanceExpr → TopN`？**

1. **读放大致命**：向量列极宽（如 768 维 float32 每行 3 KB）。若标量过滤只剩 1% 行，必须先靠 bitset 剪枝只对 1% 算距离；如果用 TableScan 把全列向量转成 Velox `ArrayVector`/`FixedSizeList` 再过滤，内存与带宽直接爆炸。
2. **`nq > 1` 批量 GEMM 差距巨大**：Knowhere 爆搜对多查询向量走 BLAS / AVX-512 / AMX 矩阵乘 + bitset 跳过；Velox 表达式按行求值无法天然做 `nq × nb` 批量矩阵乘。
3. **类型与度量生态全在 Knowhere**：10+ 种向量类型（Float/FP16/BF16/INT8/Binary/Sparse/EmbList）、L2/IP/Cosine/Hamming/Jaccard/BM25/MinHash、nullable `p2l` / `element_p2l`、chunk 迭代器和 `StrictGroupSearch` 二次重搜回调，全部复用 Knowhere 是唯一合理选择。
4. **唯一例外**：Query 里的 `calc_distance`（对极少已过滤行补算距离列）适合注册为 Velox 标量函数在下游投影阶段执行。

### 3.2 标量查询 / 过滤层：标量爆搜 vs 标量索引查询

两者统一收敛在 `MilvusConnector` / `MilvusDataSource` 内部，对上层 Velox 统一输出带 `__segment_offset` 的 `RowVector`：

| 模式 | 数据通路（方案 C 内） | 关键机制 |
|---|---|---|
| **标量爆搜（无可用索引）** | `MilvusTableScan`（Raw/Vortex 连续 Scan）→ Velox `FilterProject` →（低选择率时 `MilvusLookup(Take)` 补大列/JSON）→ `Agg / OrderBy / TopN` | 优化重点：零拷贝 `BufferView` / `Utf8View` / 低基数稳态字典复用 / 两阶段延迟物化。 |
| **标量索引查询**（倒排 / Bitmap / STL_SORT / Marisa / Tantivy / N-gram / FMIndex / GIS R-Tree / JSON Stats / ExprCache） | 计划期三桶谓词拆分 → `MilvusConnector` 先调 Milvus 索引/缓存算出候选 Bitset 或稀疏 offsets → `MilvusDataSource` 按选择率走稀疏 `Take` 或跳块 Scan → 仅候选行进 Velox `FilterProject` 复核粗筛与残余谓词 → `Agg / OrderBy / TopN` | 绝不绕过标量索引全表扫列；高选择率连续扫 + mask，低选择率直接按索引偏移稀疏 `Take`。 |

---

## 4. 标量侧深拆：`MilvusConnector` 与索引、ExprCache、MVCC、JSON Shredding 配合

### 4.1 计划期三桶谓词分类

构造 `MilvusTableHandle` 时，将过滤条件拆成三类：

| 桶分类 | 包含谓词 | 执行归属 | 产物 |
|---|---|---|---|
| **Bucket A：索引精确命中** | 倒排 / Bitmap / STL_SORT / Marisa / Tantivy 全文 / 完整覆盖的 JSON Shredding / **命中的 ExprCache** | `MilvusDataSource` 前置调用 Milvus 索引与缓存层 | 精确候选 `TargetBitmap` 或稀疏 `row_offsets`（不进 Velox 复核） |
| **Bucket B：索引粗筛（需复核）** | N-gram `LIKE`（含多个 `LIKE` 合批，见 `internal/core/src/exec/expression/ConjunctExpr.cpp:107-157`）、Bloom / Roaring、GIS MBR、未全覆盖的 JSON Shredding | 先调索引拿**超集**候选；原谓词保留在 Velox | 超集用于跳行；Velox `FilterProject` 仅对候选行精确复核 |
| **Bucket C：残余谓词** | 无索引列、跨列比较、算术/函数表达式、非顶层 `OR` 混合子树 | Velox `FilterProject` | Velox SIMD 向量化求值 + CSE |

**3VL（三值逻辑）与 `null_rejecting` 边界**：
- 顶层 `WHERE` 属于 null-rejecting 消费端（参考 `FilterBitsNode.cpp:56-71` 的 `ConvertPredicateToFilteredBitset` 与 `ConjunctExpr.cpp:47-76` 的 `null_rejecting_` 剪枝），`UNKNOWN` 等价于排除，因此顶层 `AND` 下的 Bucket A 仅需单 bitset（`passed = data & valid`）。
- 若索引谓词位于 `OR` / `NOT` 之下，索引层必须保留 `(data, valid)` 双 bitmap，或将该 `OR`/`NOT` 子树整体降级回 Bucket C，避免 `NOT(UNKNOWN)`、`UNKNOWN OR TRUE` 语义错误。

### 4.2 MVCC / Delete / TTL 与 `ExprResCacheManager` 的精确落位

对照 `internal/core/src/exec/operator/MvccNode.cpp:75-112`、`FilterBitsNode.cpp:40-53,165-215`、`ExecPlanNodeVisitor.cpp:431-506`：

1. **Sealed 全可见快路径（零开销）**：
   - 当 `segment->type() == Sealed && collection_ttl == 0 && query_ts >= segment->get_max_timestamp()` 时，跳过 `mask_with_timestamps`，仅执行 `mask_with_delete`。
   - 若 `delete_bitmap.none()`，标记 `all_rows_visible = true`：`MilvusDataSource` 不生成也不应用 MVCC mask，直接满速扫列；向量检索侧传空 `BitsetView` 走 Knowhere `IDSelectorAll`。
2. **两阶段查询（Stage 1 `filter_only_` → Stage 2 Search）的 `ExprResCacheManager` 复用**：
   - 沿用进程级 `ExprResCacheManager`（Domain 3，key 绑定 `segment_id`、snapshot generation、predicate signature 与 `entity_ttl_physical_time_us`）及 `IsCacheable()` 传播规则（如含 `bloom_match` 时整树禁缓存）。
   - Domain 3 命中 → `MilvusDataSource` 直接消费缓存 bitset，跳过标量索引与 Velox `FilterProject`；
   - `filter_only_` 阶段未命中 → 执行 Bucket A + Velox `FilterProject` 后写回 Domain 3，保障 Stage 2 零重复计算。
3. **可见性收敛在数据源出口前**：
   - `MilvusDataSource` 吐 batch 前完成 MVCC / Delete / Collection-TTL 合并（Entity-TTL 作为时间比较谓词已注入 Filter 树）；Velox 下游算子只见已可见行，不暴露 `_ts` 系统列进 Velox 二次过滤。

### 4.3 JSON Shredding（`JsonKeyStats`）的正确对接

对照 `internal/core/src/exec/expression/BinaryRangeExpr.cpp:799-962`，JSON Shredding 有两个必须守住的语义：
- **同路径多类型分裂**：同一 JSON 路径的数值可能分布在 `INT64` shredding 列、`DOUBLE` shredding 列及 `shared_data`（BSON）三处。
- **Shredding 列的 `valid[i] == false` ≠ SQL `NULL`**：只表示第 `i` 行未落入该 typed shredding 列，可能落在其他类型 shredding 列或 `shared_data` 中；仅当 `index->HasAllShreddingFields(pointer, ...)` 为 true 时才可跳过 `ExecuteForSharedData`。

因此 `MilvusConnector` 区分两种用法：
- **过滤（Filter Pushdown）**：归入 **Bucket A**，复用 `JsonKeyStats` 的 shredding + `shared_data` 双阶段扫描产出精确 `(data, valid)` bitmap；禁止把单张 shredding 列直接当普通列塞给 Velox 做比较。
- **投影 / `GROUP BY` / 聚合读列**：
  - 满足 `HasAllShreddingFields` 且单一静态类型（如高规整 JSONBench）：`MilvusSegmentReader` 直接把 typed shredding 列零拷贝映射到 Velox `FlatVector<T>`；
  - 存在多类型分裂或未全覆盖 `shared_data`：`MilvusSegmentReader` 按 **batch 级**先读 shredding 列，仅对 `valid == false` 的行**批量回读** `shared_data` / raw JSON 并按目标类型填充 Velox Vector，向上暴露严格 SQL `NULL` 语义。

### 4.4 `MilvusDataSource` 自适应扫描与两阶段延迟物化

```text
                     ┌── 无前置过滤且 all_rows_visible（或有效选择率 s > ~15%~20%）
                     │     ▶ 连续 Chunk Scan（跳过全 0 的 chunk/page）
                     │       定宽列零拷贝 BufferView / 字符串 Utf8View / 低基数稳态字典
                     │       若携带 bitset，转 Velox SelectivityVector 或压缩出匹配行
                     │
  candidate_bitset ──┼── 低选择率（0 < s <= ~15%，索引/MVCC 剪掉大部分行）
                     │     ▶ 稀疏保序 Take(batch_offsets)
                     │       MilvusSegmentReader 按候选偏移随机取（只读命中页）
                     │       只解码命中行，避免全列转换税
                     │
                     └── 残余过滤后还有大列/JSON 输出（两阶段延迟物化）
                           ▶ TableScan 仅扫“残余谓词列 + 隐藏 __segment_offset”
                             → Velox FilterProject（进一步高比例裁剪）
                             → MilvusLookup(Take(__segment_offset)) 补取大列 / JSON / 输出列
                             → HashAgg / OrderBy / TopN
```

---

## 5. 向量侧深拆：路线 A + 方式 1（W1–W4 统一模型）与实测基准

### 5.1 Pre-Filter 的 Velox 原生模型：方式 1 统一 `TableScan` + 位图流 Blocking `VectorSearch`

**一条铁律：`MilvusTableScan`（`MilvusDataSource`）是全段唯一的标量扫描、索引下推与过滤入口；计划翻译期（`TranslatePlan`）绝不执行任何标量索引查询、MVCC 位图计算或存储 IO；`MilvusVectorSearchNode` 绝不碰标量过滤逻辑。**

所有向量检索前置路径收敛为 3 种干净形态（W1 / W2 / W3），彻底抛弃旧 Option B 的“跨算子传 `int64` 行号再逐行 reset 位图”和“翻译期提前算索引塞进 `SearchSource`”：

#### 形态 W3：Pre-Filter（存在残余 Velox 谓词，含混合 Bucket-A 索引 + Bucket-C 残余）—— 路线 A 位图切片模式

```text
MilvusTableScanNode [access_path=Index+Residual|ResidualScan, mode=BitmapSlices]
  │  • 执行期首次 next() 懒计算 Bucket-A 标量索引（受 OperatorStats、取消与错误码保护）
  │  • 按 4096 行（64 行对齐）扫残余过滤列，跑 Velox ExprSet（或简单单列数值 SIMD 快路径）
  │  • 原地 64-bit 位运算合并 MVCC/Delete（若需缓存 pre-MVCC 过滤位图，可延迟至下游 Barrier 合并）
  │  • 0 行号构造！每批仅吐 RowVector<ConstantVector<int32>(row_start), FlatVector<bool>(512B)>
  │  • 全排除批次直接跳过；天然支持多 Split / 多 Driver 并行与非 64 对齐边界
  ▼
MilvusVectorSearchNode (Blocking Operator, bitmap_mode=true)
  ◀── 侧路输入 (经 SegmentExecution): PlaceholderGroup(nq 条查询向量) + SearchInfo + Snapshot + OpContext
  • addInput():    64 行对齐直接 memcpy 512B 字块写进 exclude_bitset_（非对齐走 bits::copyBits）
  • noMoreInput(): 形成段级 Barrier；按需合并 MVCC / 写回 ExprResCacheManager (Domain 3) 与元素位图转换
  • getOutput():   全排除则短路返回空；否则调用一次 segment_->vector_search(..., BitsetView(exclude_bitset), ...)
  │  小 Batch (nq * topk 行): RowVector<__query_id, __segment_offset, [__element_offset], __distance>
  ▼
[可选] MilvusLookupNode (Take 补输出列) → Rescores / Project / HashAgg / TopN → MilvusResultSink
```

#### 形态 W2：纯标量索引 / `ExprCache` 命中（Bucket-A 非空且 Bucket-C 为空）—— 方式 1 统一 `TableScan[IndexOnlyBitmap]`

遵循 Velox 官方（Hive/Iceberg Connector）及 ClickHouse/Doris 列存主流模式，**不另造独立 `IndexScan` `SourceOperator`，也不在计划期提前求值索引**，而是作为标准 `TableScan` 的 `IndexOnly` 访问路径：

```text
[计划期] TranslateVectorPlan（纯规划：仅调 CanPushDownScalarIndexPredicate 检查元数据能力，0 IO、0 索引执行）
  └─ 生成：TableScanNode(MilvusTableHandle{access_path=IndexOnly, mode=IndexOnlyBitmap, bucket_a_exprs})
             ──▶ MilvusVectorSearchNode (bitmap_mode=true)

[执行期]
  1. MilvusDataSource::next()（计入 TableScan OperatorStats 与 milvusIndexEvalWallNanos，受取消令牌保护）：
       • 查标量索引 (IScalarPredicateReader::Range/In) / ExprCache，按需原地 OR 合并 MVCC/Delete
       • 0 物理数据列扫描 (scanned_rows == 0)，0 行号构造
       • 每个 Split 仅吐 1 批整段/分片位图：RowVector<ConstantVector<int32>(row_start), FlatVector<bool>(n)>
  2. MilvusVectorSearchOperator::addInput()：
       • 1 次 64-bit 字块 memcpy 写入 exclude_bitset_（100K 行 = 12.5 KB，< 1 µs），noMoreInput() 调 1 次 Knowhere
```

#### 形态 W1：真·无标量过滤（Bucket-A 与 Bucket-C 均为空）—— 纯 `MilvusSearchSourceNode` 快路径
- 无任何标量条件时直接生成单个 `MilvusSearchSourceNode`（零 `TableScan`、零过滤代码）：
  - `all_rows_visible && !element_level` → 空 `BitsetView` 快路径（Knowhere `IDSelectorAll`）；
  - 有 Delete/MVCC → 直接合并可见性位图一次调 Knowhere。
- 产出与 W2/W3 完全一致的标准 `RowVector(__query_id, __segment_offset, [__element_offset], __distance)`，下游算子无感知统一复用。

#### W1–W4 统一接入方式总览（当前唯一开发模式）

| 工作负载代号 | 语义 | Velox Plan 树（默认 `use_route_a=true, enable_simd_fast_path=true`） | `MilvusTableHandle` 关键属性 | 过滤执行方式 |
|---|---|---|---|---|
| **W1** | 无标量过滤的纯向量检索 | `MilvusSearchSourceNode` → `[Lookup/PostOps]` | 无 `TableScan` | 无过滤，仅合并 MVCC 或空 `BitsetView` |
| **W2** | 纯标量索引 / `ExprCache` 命中的向量检索（无残余谓词） | `TableScan[kIndexOnlyBitmap]` → `MilvusVectorSearchNode(bitmap_mode=true)` | `access_path=IndexOnly`, `pushed_index_preds=N` | 执行期在 `MilvusDataSource::next()` 查标量索引，每 Split 仅吐 1 批位图，`scanned_rows == 0` |
| **W3** | 带残余标量过滤（或 Bucket-A 索引 + 残余过滤）的向量检索 | `TableScan[kBitmapSlices]` → `MilvusVectorSearchNode(bitmap_mode=true)` | `access_path=Index+Residual` 或 `ResidualScan` | 简单单列数值谓词走 Scan 内联快路径直出 512B 位图；复杂表达式同算子内自动走 Velox `ExprSet` |
| **W4** | 纯 SQL Query / 过滤 + 延迟物化 + `GROUP BY` 聚合 + `ORDER BY / TopN` | `TableScan[kPushedDownRows]` → `HashAggregation` → `OrderBy / TopN` | `access_path=Index+Residual / ResidualScan / FullScan` | 同上（简单谓词快路径 / 复杂谓词 `ExprSet`），加原地 64-bit MVCC + L1 过滤列复用 + 攒批一次性 `Take` |

> **说明**：设计中不再维护第二套引擎或“纯 `ExprSet`”产品路线。`TranslatorOptions::enable_simd_fast_path = false`（下表中的“纯 `ExprSet`”）仅作为消融实验开关，用来独立衡量“跳过 Velox `ExprCompiler` + `RowVector` 打包”的收益；实际生产路径始终是上述单一统一模式（与 Velox `HiveDataSource`/`SubfieldFilter` 及 DuckDB `TableFilter` 保持一致的设计哲学）。

#### 模式 B：Iterative Filter（迭代过滤：反向拉取 + Velox 表达式内核）
对照 `internal/core/src/exec/operator/IterativeFilterNode.cpp:114-295`，仍由 `MilvusSearchSourceNode`（Iterative 模式）单 Source 收口：
1. 先用 MVCC/Delete/TTL 轻量 bitset 调 `segment_->vector_search` 获取每个 `nq` 的 `VectorIterator`（索引迭代器或爆搜跨 chunk 堆迭代器）。
2. `MilvusSearchSourceNode` 内部按 `nq` 循环拉批（`batch_size = unity_topk - topk`，可设小批量下限平滑如 `max(remaining, 32)`）：
   - `element_level` 沿用 `ElementIDToRowInfo` 区间缓存 + `unique_doc_ids` 去重；
   - **相较老引擎的架构优势**：用 `MilvusSegmentReader::Take(eval_offsets)` 仅把当前批次几十/几百行的标量列组成微型 Velox `RowVector`，送入 Velox `ExprSet` 求值（3VL `UNKNOWN` 折成 `FALSE`）。**任意 Velox 复杂表达式天然支持按偏移迭代过滤**，不再受限于手写 `SupportOffsetInput()` 而退化全段扫 bitset。
3. 凑够 `unity_topk` 后输出标准 `RowVector`。

#### 模式 C：SearchGroupBy（含 `StrictGroupSearch` 二次重搜）
对照 `internal/core/src/exec/operator/SearchGroupByNode.cpp` 与 `SearchGroupByOperator.cpp:220-350`：
- `SearchGroupBy` 语义是“在距离有序迭代器上边拉边按 `CompositeGroupKey` 填桶、凑够 `topk` 组（每组 `group_size` 条）即停”，且 `TryStrictGroupFilteredSearch` 依赖 `search_result.vector_search_filter_owner_` 触发 Phase 2 二次定向向量检索，与 SQL `HashAggregation` 本质不同。
- 收口于 `MilvusSearchSourceNode`（`kGroupBy` 模式；若有残余前置过滤，则接在 Blocking Filter 产出的 bitset 之后），复用 `TryStrictGroupFilteredSearch` 与 `CompositeGroupByMap`，列读取底层复用 `MilvusSegmentReader::Take`（或兼容 JSON Stats 的 `MultiFieldDataGetter`），对外统一输出 `RowVector(__query_id, __segment_offset, [__element_offset], __distance, group_key_cols...)`。

### 5.2 1–5 ms 高 QPS 短查询底噪（Latency Floor）分析与决策闸门

| 底噪来源 | 典型量级 | 工程对策 |
|---|---|---|
| **1. 异步 Executor 线程切换**（Task 投递 `CPUThreadPoolExecutor`） | 50–300 µs | **短查询/单段强制同步直驱（Sync `Task::next()`）**：在当前 Milvus Worker 线程内同步驱动 Driver，零线程切换、零 futex 唤醒；仅对重分析型聚合/Spill 启多线程并行 Driver。 |
| **2. `QueryCtx` / `MemoryPool` 树建毁与全局锁** | 30–100 µs | **池复用 + 分片 Root Pool**：按 Worker 线程/分片维护长生命周期 `MemoryPool` 树，请求级仅轻量 `reset` 或轻量 leaf pool，避开全局 `MemoryManager` 锁竞争。 |
| **3. Plan 构造与 Velox `ExprCompiler` 编译** | 50–250 µs | **无过滤/纯索引过滤零编译 + 计划/ExprSet 缓存**：无残余谓词时不放 `FilterProject`；重复模板表达式按 `(schema_version, normalized_expr_sig)` 缓存编译元数据/常量折叠结果。 |
| **4. 出口二次拷包**（Knowhere → `RowVector` → `SearchResult`） | 10–50 µs | 小结果集用 `BufferView` 零拷贝传递，或允许 `MilvusResultSink` 直接 `std::move` 接管 `seg_offsets_`/`distances_` 缓冲区。 |

**实测决策闸门（C4 接入前必跑）**：
构造最小底噪探针 benchmark（`nq=1, topk=10`，Sealed HNSW，对比 `原生 ExecuteTask` vs `同步直驱 Velox Task(MilvusSearchSource → Sink)` 的单核/32 核 QPS、P50、P99 与 CPU instructions）：
- 若额外底噪 **< 30–50 µs（占比 < 3%）且高并发无明显锁退化**：将纯 Search 纳入方案 C，收敛为单一路径；
- 若高并发吞吐回退 **> 5%**：在 L2 Capability Gate 划死快路径——**纯 ANN 点查（无下游 SQL/Agg/OrderBy/复杂残余表达式）直通原生快路径；凡带 SQL / 聚合 / 复杂标量过滤 / 检索+SQL 融合的走 Velox**（两路共用 L4 存储读取、`ExprResCacheManager` 与 `SegmentExecution` 生命周期）。

### 5.3 2026-12-25 10 万行 Sealed Segment 同台实测结果（非 Velox 原生 vs Velox 新模式 vs 旧 Option B）

#### 测试环境与验证范围
- **数据与索引**：100,000 行 Sealed Segment，seed=42，128 维 FloatVector 真实 Knowhere HNSW（`M=16, ef=64`），1% Delete（`W4e/W4f` 为 0% Delete），`nq=1, topk=10`。
- **对照对象**：
  - **非 Velox 老模式（Native `ExecuteTask`）**：真实 `SegmentSealed` + 原生 `exec::Task`（`-O3` 链接 `libmilvus_core.so`），W2 使用真实 `STL_SORT` 标量索引；
  - **Velox 新模式（方式 1 + 路线 A + 快路径）**：`use_route_a = true, enable_simd_fast_path = true`（`-O3 -march=native`），真实 `ChunkedColumn` + Knowhere HNSW；
  - **Velox 新模式（纯 `ExprSet` 消融）**：`use_route_a = true, enable_simd_fast_path = false`；
  - **Velox 旧模式（Option B）**：`use_route_a = false`（早期跨算子传 `__segment_offset` + 独立 `FilterNode`/`MvccNode`/`LookupNode`）。
- **正确性验证**：
  - `VeloxFilterVectorSearchTest.*` **8/8 PASS**（验证计划期 0 次索引/MVCC 求值、4-Split 非对齐边界下执行期恰好 1 次索引求值、`scanned_rows == 0`、全排除短路 Knowhere）；
  - 10 万行端到端 **10/10 正确性 PASS**，Native 与 Velox 全工作负载 `top1` 命中行号及聚合分组结果逐条一致；
  - `VeloxRealSegmentIntegrationTest.cpp` 已在 `-O3` 下编译通过（运行时需完整 `MILVUS_ENABLE_VELOX=ON` 的 `milvus_core` 构建后执行）。

#### 表 1：端到端 P50 延迟对比（10 万行 Sealed Segment，1% Delete，`-O3`，含真 AVX-512/AVX2 SIMD + `CursorOwned` + TLS `QueryCtx` 优化后）

| Workload（100K 行，除标注外均含 1% del） | 非 Velox 原生 `ExecuteTask` | Velox 新模式（最新）<br>（方式 1+路线 A+真 AVX SIMD） | Velox 新模式（纯 `ExprSet` 消融） | Velox 旧模式<br>（Option B） | 新模式 vs 老模式 | 新模式 vs Option B |
|---|---:|---:|---:|---:|---:|---:|
| **W1** 无过滤 + HNSW | **189.3 µs** | 230.5 µs | 232.5 µs | 233.2 µs | +41.2 µs (1.22x 慢) | 1.01x |
| **W2** `pk < 10K` 标量索引 + HNSW | **616.1 µs** | 604.3 µs\* | 604.3 µs\* | n/a | -11.8 µs\* | IndexOnly |
| **W3a** `val > 95` (5% sel) + HNSW | **579.9 µs** | 662.8 µs | 1391.1 µs | 2036.1 µs | **+82.9 µs (1.14x)** | **3.07x 快** |
| **W3b** `val > 50` (50% sel) + HNSW | **287.6 µs** | 357.6 µs | 1630.9 µs | 2475.0 µs | **+70.0 µs (1.24x)** | **6.92x 快** |
| **W3c** `val > 10` (90% sel) + HNSW | **273.0 µs** | 340.9 µs | 1119.6 µs | 2170.5 µs | **+67.9 µs (1.25x)** | **6.37x 快** |
| **W3d** `val*2>180 && grp>20` (6.7%) + HNSW | **1002.7 µs** | 2135.3 µs | 2133.7 µs | 2825.2 µs | +1132.6 µs (2.13x 慢) | **1.32x 快** |
| **W3e** `val*2>20 && grp>5` (82%) + HNSW | **341.2 µs** | 1603.3 µs | 1602.8 µs | 2627.8 µs | +1262.1 µs (4.70x 慢) | **1.64x 快** |
| **W4a** `val>95` (5%, 1%del, +`grp`) Agg+TopN | **657.3 µs** | 820.8 µs | 1221.0 µs | 3736.0 µs | +163.5 µs (1.25x 慢) | **4.55x 快** |
| **W4b** `val>95` (5%, 1%del, +`grp,tag`) Agg+TopN | **973.1 µs** | 1462.8 µs | 1863.2 µs | 4595.2 µs | +489.7 µs (1.50x 慢) | **3.14x 快** |
| **W4c** `val>50` (50%, 1%del, +`grp`) Agg+TopN | 4037.5 µs | **3035.2 µs** | 4257.6 µs | 6867.1 µs | **-1002.3 µs (1.33x 快)** | **2.26x 快** |
| **W4d** 复杂过滤 (6.7%, 1%del) Agg+TopN | **853.9 µs** | 1380.7 µs | 1381.5 µs | 3834.2 µs | +526.8 µs (1.62x 慢) | **2.78x 快** |
| **W4e** `val>95` (5%, 0%del, +`grp`) Agg+TopN | **657.8 µs** | 817.3 µs | 1209.7 µs | 3241.8 µs | +159.5 µs (1.24x 慢) | **3.97x 快** |
| **W4f** 复杂过滤 (6.7%, 0%del) Agg+TopN | **864.0 µs** | 1375.6 µs | 1374.3 µs | 2700.0 µs | +511.6 µs (1.59x 慢) | **1.96x 快** |

> \* **W2 口径说明**：`method1_bench` 中 W2 后端返回预构位图 stub，用于测量 `TableScan[kIndexOnlyBitmap] → MilvusVectorSearchNode` 管道本身耗时（含 HNSW）；而 `native_bench` 真实执行了 `STL_SORT` 索引查询。因此真实挂载 `STL_SORT` 后，Velox W2 还会叠加实际索引查表耗时。

#### 表 2：W3 纯过滤管道 P50 拆解（不含 HNSW，100K 行，1% Delete，`-O3`）

| Workload（仅过滤产出段级排除位图） | Velox 旧 Option B | Velox 新模式（纯 `ExprSet`） | Velox 新模式（真 AVX SIMD） | 裸 C++ 标量扫描参考 | 新模式 vs Option B |
|---|---:|---:|---:|---:|---:|
| **W3a** `val > 95` (5% sel) | 1497.6 µs | 867.3 µs | **145.8 µs** | 177.8 µs | **10.27x (-90%)** |
| **W3b** `val > 50` (50% sel) | 2255.1 µs | 1415.8 µs | **144.7 µs** | 572.4 µs | **15.58x (-94%)** |
| **W3c** `val > 10` (90% sel) | 1969.6 µs | 926.9 µs | **145.4 µs** | 163.9 µs | **13.54x (-93%)** |
| **W3d** `val*2>180 && grp>20` (6.7% sel) | 1861.4 µs | 1200.8 µs | 1197.1 µs | 251.6 µs | **1.55x (-36%)** |
| **W3e** `val*2>20 && grp>5` (82% sel) | 2424.9 µs | 1406.8 µs | 1407.8 µs | 230.8 µs | **1.72x (-42%)** |

#### 结论与差距根因拆解（不夸大、实事求是）
1. **已验证的收益（真 AVX SIMD + `CursorOwned` + 大块位图直出 + TLS `QueryCtx` 落地后）**：
   - **简单过滤 + HNSW（`W3a/W3b/W3c`）**：纯过滤 100K 行从 `~620 µs` 骤降至 **`~145 µs`**（比旧 Option B 快 **10.3x–15.6x**，且已快于裸 C++ 标量扫描）；端到端含 HNSW 砍掉 **`~475–510 µs`**，与非 Velox 原生老模式差距收窄到仅 **`+68–83 µs`**（主要为 Velox `Task` 固定框架开销）。
   - **固定底噪（`W1`）**：通过线程级复用 `QueryCtx` + 去掉热路径 `plan_string` 格式化，`W1` 额外底噪从 `+68.4 µs` 压降至 **`+41.2 µs`**（`230.5 µs` vs `189.3 µs`）。
   - **SQL 聚合（`W4`）**：`W4a/W4e` 降至 `~820 µs`（相对旧 Option B 快 **4.0x–4.55x**，与老模式仅差 `+160 µs`）；**重计算聚合 `W4c`（5 万行 `GROUP BY + Agg + TopN`）领先非 Velox 老模式 `1002.3 µs`（1.33x 快，`3035.2 µs` vs `4037.5 µs`）**；1% Delete 额外税 `< 1%`（`W4a 820.8 µs` vs `W4e 817.3 µs`）。
2. **当前剩余差距的 2 个明确瓶颈（经微基准实测确认）**：
   - **瓶颈 ①（`W3d / W3e / W4d / W4f` 复杂表达式差 `+512–1262 µs`）**：微基准实测证实**瓶颈不在编译**（`ExprCompiler::compile` 仅 **`22.3 µs`**），而在执行本身：① Velox `ExprSet::eval` 无算术+比较融合（`val*2 > 180 && grp > 20` 拆成 `multiply` 中间向量 + `gt` + `and` + `gt` 多次内存读写与 `SimpleFunctionAdapter` 通用派发，纯求值耗 **`496–701 µs`**，而原生融合算子 `PhyBinaryArithOpEvalRangeExpr` + AVX-512 仅 ~150 µs）；② 复杂路径仍走 `ResultOwned` 逐批 pin（`178.6 µs` vs `CursorOwned` `59.9 µs`，多花 `119 µs`）与 25×4K `NextBitmapSlice` 往返（~485 µs 含冷 pool 分配）。
   - **瓶颈 ②（`W4b` 带字符串列晚物化差 `+490 µs`）**：加一列字符串 `tag`（命中 4866 行）相对 `W4a` 多增 `642 µs`（原生仅增 `316 µs`），来自离散 `Take` + `ConvertStringLike` 两遍扫描与 Velox 字符串列 `HashAgg`。
3. **下一步专项优化**：
   - **优化 A**：将 Scan 内联 AVX SIMD 快路径扩展到 `AND`/`OR` 组合与 `BinaryArithOpEvalRange`（原子谓词直调 Milvus AVX-512 bitset + 64-bit 位图按位合并）；同时为通用 `ExprSet` 兜底路径切 `CursorOwned` 借用与整 Split 合并输出（省去 ~400–600 µs）；
   - **优化 B**：优化字符串晚物化 `Take` 连续内存布局与 `Utf8View` 直通（压低 `W4b` 字符串列税）；
   - **优化 C**：补充 32 核高并发 QPS 压测验证第 5.2 节闸门。

---

## 6. 当前识别的问题与风险清单（按优先级）

### 【P0 · 决定方案 C 能否立住的 5 个核心问题】

1. **入口“转换税”与读放大**（待细拆方案）
   - 现状：`~/milvus-velox-c/internal/core/velox/VeloxVectorAdapter.cpp:30-115` 原生列逐行 `Copy<T>`（字符串逐条拷贝进池），Arrow/Vortex 列无条件 `arrow::Concatenate({col})` 整列拷贝。
   - 实测警示：`20261216-velox-p1` Q2 仅填 Velox 16B `StringView` 耗 ~19.2 ms 线程 CPU；`20261214-velox-o3` 证实入口不优化则纯算子提速会被转换成本反超。
   - 方向：定宽 Raw 列改 `BufferView` 零拷贝借用（析构释放 `PinWrapper`）；Arrow/Vortex 在 `offset == 0` 跳过 `Concatenate` 并推进 `Utf8View` 对齐 `StringView`；低基数字符串保留稳态字典（`dict_id → DictionaryVector`）；两阶段延迟物化（`TableScan` + `MilvusLookup(Take)`）。

2. **标量索引、ExprCache 与 JSON Shredding 语义不可绕过**（第 4 节已完成架构对齐，待落代码接口）
   - 三桶谓词拆分 + `ExprResCacheManager` Domain 3 复用 + Sealed 全可见快路径 + JSON Shredding 双阶段过滤/batch 级缺值回读。

3. **生命周期、异步逃逸与双引擎资源/错误治理**（待细拆契约）
   - **栈上 `OpContext` 逃逸**：`internal/core/src/query/ExecPlanNodeVisitor.cpp:306-310` 与 `:543-547` 中 `op_context` 为栈局部变量；开异步 Driver / 后台 IO 必悬空崩溃。必须由堆上 `SegmentExecution` 托管 `OpContext`、读租约、`SegmentReadSnapshot`，严守析构顺序：**停生产 → 等在途读取/Driver 退出 → 释放向量/游标 → 释放 Pool → 释放快照与租约**。
   - **线程池互等与双内存池失控**：Milvus 线程池（调度/预取/Storage IO）与 Velox CPU/IO Executor 禁止互相阻塞等待；Velox `MemoryPool` 管不到 Milvus 缓存 pin、Arrow buffer、Protobuf 和 Go Heap，需统一进程预算与准入。
   - **“伪有界内存”与 Spill 隔离**：上游不能一次性物化全段 offsets、下游 Worker/Delegator/Proxy 若仍整包收齐 `RetrieveResults`/Go map 仍会 OOM；Spill 临时盘必须独立于 `docs/agent_guides/storage/path_contract.md` 的 segment 目录并处理异常清理。
   - **错误分类红线（G1–G4）**：严禁将 Velox 异常 `ToString()` 吞成笼统 `UnexpectedError`，必须源头区分 `InputError` vs `SystemError` 透传至 cgo 边界。

4. **全量干净构建与 C++ 依赖 ABI/ODR 冲突**（待细拆方案）
   - 历史踩坑：`20261213-velox-p0` 出现 `folly::Timekeeper` 单例重复注册中止；后续 `poc/velox-aggregation` / `poc/velox-generic` 均为增量拼接动态库，尚未在 master 上跑通统一干净构建。
   - 要求：推 C2 前必须锁定 Velox commit 与 Conan 的 Folly / Arrow / fmt / glog 依赖图，打通 master 单进程全量干净构建与 ASan/UBSan 回归。

5. **向量检索接入边界与 1–5 ms 短查询底噪**（第 5 节已完成收口设计与探针闸门规划）
   - `MilvusSearchSource` 单 Source 收口 + 同步直驱/池复用 + 最小底噪探针用数据拍板纯 ANN 点查去留。

### 【P1 · 中长期工程风险】

6. **老代码去留与主干漂移（永久双轨陷阱）**
   - Growing 段当前无 `SegmentReadSnapshot`（`SnapshotReader.h` 仅支持 Sealed），叠加 GIS / Element / SearchGroupBy / Rescores / SearchIterator V2 等长尾特性，过渡期必留老 `ExecuteTask`。
   - 风险：主干不断加新 `PlanOption`/TTL/权限字段，若 L2 Capability Gate 漏识别会静默错算（需强制白名单校验，未知选项一律 fallback）；需尽早拍板“补齐 Growing + 冻结老 `exec/` 最终清零”还是“长期按工作负载划死边界”。

7. **SQL 语义细粒度对齐与 Velox 上游升级成本**
   - 逐项核对三值逻辑、INT64 溢出、浮点 `NaN`/`±0`、时区/微秒时间戳、空输入聚合、精确 DISTINCT 折叠；尽量少碰 Velox 内部私有 API 以控升级维护成本。

---

## 7. 下一步推进顺序（Next Actions）

1. **战略边界与开发模式已拍板**：放弃永久双轨，锁定唯一开发模式——**单引擎路线 A + 方式 1（统一 `TableScan` 执行期索引下推）+ 真 AVX SIMD Scan 快路径 + Velox `ExprSet` 通用兜底**；老 `ExecuteTask` 仅做迁移期冻结兜底，最终清零。
2. **剩余短查询优化**（第 5.3 节已验证简单过滤+HNSW 差距压至 `+68–83 µs`、W1 压至 `+41 µs`、W4c 反超 1.33x）：
   - **优化 A（打复杂表达式 `+512–1262 µs`）**：Scan 内联 AVX SIMD 扩展支持 `AND` 组合与 `BinaryArithOpEvalRange`，同时给 `ExprSet` 兜底路径去 `ResultOwned` 与 25×4K 往返税；
   - **优化 B（打字符串晚物化 `W4b`）**：优化字符串 `Take` 连续布局与 `Utf8View` 直通；
   - **并发闸门**：补充 32 核高并发 QPS 压测验证第 5.2 节闸门。
3. **三大 P0 工程底座同步推进**：
   - **议题 A：`SegmentExecution` 生命周期、异步取消与内存/错误治理契约**（补齐 `ExprResCacheManager` Domain 3 接线与 Growing 快照）；
   - **议题 B：L4 完整去税细化设计**（Arrow/Vortex 免 `Concatenate`、稳态字典直通 `DictionaryVector`、W4 高选择率 >20% 自适应顺序扫切换）；
   - **议题 C：master 单进程全量干净构建与 ABI/ODR 隔离方案**（锁定 Velox/Conan 依赖图、解 `folly::Timekeeper` 冲突、打通全量 CMake 与 ASan/UBSan 回归，并在全量构建下运行 `VeloxRealSegmentIntegrationTest`）。
