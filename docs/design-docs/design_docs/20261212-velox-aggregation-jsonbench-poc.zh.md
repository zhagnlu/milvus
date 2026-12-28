# Velox 聚合执行接入与 JSONBench PoC 设计

- 创建日期：2026-12-12。
- 更新日期：2026-12-15。已完成单机混合后端实验。下一步按第 4.2 节推进无 Shuffle 的树形归并，尚未验证跨节点实现。
- 范围：SQL Query 的聚合、分布式状态归并、物化与 spill，以及 JSONBench Q1–Q5 对照实验。
- Milvus 参考基线：`bf487276bcf4879f3f951c905221d77586e6bee4` 加当前工作区改动。仅凭 HEAD 不能还原本文所描述的 SQL 实现。
- Velox 源码核对版本：`04ea9d3f418c7736f227e3aa029ebc40f042b654`。这是能力核对的参考版本；实际构建版本须经依赖兼容实验确认并锁定。
- 关联 issue：待建立。后续功能 PR 应关联真实 issue 和本文，不填写占位 issue 编号。

## 1. 决策摘要

将 Velox 作为 Milvus 进程内的 C++ 计算后端，保留 Milvus 的 SQL 绑定、segment 选择、读快照、可见性、删除过滤、索引和 JSON shredding。Velox 接收类型化列批次，执行局部聚合、各层状态归并，以及经过语义核对的最终排序。

**决策：保留 Milvus 现有查询树，先把同一 worker 的跨 segment 归并下沉到 C++。** 后续沿原有 RPC 返回路径传输类型化状态页，再统一 Delegator 和 Proxy 的归并计算。当前范围不引入跨 worker 的按键重分区、独立聚合服务或新的分布式调度器。第 17 节仅列出将来重新评估 Shuffle 的条件。

目标数据流如下：

```text
segment：SQL Filter / Project → 局部聚合状态
worker：合并本次任务中多个 segment 的状态
Delegator：合并本 shard 内多个 worker 的状态
Proxy：跨 shard 合并 → DISTINCT 折叠 → 最终表达式 → 排序 / 分页
```

Milvus 负责输入完整性、调度、RPC、预算、取消和重试；Velox 负责执行片段内的计算与可用的内存回收。每个归并片段维护一个持续存在的执行实例，所有输入批次进入该实例，不能每收到一个 batch 就独立 finalize。

跨层传输采用 Milvus 定义的规范化状态列，PoC 先适配现有 `FieldData`。不把 Velox accumulator 的进程内布局作为线协议，也不让 Velox 直接打开 Milvus 底层存储文件。

必须区分 Milvus 的“局部 / 归并 / 最终化”语义阶段与 Velox 的 `Partial / Intermediate / Final / Single` 执行 step。PoC 默认使用 `Single` 计算规范化状态，后续再比较使用原生 partial flush 的方案。这使第一版状态协议简单，也能对满足条件的分组归并验证 spill。

PoC 分开交付两个结论：计算后端是否改善 JSONBench；完成分批读取和状态流传输后，是否能在约定预算下完成高基数查询。前者通过不代表后者通过。

## 2. 背景、目标与非目标

### 2.1 已有证据

当前 SQL 方案见 [SQL Query 设计](20261104-sql-query.md) 和 [实现说明](../../sql-query-implementation.zh.md)。主工作区的 2026-11-24 测量记录（见第 20 节） 中，百万行完整 HTTP 响应中位数为：

| 查询 | 历史 native 延迟，ms | 本次重点 |
| --- | ---: | --- |
| Q1 | 46.250 | 低基数字符串分组、count、排序 |
| Q2 | 484.996 | 高基数复合分组、精确 DISTINCT、多层状态合并 |
| Q3 | 51.270 | 时间表达式先于分组、多列分组 |
| Q4 | 61.870 | 用户分组、时间 MIN、全局 TopK |
| Q5 | 80.600 | 时间 MIN/MAX、最终跨度、全局 TopK |

这些是既有构建和数据布局下的历史值，不是当前工作区的新基线，也不是 Velox 收益预测。Q2 诊断同时观察到 native grouping、QN merge、Proxy reduction、Go GC 和 protobuf 解码成本；部分 profile 分类包含或重叠，不能相加为精确耗时分解。

### 2.2 目标

1. 用同一 SQL、同一数据和同一读取语义比较 native 与 Velox。
2. 区分扫描 / JSON 读取、列转换、局部聚合、归并、传输、最终化的成本。
3. 证明多个 segment、worker、shard 下的精确 DISTINCT 和普通聚合结果正确。
4. 单独验证高基数、低内存、spill 恢复、取消及失败后的资源释放。
5. 给出是否继续投入，以及下一步瓶颈位于何处的可复现依据。

### 2.3 非目标

PoC 不新增 SQL parser、通用优化器、JOIN、窗口或 HAVING，不改变 ANN Search，也不一次性替换普通 Query 的 Arrow / 延迟物化路径。第一版不增加独立 Aggregation Service，不引入跨 shard shuffle，不实现查询 checkpoint 或 spill 文件跨节点恢复。

JSONBench 是第一组验收工作负载；代码按类型化计划和能力选择执行路径，不得匹配 SQL 文本、字段名或数据常量来优化。ClickBench 覆盖属于后续工作。

## 3. 原始 SQL 基线与接入位置

下表记录接入 Velox 前的 SQL 基线。实验分支的实际执行路径见第 4.1 节。历史 parser 文档中的独立 `SqlQuery` RPC 和 `aggregate_node` 不是当前接入基础。

| 环节 | 当前行为 | 代码入口 |
| --- | --- | --- |
| SQL 绑定、lowering | 生成查询局部投影 ID；AVG 展开为 sum/count；DISTINCT 参数扩展物理组键 | `internal/sqlparser/bind.go`、`lower.go:LowerAggregate` |
| DQL 任务 | 复用 Query 准备和执行；SQL 聚合保留全局最终化顺序 | `internal/proxy/dql/sql_query.go`、`task_query.go` |
| native Project | 选择 offsets 后执行 SQL predicate 和表达式；当前 SQL 分支一次返回所选结果列 | `internal/core/src/exec/operator/ProjectNode.cpp`、`SqlProjection.cpp:EvaluateSqlProjection` |
| segment 聚合 | `PhyAggregationNode` 持有 `GroupingSet`，输入结束后导出局部结果 | `internal/core/src/exec/operator/AggregationNode.cpp` |
| worker 归并 | 收集 segment 结果后执行 Query reduce pipeline | `internal/querynodev2/tasks/query_task.go`、`segments/query_pipeline.go:RunQNQueryPipeline` |
| shard 归并 | 合并 shard 内 worker 结果 | `internal/querynodev2/segments/query_pipeline.go:RunDelegatorQueryPipeline` |
| 共享 reducer | DecodeInternalResults → Merge → EncodePartial | `internal/util/queryutil/reduce_by_groups_op.go`、`internal/agg/aggregate_reducer.go` |
| 全局最终化 | 跨 shard 归并、DISTINCT 扩展键折叠、AVG 和输出表达式、排序与分页 | `internal/sqlquery/result.go:ReduceAggregate` |

当前 `GroupingSet::ensureInputFits()` 仍是内存检查 TODO，但另有 `maxGroups` 等限制，不能据此说当前完全没有资源限制。当前 SQL Project 中的 raw JSON fallback 读取可按 1,024 行分批，但输出列和 selected offsets 仍可能覆盖整个 segment 的选中行；这不等于完整投影已采用有界批次。

接入后保留既有 group / output 限制的语义；是否新增显式可调上限另行记录。历史百万行 Q2 需要超过默认 100,000 的物理组容量，实验曾配置 `common.groupBy.maxGroups=1000000`。新实验 A/B/C 必须使用相同上限并报告触发情况。spill 不能作为绕过逻辑组数或最终响应大小限制的理由；精确执行若达到上限，应失败而不是截断。

当前 QueryNode 的 batch 聚合入口接收结果切片；仅把该 reducer 换成 Velox，无法释放调用方仍持有的全部结果。已有 `QueryStream` 路径主要转发 worker 结果，不能直接视为已经实现 SQL 聚合流和有界分布式归并，详见第 10 节。

原始工作区存在未解决的合并冲突。已有实验使用独立工作树和构建缓存。正式对照前应在统一源码上重建，记录 Go、core、适配库和依赖指纹。

## 4. 总体架构与职责

```mermaid
flowchart TD
    P["Proxy：SQL 解析、绑定、能力检查、后端选择"]
    D["现有 shard / worker / segment 调度"]
    S["Milvus segment：快照、MVCC、删除与索引过滤"]
    J["SQL predicate、JSON shredding、分批投影"]
    L["Velox 局部聚合：输出规范化状态列"]
    W["worker：Velox 合并多个 segment"]
    G["Delegator：Velox 合并多个 worker"]
    F["Proxy native fragment：全局归并、DISTINCT 折叠"]
    O["最终表达式、全局排序 / TopK、分页"]
    R["Proxy：REST 结果格式化"]
    P --> D --> S --> J --> L --> W --> G --> F --> O --> R
```

| Milvus 保留的职责 | Velox 执行片段的职责 |
| --- | --- |
| SQL 语义与类型绑定、collection / partition 解析 | 类型化列上的聚合与表达式执行 |
| timestamp、读快照、segment pin、删除可见性 | 本片段 hash table、向量、算子状态 |
| 索引过滤、JSON typed reader 与 raw fallback | 满足条件的算子 spill / restore |
| fragment 分发、输入集合、RPC 和完整性检查 | 接收批次、产出批次、算子统计 |
| 跨组件预算与准入、取消、错误投影 | 向宿主暴露阻塞、完成和错误状态 |

Delegator 是 QueryNode 上的角色，其合并范围是本 shard；跨 shard 的 Final 仍在 Proxy。第一版 Proxy 需要加载同一个 native 聚合运行库并设置独立预算。纯 Go Proxy 构建继续使用 native 后端；无法加载运行库时不得声称实际执行了 Velox。

初期保留 Milvus 的 JSON / 时间表达式求值以固定语义，先评价聚合与归并。最终表达式可以在 Go 中按输出 batch 求值，再送 native 排序；排序前不得再次收齐所有行。迁移到 Velox 的标量函数必须逐项通过语义矩阵，不能直接用某一函数注册集合代替 PostgreSQL 风格语义。

### 4.1 当前实验分支的实际路径

以下描述 `poc/velox-aggregation` 的普通批量 SQL 查询。默认构建保留原生路径。实验构建中，C++ 的 `MILVUS_WITH_VELOX` 与 Go 的 `velox_pipeline && cgo` 分别控制接入，启用后仍要核对每一层实际执行的算子。

| 边界 | 现有实现 | 下一步改动 |
| --- | --- | --- |
| segment 内 | `PhyAggregationNode` 可调用 Velox。Q2 在满足条件时使用专用 C++ 键对表。只有分组键、没有聚合函数的计划走原生分组 | 保持读取与局部算法固定，增加原生状态批次出口 |
| 同一 worker 跨 segment | `retrieveOnSegments` 收集分段结果，`RunQNQueryPipeline` 在 Go 中组织归并 | 在生成每段 `FieldData` 前接入同一任务的 C++ 归并片段 |
| Delegator 跨 worker | `RunDelegatorQueryPipeline` 接收本 shard 的 `FieldData`，与 worker 复用 `NewDeduplicateByGroupsOperator` | 保留 shard 输入覆盖检查，逐步接收序列化状态页 |
| Proxy 跨 shard | `sqlquery.ReduceAggregate` 负责全局语义。Q2 可用 Go 精确集合融合最终归并和计数 | 在完整输入上执行全局归并、去重折叠、表达式和最终排序 |

批量路径的 `GroupAggReducer.mergeValues` 可透传单个非空输入。多个输入且分组不截断时，`mergeSQL` 优先尝试 Go 的双字符串计数归并或时间戳极值归并。其他已支持组合可经 `runVelox` 调用 C++，未匹配的计划仍走原生实现。流式分组另有 `GroupAggBuffer` 路径，不能由批量测试推断其覆盖情况。上述混合版本是性能对照，不满足第 5.2 节严格 `velox_all` 的定义。

核对入口包括 `internal/querynodev2/segments/{retrieve,query_pipeline}.go`、`internal/util/queryutil/{pipeline_builders,reduce_by_groups_op}.go`、`internal/util/queryutil/reduce_stream/query_reduce_stream.go`、`internal/agg/{aggregate_reducer,velox_pipeline}.go`、`internal/sqlquery/{result,velox_pipeline}.go` 和 `internal/core/velox/{SegmentAggregation,Pipeline}.cpp`。

### 4.2 下一步实施顺序与验收

本节细化第 18 节的跨层接入顺序。先隔离进程内物化成本，再改变传输格式，最后统一计算后端。每一步均保留上一步作为独立对照。

**第一步：同一 worker 内跨 segment 归并，RPC 不变。**

```text
当前   segment C++ → 每段 FieldData → Go 归并或重新打包进入 C++ → worker 结果
目标   segment C++ → 类型化状态批次 → 同一任务的 C++ 归并片段 → worker FieldData
```

- Go 继续选择、固定和调度 segment。每个查询尝试按 worker 任务和 shard 隔离归并实例，不跨请求、快照或 shard 共享可变状态。各 segment 可并行产生批次，先由一个消费者串行送入归并实例。需要进程内多路并行时再评估 Local Exchange。
- 在 segment 结果物化前交接 C++ 拥有的向量或批次句柄。能证明引用有效时共享缓冲，其他情况在解除 pin 前复制。队列按字节限制，取消时唤醒阻塞的生产者和消费者，释放已接受及尚未交接的批次。生命周期遵循第 8、9 节。
- 所有预期 segment 成功结束后，worker 才导出现有 RPC 所需的状态列及独立的 `AllRetrieveCount` 等元数据。保留空输入语义。已归并结果直接进入原返回路径，避免 Go 再次计入同一贡献。
- 验收时固定扫描、局部算子、归并算法和下游 RPC，比较同一批状态经 `FieldData → Go → cgo` 与进程内向量直连的差异。另列当前混合后端对照。核对每段结果物化次数、复制字节、Go 分配、峰值内存、CPU 和完整 HTTP 延迟。至少覆盖单段、多段重叠键、空段、growing 与 sealed 混合、输入乱序和中途取消。

**第二步：跨进程传输状态页，保留 Milvus RPC 和路由。**

- 先接入 worker 到 Delegator，再接入 Delegator 到 Proxy。每个生产者只沿原查询树向上游返回结果。页可以分批发送，不按分组键改投其他 worker。无需引入 Velox Remote Exchange 或新的网络服务。
- 复用第 6 节规范化状态列。候选编码为 Velox VectorSerde，具体格式由兼容性实验确定。Milvus 消息携带编码标识、版本、状态 schema 指纹、行数和载荷，并沿用第 10 节的生产者、尝试、序列与结束语义。接收端校验长度、解压预算和类型后再解码。Go 可转发页并管理所有权，C++ 恢复向量。网络仍有序列化、复制和解码成本。
- 在执行前确认整条路径的能力。旧节点或不支持的类型使用原 `FieldData` 路径。严格实验模式拒绝不匹配的计划。消费部分数据后遇到损坏、缺页或超时，按第 10.3 节丢弃本次尝试，禁止将新旧输入拼接。
- 验收时在相同归并算法下对照两种编码，实测线上字节数、编解码 CPU、队列峰值和端到端延迟。覆盖多 worker、多 shard、混合版本、重复页、截断页、缺失 END 和慢消费者。采用二进制页本身不能证明全链路内存有界。

**第三步：统一 Delegator 和 Proxy 的 C++ 归并。**

Delegator 只合并本 shard 的状态。Proxy 为每次查询尝试维护全局归并实例，收齐全部有效贡献后才折叠 DISTINCT、求最终表达式并执行全局排序和分页。目标路径只在最终输出边界生成用户结果列。严格对照逐层核对实际执行后端，分别列出 Go 计算、自定义 C++、Velox 和单输入透传。按第 6.2 节对照规范化状态上的 `Single` 与原生 `Partial → Intermediate → Final`，不能仅按层级替换 step。

### 4.3 为什么精确 DISTINCT 可以沿树归并

正确性依赖每份原始贡献恰好计入一次，以及每一层保留足够的信息。以第 7 节 Q2 的同一个 event 为例，表内每项表示 `(did, 局部行数)`。

| 输入范围 | 保留的状态 |
| --- | --- |
| worker A | (u1, 2)、(u2, 1)、(NULL, 1) |
| worker B | (u2, 3)、(u3, 1) |
| 覆盖 A、B 的归并点 | (u1, 2)、(u2, 4)、(u3, 1)、(NULL, 1) |

假设这就是全局输入，最终 `COUNT(*) = 8`，`COUNT(DISTINCT did) = 3`。直接相加局部去重数会把 u2 计算两次，得到 4。若 A、B 位于不同 shard，就将合并推迟到 Proxy。单输入也可能包含重复批次中的同一键，只有证明全局唯一后才可直接计数。各段私有字典编号在离开其作用域前必须还原或重映射。

## 5. 计划模型与后端选择

### 5.1 查询级与片段级描述

复用 `BoundQuery`、`AggregatePlan` 与 `SQLProject`，增加内部聚合执行描述；以下为逻辑字段，尚未分配 protobuf 字段号：

```text
AggregateExecutionSpec
  plan_version, state_version, semantics_version
  requested_backend, effective_backend, expected_stage_set
  group_slots: [slot_id, logical_type, physical_type, nullable]
  aggregate_slots: [function, input_slots, state_slots, output_slot]
  input_kind: RAW_ROWS | CANONICAL_STATE
  semantic_stage: LOCAL | MERGE | GLOBAL_MERGE | DISTINCT_FOLD
  state_schema_fingerprint
  timezone, comparison_policy, overflow_policy
  memory_and_queue_budget, spill_policy, driver_limit
```

保持物理 FieldID、投影 ID 与逻辑 Slot 三个空间分离。`min(v)` 与 `max(v)` 不能因为源 FieldID 相同而共享结果身份。重复 JSON 路径可以共享一次读取，但引用列仍有明确 Slot。

Velox PlanNode 由 native adapter 从此描述构建。第一版不传可执行 SQL 文本给 Velox，不引入 Substrait 转换依赖，不把 Velox PlanNode 序列化格式作为持久兼容接口。

### 5.2 后端模式

| 模式 | 用途 | 要求 |
| --- | --- | --- |
| `native` | 基线及回退 | 使用当前实现 |
| `velox_segment` | 实验 B | 仅 segment 聚合替换；导出状态必须兼容现有 Go reducer |
| `velox_all` | 实验 C | 局部、worker、Delegator、全局归并及 DISTINCT 折叠使用 Velox |

名称为拟定的内部实验选项，不是已有 REST 参数。配置通过现有 paramtable 接入；PoC 可先使用部署级选项，避免新增长期公开 API。每个请求记录实际执行 stage 集合；实验 B 的 Go 归并属于预期，实验 C 缺任何已声明 Velox stage 都必须判为执行覆盖失败。

严格实验模式不允许静默 fallback。将来提供自动选择时，只能在执行前，依据全查询能力检查决定回退；错误、OOM、超时或已消费状态后不能改走 native 并重复计入结果。

第一版以同版本、全节点启用的隔离实验集群为前提。后续生产接入需显式协商 backend、计划版本和状态版本。新增 proto 字段可能被旧节点忽略，因此“protobuf 能解码”不构成能力确认。

## 6. 聚合状态协议与正确性

### 6.1 规范化状态

PoC 状态列按函数而不是展示输出定义，所有中间层返回同一个规范化 schema：

| SQL 聚合 | 局部状态 | 归并运算 | 最终化 |
| --- | --- | --- | --- |
| COUNT(*) | 非 NULL `int64 count`，空输入为 0 | `SUM(count)`，空归并修正为 0 | count |
| COUNT(x) | 非 NULL `int64 non_null_count` | `SUM(non_null_count)` | count |
| SUM(x) | nullable sum，全部 NULL 时为 NULL | `SUM(sum)`，保持类型和有效性 | sum |
| MIN / MAX(x) | nullable value | 同类型 MIN / MAX | value |
| AVG(x) | nullable sum、非 NULL count | 分别 SUM(sum)、SUM(count) | count=0 时 NULL，否则 sum/count |
| COUNT(DISTINCT x) | 保留扩展物理组键中的 x | 对扩展键继续精确归并 | 全局唯一后折叠，忽略 NULL x |

这是状态的逻辑定义，具体物理类型必须与当前 reducer 的类型映射对齐。整数 SUM 不能为方便转成 double；时间 MIN/MAX 保留完整精度。AVG 第一版仍展开为 SUM 与 COUNT，避免跨 RPC 引入 Velox 自有 AVG 中间类型。

对现有 INT64 SUM、浮点 SUM / AVG，必须明确溢出和重排容差。Velox 的数值提升或溢出策略与现有实现不一致时，该类型 / 函数组合不进入已支持集合；不能把这种差异伪装成性能提升。JSONBench 未覆盖的 SUM / AVG 需要独立正确性测试，不能从 Q1–Q5 通过推断。

### 6.2 Velox step 的选择

Velox 提供多种聚合 step，原始值和中间状态的函数签名不同。[聚合说明](https://velox-lib.io/docs/develop/aggregations.html) 中的 step 是执行接口，不能只按 Milvus 层级名称机械套用。

PoC v1 的明确选择如下：

| Milvus 阶段 | 输入 | Velox v1 执行 | 输出 |
| --- | --- | --- | --- |
| LOCAL | 原始类型化列 | `Single`：count / sum / min / max | 可再合并的规范化状态 |
| MERGE | 规范化状态列 | `Single`：sum(count)、sum(sum)、min(min)、max(max) | 同 schema 状态 |
| GLOBAL_MERGE | 所有 shard 的状态 | 同上，消费完整输入集合 | 全局规范化状态 |
| DISTINCT_FOLD | 全局唯一扩展键及其状态 | `Single`：按逻辑组折叠 | 最终组及聚合值 |

`Single` 的局部结果对本 segment 已完成计算，但对整条分布式查询仍是 partial。此设计刻意把“状态可合并性”与 Velox 原生 intermediate 编码解耦。

例如输入状态 count=100，merge 必须求 SUM 得到 100；再次执行 COUNT 只能得到 1。所有中间层必须从 state schema 构建合并计划，不能复用 LOCAL 的 raw-input 计划。

后续实验可把 LOCAL 改成 `Partial`，或在进程内采用原生 `Partial → Intermediate → Final`。届时需实现并验证 native state 与规范化状态的转换；不能直接将 opaque ROW 或 accumulator bytes 塞入现有列协议。

### 6.3 空输入、单输入与重复组

全局无输入聚合返回一行：COUNT=0，SUM/AVG/MIN/MAX=NULL；有 GROUP BY 的空输入返回零行。零行 batch、空响应和 NULL 值是不同状态。COUNT 状态归并用 SUM 时要处理 SUM(empty)=NULL 与 COUNT(empty)=0 的差异。

同一组可以出现在多个 batch、segment 或 worker 中。即使只有一个上游，也必须完成片段声明的去重 / 归并；不能因为上游数量为 1 就把若干尚未归并的 batch 标为“全局唯一”。

第一版状态 envelope 至少包含 schema / semantics 版本、输入类型、组键顺序、状态列顺序和 fingerprint。空结果同样携带 schema。接收端验证列数、行数、validity、物理类型和输入 stage，发现内部协议错误时失败，不能猜测类型或当成零行。

`AllRetrieveCount`、扫描字节和执行统计与聚合状态分开累计，避免每发一个 batch 就重复附加整段统计。

## 7. 精确 DISTINCT：Q2 的完整执行

### 7.1 语义

Q2 从满足 `kind=commit AND operation=create` 的行中，按事件类型统计总行数和不同 did 数量。其逻辑结构为：

```sql
SELECT event, count(*) AS count, count(DISTINCT did) AS users
FROM filtered_events
GROUP BY event
ORDER BY count DESC;
```

局部 cardinality 不可相加；跨 shard 的同一 did 必须精确去重。不能使用近似 distinct，也不能通过限制中间组数来丢弃合法贡献。

### 7.2 v1 扩展组键方案

```text
segment：GROUP BY (event,did)，COUNT(*) → n
worker：GROUP BY (event,did)，SUM(n) → n
Delegator：GROUP BY (event,did)，SUM(n) → n
Proxy 阶段一：GROUP BY (event,did)，SUM(n) → n
Proxy 阶段二：GROUP BY event，SUM(n) → count，COUNT(did) → users
最终：ORDER BY count DESC
```

阶段二只能接收阶段一完整归并后的输出；阶段一可分批输出，但每个 `(event,did)` 在该最终输出流中必须恰好出现一次。两个算子可以在一个 Task 中通过 batch 相连，各自持有独立算子状态。

反例：worker A 的 `(e,u1)` 行数 2，worker B 的 `(e,u1)` 行数 3；全局阶段一得到 `(e,u1,5)`，阶段二得到 count=5、users=1。

NULL did 保留在阶段一的组键中，参与 n 的求和，在阶段二被 COUNT(did) 忽略。某个 event 全部 did 为 NULL 时仍必须输出该 event，users=0。NULL event 与空字符串 event 不相同。

第一版仅支持能力检查通过的单个 DISTINCT 参数形状；多种独立 DISTINCT 参数不机械扩展后直接 count，因为它们可能在其他维度重复。该形状在执行前回退 native，严格实验模式则显式报告不支持。

### 7.3 容量与后续演进

v1 的扩展状态规模接近不同 `(event,did)` 对数，Proxy 仍需接收这些状态。Velox 可改善单进程计算和落盘，但不会自动减少跨 shard 传输量或消除 Proxy 容量上限。

规模化版本可将普通聚合与 distinct 分支拆开：distinct 对按 hash(event,did) 分区，完成全局去重后按 event 计数，再与普通聚合结果对齐。多个 DISTINCT 参数需独立分支或携带标记的数据流。该方案需要新 shuffle 协议和输入覆盖 / 失败处理，属于第 17 节，不作为当前 PoC 的已实现能力。

## 8. 批量读取、物化与 ownership

### 8.1 读取边界

目标数据通路为：

```text
已 pin 的读快照与可见性 bitmap
  → 选中行的 offsets 游标
  → SQL predicate 所需列
  → 当前 batch 中通过谓词的行
  → 分组键和聚合输入列
  → Velox vector → 聚合
  → 输入 batch 释放
```

PoC 先复用现有 evaluator 对一个 offsets batch 求值，维持 JSON 路径、数值、时区和 predicate 语义；后续再减少重复求值。对空 batch 继续读取下一批，不能把“本批全部被过滤”当成整个输入结束。

batch 同时限制行数和字节数，实验起点可采用 4,096 行 / 4 MiB，再做敏感性测试；这不是产品默认值。超大单值需受独立上限约束并按现有输入 / 存储语义报错，不能为了满足 batch 上限拆坏一个值。

将 `find_first_n(Unlimited)` 的完整 offsets 向量切成 batch 只能限制投影内存，仍有 O(segment rows) 的 offsets 和 bitmap。第一轮可保留并计费；要声称有界扫描缓冲，必须新增在固定快照上等价遍历的 offsets 游标，同时验证 growing PK 去重、sealed、删除和过滤语义。不能直接扫描 bitmap 就假定等价。

### 8.2 JSON shredding 与延迟物化

typed reader 缺值表示需要判断 raw fallback，不是权威 SQL NULL；存储读取失败也不是 typed reader 缺值。保留按路径 / 类型选择 reader、缺失 offsets 批量 raw 读取，以及数值对象键的 SQL 解释。

PoC 先让 Milvus 输出最终聚合输入列，再构造 Velox vector。`LazyVector` 是后续可选优化，需要实现自己的 row-selection 到 segment offsets 映射、loader、snapshot pin 和取消边界；不能依靠类型名称自动获得延迟读取。[LazyVector 接口](https://github.com/velox-foundation/velox/blob/04ea9d3f418c7736f227e3aa029ebc40f042b654/velox/vector/LazyVector.h)

所有聚合键和实际参与聚合的值最终都需要读取。晚物化主要减少无关列、被过滤行及提前不再需要的输出列，不消除这些必要输入。

### 8.3 列转换与生命周期

进程内优先从 Milvus 列构建 Velox vector；需要跨 Go/C ABI 时采用 C-owned buffer 或 Arrow C Data Interface。字符串布局、validity、offset 和对齐都需要明确适配，第一版允许安全复制并计时。

Arrow bridge 对某些类型会分配或复制，导出结果还要求调用 release，不能预设全链路零拷贝。[Bridge 接口及 ownership](https://github.com/velox-foundation/velox/blob/04ea9d3f418c7736f227e3aa029ebc40f042b654/velox/vector/arrow/Bridge.h)

ownership 约定：

1. 未被 `AddInput` 接受时，调用方继续持有并负责释放输入；接受后由 native adapter 持有 C-owned owner。
2. 借用字符串或 reader view 时，底层 snapshot / reader / buffer pin 必须覆盖 vector 使用期；无法证明时复制到查询内存池。
3. native 异步执行不能保留普通 Go slice / string 的指针；Go 引用不得绕过 cgo 生命周期要求。
4. 输出 batch 的 release 恰好执行一次；Close 等待任务退出后使 handle 失效，已经导出的输出 owner 独立保持其 buffer 和 pool 有效，直到最后一次 release。Close 不等待调用方释放这些输出，避免取消时发生循环等待；它们占用的预算在真正释放前仍需计费。
5. 将输出转成 REST 所需对象的复制和格式化成本纳入端到端计时。

## 9. Native 运行时与 C ABI

### 9.1 执行片段

使用 Velox Task、QueryCtx、内存池和 driver 生命周期，注册必要函数和输入 source。实现一个有界 batch source / source operator，逐批喂数；`ValuesNode` 只用于小规模重放实验，不把全量数据预装进 Values 作为生产接入。

每个 LOCAL 或 MERGE fragment 一次 Create、若干 AddInput、一次 NoMoreInput、多次 GetOutput，最后 Close。worker / Delegator 调度归并时需要遵守同样的片段生命周期。

以下为接口语义草案，具体函数签名在实现中确定：

```text
Create(spec, process_runtime, budget) → handle
AddInput(handle, batch) → ACCEPTED | BLOCKED | ERROR
NoMoreInput(handle) → status
PollOutput(handle) → BATCH | BLOCKED | FINISHED | ERROR
Wait(handle, deadline) → ready_or_terminal
Cancel(handle) → status
GetStats(handle) → fragment_stats
Close(handle) → drained_status
```

`BLOCKED` 不代表 EOF；NoMoreInput 也不代表输出已耗尽。输入端和输出端必须能交替推进，避免生产者阻塞时没有执行者消费输出。等待通过 future / event 与 Go scheduler 对接，不忙轮询，不长期占用一个稀缺 Milvus 执行线程。

Cancel 幂等，唤醒所有等待者；Close 停止接收输入并 drain 已启动的 driver / spill IO，然后释放资源。Cancel 与 Close 不能等待仍被自己持锁阻塞的工作；只有约定的 Cancel / 状态读取可以与片段执行并发，普通 AddInput 和 PollOutput 的调用由 adapter 串行化。

### 9.2 并发与预算树

Velox runtime、CPU executor 和 IO executor 按进程初始化，不为每个 batch 新建线程池。PoC 从每片段一个 driver 开始，segment 并发仍受 Milvus 调度限制；后续只在总 CPU 预算不变时比较更多 driver。

单个进程内使用 query root pool → fragment pool → operator pool。相同进程兼任 worker / Delegator 时，它们要受同一进程预算控制，不能各拿一份“节点总预算”。跨进程预算由 Milvus 分配，Velox pool 不跨节点共享。

## 10. 状态传输、背压与重试

### 10.1 两个独立里程碑

| 里程碑 | 传输方式 | 能得出的结论 |
| --- | --- | --- |
| 计算 PoC，B/C0 | 现有 batch RPC / FieldData；native 内按 batch 消费 | 当前数据规模下的计算和端到端收益；仍受整包收集约束 |
| 有界执行，C1 | segment 到 worker、worker 到 Delegator、Delegator 到 Proxy 全部有界流 | 在已声明扫描 / 输出限制内验证查询内存与 spill |

第一种不能在先收齐的结果切片上“分批转换”后就宣称全链路流式。应分别记录容器中保留的 protobuf、转换副本和 native 状态。

### 10.2 流协议

先评估复用现有 QueryStream 的传输设施，但新增明确的 SQL aggregate 模式与能力检查。原有 stream 的普通查询用途不因此改变。拟定消息语义：

```text
OPEN(query_attempt, fragment, producer, state_schema, version)
DATA(sequence, row_count, state_columns)
END(final_sequence, terminal_statistics)
ERROR(typed_status)
```

TCP/gRPC EOF 不能替代成功 END。Proxy 在计划中保存预期 shard 集合，Delegator 保存预期 worker / segment 覆盖；所有预期 producer 成功结束后才允许完成最终化。执行计划若可合法折叠角色，仍需记录覆盖集合，不能仅按 stream 数判断完整。

上游只在下游有 byte credit 时读取 / 编码下一批。每条边限制消息字节、队列字节和 active producers，累计 fan-in 也有上限；流控不只是“每 channel 固定几个 batch”，因为 batch 宽度可变。分配 credit 时保留各输入和最终控制消息的推进空间，防止某一路长时间占满队列。

`Single` 算子通常在消费完输入后才输出。它的阻塞状态通过 spill 控制，而不是依靠更小的网络包；输出结束时仍必须分批导出，不能重新汇总成巨大 `RetrieveResults`。

### 10.3 重试策略

PoC 不实现消费一半状态后的单 producer 重放：count/sum 不是幂等合并。流建立前可沿现有规则重试；任何 DATA 被下游接受后发生 producer 失败，本次 query attempt 整体失败，取消所有 fragment 并丢弃累积状态。

如需重试，创建新的全查询 attempt，清空旧状态，以相同的有效读快照重新执行；如果无法重新获得该快照则返回失败。晚到 batch 根据 attempt / fragment 身份拒绝，不能混入新请求。最终 HTTP 响应在所有阶段成功后发布，不将半成品聚合结果返回成功。

后续细粒度重试需要基于输入覆盖与 attempt 的 replacement / commit 机制；仅增加 batch sequence 去重不能解决整个 producer 的重复贡献。

## 11. 内存管理与 spill

### 11.1 可以复用的能力和边界

核对的 Velox 版本中，`AggregationNode::canSpill()` 要求 step 为 Final 或 Single、有 grouping key、无 pre-grouped key，并启用聚合 spill。因此不能假设原生 Partial / Intermediate 自带该路径。[固定版本源码](https://github.com/velox-foundation/velox/blob/04ea9d3f418c7736f227e3aa029ebc40f042b654/velox/core/PlanNode.cpp#L306-L311)

v1 使用 Single 对规范化列做聚合，目的之一是让分组 merge 满足这一入口条件；具体函数、内存 reclaimer、Task 和磁盘设置仍需真实执行确认。无 grouping key 的 count/sum/min/max 状态很小，可以在内存中完成，不强行为它们增加 dummy key 来证明 spill。

Partial 是后续优化项，可通过阈值提前输出再由下游合并；它不是无限内存保证，单批输入、字符串宽度、转换副本和全局状态仍有独立上限。相关阈值与 spill 开关必须在锁定版本核对。[QueryConfig 源码](https://github.com/velox-foundation/velox/blob/04ea9d3f418c7736f227e3aa029ebc40f042b654/velox/core/QueryConfig.h)

### 11.2 查询预算

Velox 的 pool 与 arbitration 可管理其执行内存，但不自动覆盖 Go heap、segment cache、RPC 和其他 native 内存。[内存管理说明](https://velox-lib.io/docs/develop/memory.html)

每进程查询工作集计费至少包括：

```text
M_query = offsets / 扫描缓冲 + 投影列 + 转换副本
        + Velox 聚合 / 排序状态 + 编解码和传输队列
        + 输出缓冲 + spill 写入 / 恢复保留空间
```

进程还要为共享 segment cache、Go runtime、allocator 保留页和其他请求留出 headroom。pool limit 不是进程 RSS hard limit，报告中分别给出 pool 峰值、Go heap、进程峰值和容器内存。

最终 REST 结果本身也可能很大。v1 继续执行现有响应大小限制；即使上游可 spill，最后格式化和缓冲的内存仍应按这个限制预留。不能用带 LIMIT 的 Q4/Q5 证明无 LIMIT 的全结果输出具有与行数无关的内存上界。

PoC 采用固定进程总预算和查询准入；按进程 / 查询 / fragment 分配 CPU、内存、queue、spill disk 预算。跨节点声明分配总量，不把每个 worker 的限额写成全查询限额。借用的外部 buffer 也由宿主预算计费，避免在 pool 外形成无上限缓存。

### 11.3 spill 执行

同时配置全局开关、聚合 / 排序开关、spill directory、IO executor、reclaimer、磁盘配额和恢复保留内存。仅设置一个阈值不足以建立回收闭环。

spill 与 restore 都计入延迟和 IO；恢复阶段同样可能 OOM、出现倾斜或达到分区递归限制。启用 spill 不承诺任意大小输入都成功。[Spill 机制](https://velox-lib.io/docs/develop/spilling.html)

排序分别评估完整 OrderBy 和 TopN：不能假设当前 TopN 与 OrderBy 具有相同 spill 能力。第一版优先使用已验证可 spill 的全局 OrderBy，后接 LIMIT/OFFSET；优化为 TopN 需独立核对实现并验收。

### 11.4 临时文件与清理

使用运维配置的本地绝对 spill root，拟定子目录：

```text
<spill-root>/<process-nonce>/<query-attempt>/<fragment-id>/
```

目录由运行时生成，不能由 SQL 参数直接指定。spill 不放进 segment manifest、insert_log、index 或资源文件目录，不拼接 `minio.rootPath`，不交给 DataCoord segment GC。遵守 [storage path contract](../../agent_guides/storage/path_contract.md) 的完整路径和所有权规则。

创建目录前预留节点 / 查询磁盘额度；写入、恢复和删除都由 owner 跟踪。Close 在相关 IO / reader 退出后清理自己的精确目录。清理失败可观测并保留待重试记录，磁盘计费在实际释放之前不消失。

启动时仅回收该实例独占 root 中、能证明属于已退出进程的目录；共享卷上不能按“不是我的 nonce”删除其他进程目录。具体 owner lock / 活跃标记策略须在 spill 实现中落地并测试，不能用路径前缀猜测所有权。

spill 文件是本次只读执行的临时数据，进程退出后不恢复查询。需要时可启用与部署要求匹配的临时盘加密；不能未经验证声称已有 segment 加密自动覆盖这些文件。

## 12. SQL 语义与能力矩阵

| 项目 | v1 策略 | 必须验证的反例 |
| --- | --- | --- |
| NULL | 显式 validity、按现有 SQL 规则分组与排序 | NULL / 空字符串、全 NULL、空输入 |
| JSON | 继续使用现有 reader 与 evaluator | missing、JSON null、混合类型、数字字符串对象键 |
| INT64 | 保留整数精度 | 超过 2^53、边界值、溢出 |
| 时间 | Milvus 完成分组前转换；MIN/MAX 使用对齐的时间物理值 | 负 epoch、同小时不同时间、时区、微秒差 |
| AVG | sum/count 到最终边界再相除 | 分片行数悬殊、count=0 |
| DISTINCT | 支持单参数且等价关系已核对的类型 | 跨 segment / shard 重复、NULL did、单输入多批 |
| 浮点分组 | 未核对 NaN / signed zero / hash 与 equality 前不启用 | +0/-0、NaN、Inf |
| 字符串 | 对齐当前字节比较 / 排序约定 | UTF-8、空串、长串、相同前缀 |
| ORDER BY | 全局合并和最终表达式完成后执行 | 局部 TopK 反例、NULLS FIRST/LAST、OFFSET |
| 未排序结果 | 不要求稳定顺序 | multiset 正确性 |

Q3 必须先提取 hour 再分组，不能先按原始 timestamp 分组后显示 hour。Q5 必须先合并全局 MIN/MAX，再相减和排序，不能合并局部 span。

SQL 未指定 tie-breaker 时，不要求两个 backend 对并列行给出相同任意顺序。正确性比较按排序约束和合法并列集合检查；用于固定基准的 SQL 若增加 tie-breaker，必须给 A/B/C 全部同样增加，并把它作为另一组工作负载记录。

## 13. 错误、取消与端到端验证契约

遵守 [错误处理指南](../../dev/error_handling_guide.md) 和 [casebook](../../dev/error_handling_casebook.md)。本节给出待实现、待验证的预期行为，不代表错误重试已经打通。

| 故障来源 | 预期类别与处理 | 验证终点 |
| --- | --- | --- |
| 用户 SQL / cast / 数学输入本身不合法 | 既有 Input 错误，停止该请求 | REST 业务 code 与分类 |
| 内部 state schema / plan 违约 | System；保留内部协议上下文 | native → Go → RPC → Proxy |
| 后端 / 版本能力不支持 | 执行前回退或严格模式明确失败 | 不执行部分计划、不误报 Velox |
| Velox 查询内存或磁盘配额耗尽 | 资源类 System；停止本 attempt | 无半结果、无重复累计 |
| 请求取消 / deadline | 保留取消或超时身份，唤醒 source / RPC / IO 等待 | 请求完成与资源释放 |
| 存储限流 / not-ready | 保留上游原始类别；按调用者既有策略处理 | 真正的重试 / failover 消费点 |
| 数据或 spill 文件损坏 | 完整性 / 存储类 System，禁止降为 NULL | 请求明确失败 |
| spill 目录不可写 / 磁盘满 / IO 错误 | 按真实原因归类，不当作参数错误 | 失败退出、清理与配额回收 |
| worker 丢失 / RPC 中断 | 本次 attempt 失败；按第 10 节重启或返回 | 防止 partial 重放造成重复 |

Velox exception 的名称或 user/system 标志不能单独决定 Milvus blame：用户 SQL 导致的除零与 Milvus 自己生成了非法 PlanNode 属于不同来源。adapter 应按来源保留结构化错误，再映射到现有 error family；不手选 20xx 数字。

当前 Milvus `ExecOperatorException` 已继承 `SegcoreError`，Driver 的对应 catch 保留已有 code；但普通 `std::exception` 仍可能进入通用错误路径。Velox 新增入口需要在进入该路径前进行明确转换，不通过 stringify 丢弃类别。Go 添加上下文只用 `merr.Wrap/Wrapf`。

实现验收按仓库 G1–G4 执行：先审计真实来源及所有 rewrite / catch，再逐个故障从 origin 追到 consumer，最后核对状态、重试次数和无重复贡献。重点搜索 `throw`、`catch`、`ToString()`、`runtime_error`、`FailureCStatus`、`SegcoreError`、`merr.Status`、`retry.Do`、调度器重试与 Proxy failover。仅测试一个 exception translator 不算端到端验证。

任何无法在该 PoC 中触发或完整追踪的故障，在报告中列为未验证；不得写成“已支持可靠重试”“OOM 自动 fallback”或“所有资源错误已正确分类”。

## 14. 观测与实验数据

先使用运行时统计和独立采样形成 per-attempt 报告。需要新增长期指标时，使用固定 stage / backend / result 枚举，Go 日志只用携带实际 ctx 的 `pkg/v3/mlog`。查询、路径、segment、SQL 文本和错误字符串不进入 metric labels。

建议记录：

| 指标组 | 内容 |
| --- | --- |
| 覆盖 | 请求 backend、实际 stage backend、计划 / state schema hash、source commit |
| 扫描 | 可见行、predicate 后行数、typed hit、raw fallback 行 / 字节 |
| 转换 | batch 数、复制字节、转换 CPU / wall、输出物理类型 |
| 聚合 | 输入 / 输出行数、物理和逻辑组数、各层 hash 状态峰值 |
| 传输 | protobuf / 列式字节、编码 / 解码时间、队列峰值、credit 等待 |
| 资源 | pool 使用 / reservation、Go alloc / GC、进程 CPU、RSS / 容器峰值 |
| spill | 写读字节、文件数、spill 次数、恢复时间、清理未完成字节 |
| 结束 | 正常 / 取消 / 超时 / typed error、清理耗时、剩余 handle / pin |

分阶段 wall time 可能重叠；不能把所有 segment 耗时相加当成客户端延迟，也不能相加各直方图的 P99。客户端完整 HTTP 计时作为主指标，per-attempt trace 和 CPU profile 用于解释归因，参考 [观测指南](../../agent_guides/observability/README.md)。

采样诊断与正式计时分开；正式对照只保留低开销且 A/B/C 一致的观测。剖析器和每值 reader hook 的开销不能混入收益结论。

## 15. 构建、依赖与代码改动

### 15.1 依赖接入

增加默认关闭的构建选项，例如 `MILVUS_WITH_VELOX`，名称最终由实现确定。只构建 vector、exec、必要函数和 spill 依赖，不引入 Velox 的独立服务或另一套存储 connector。

当前 core 为 C++20，Conan 已固定 Arrow、Folly、fmt 等版本。先检查编译器、libstdc++ ABI、异常 / RTTI、SIMD、Folly / fmt 符号和 Arrow bridge 是否能与候选 Velox 共存。C ABI 不会自动消除同进程内的重复符号 / ODR 问题。

优先使用一致的依赖图；无法兼容时评估隐藏符号的独立 DSO，但不默认认定可行。若需要大范围依赖升级，先报告范围和兼容实验；也可退到独立进程重放 microbenchmark 作内核研究，但它不能替代本设计的进程内端到端 PoC。

锁定实际 Velox commit、依赖 lock、编译选项及 runtime library hash。A/B/C 尽量使用同一包含两种 backend 的 binary；若必须改动读取 / 传输框架，增加“新框架 + native kernel”控制组，避免把框架改动全部归功于 Velox。

### 15.2 预期改动地图

| 位置 | 计划改动 |
| --- | --- |
| `internal/sqlparser` / `internal/proxy/dql` | 能力检查、backend 和状态 schema 计划 |
| `internal/core/src/query/PlanProto.cpp` / `plan/PlanNode.h` | 解码内部执行描述，检查版本 |
| `ProjectNode` / `SqlProjection` | 有界 batch；后续 offsets 游标，复用读取语义 |
| core 新增 Velox adapter 与 C ABI | Task / pool / source / state conversion / stats / cancel |
| `internal/util/segcore` 或专用 native wrapper | C-owned batch、handle 生命周期、typed status |
| `internal/util/queryutil` | 可切换的聚合 reducer；最终批次协议 |
| `internal/querynodev2/tasks`、`segments`、Delegator | 本地批次输入、状态流、完整性及背压 |
| `internal/sqlquery` / Proxy task | 全局归并、DISTINCT fold、批量最终投影与排序 |
| `pkg/proto/*.proto` | 需要时新增有版本的计划 / 状态消息；字段号由实现审核 |
| `pkg/util/paramtable` / `configs/milvus.yaml` | 构建与执行开关、预算、spill root |
| `tests/e2e/jsonbench_*` | backend 对照、fingerprint、正确性、资源及原始采样 |

只修改 `.proto` 源后重新生成，不手改 `.pb.go`；mock 通过对应生成目标更新。新增 pkg 依赖从 `pkg/` 的独立 go.mod 操作。

## 16. JSONBench 实验与验收

### 16.1 工作负载

复用 [JSONBench 设计](../../jsonbench-e2e-design.md)、`tests/e2e/jsonbench_1m_test.go` 的 Q1–Q5，及 `jsonbench_compare.py` 的独立 source oracle。完整 SQL 以记录的 workload 文件和 hash 为准。

| 查询 | 输入与输出语义 | 不能省略的阶段 |
| --- | --- | --- |
| Q1 | `commit.collection` 分组计数，按 count 降序 | 所有行的 JSON 提取、最终排序 |
| Q2 | commit/create 过滤，event 分组，count 与精确 distinct did | 跨来源 `(event,did)` 唯一化、逻辑组折叠 |
| Q3 | commit/create 与三种 event 过滤，event/hour 分组 | 时间转换在分组前，按 hour/event 排序 |
| Q4 | post 过滤，用户最早时间，升序 LIMIT 3 | 全局 MIN 后 TopK |
| Q5 | post 过滤，用户最大最小时间跨度，降序 LIMIT 3 | 全局 MIN/MAX 后差值和排序 |

### 16.2 固定基线

记录输入 gzip SHA256、实际载入行的内容 fingerprint、行数、schema、索引、shredding 开关、segment IDs / 行数、shard / replica / worker 布局、CPU affinity、内存 / 磁盘预算和服务配置。

固定一份百万行主数据；小数据反例先测正确性。多 segment / worker / shard 的实验单独控制分布，不能只改变 shard 数就假设已经覆盖多个 worker。主计时期间停止会改变 segment 布局的后台 compaction，并记录必要后台任务。

每次运行验证 Go executable、实际加载的 core / Velox library hash，不能只记录源码版本。数据 reuse 不能仅靠 count=1,000,000 判断相同来源。

### 16.3 A/B/C 与归因

| 实验 | 改动 | 主要回答 |
| --- | --- | --- |
| A | native 当前路径 | 新跑的基线 |
| B | Velox LOCAL，Go 合并和最终化 | 局部 kernel 收益和转换开销 |
| C0 | Velox 各层聚合与 DISTINCT；先保留原有 RPC | 完整计算后端的端到端收益 |
| C1 | C0 + 分批读取、状态流、背压及 spill | 资源约束下的完整执行能力 |
| A1，必要时 | C1 的读取 / 传输框架 + native kernel | 拆分框架收益与 kernel 收益 |

另做同输入 batch 重放，分别测 native / Velox 的转换与聚合；重放不包含真实存储和 RPC，结果只用于解释，不作为主性能结论。

第一轮 C0 允许按批复用 Go 最终标量求值；全局归并和 Q2 fold 必须走 Velox，不能最后再次调用原来的整表 `ReduceAggregate` 建 Go map。排序使用第 11 节已核对的路径，并在报告列出实际 backend 边界。

### 16.4 测量方法

同机、同资源、顺序运行，采用 A/B/A 与反序轮次控制漂移。每 query / variant / round 至少 2 次 warmup、10 次正式样本，至少 2 轮；存在漂移或样本不足时增加采样并保留原因。

主计时从 HTTP 请求发送到完整响应读取完成，包含格式化和网络；oracle 检查在计时外。每次 warmup 和正式响应都检查业务 code 和结果，错误不能从延迟统计中默默删除。分别报告 warm / cold，冷启动和 cache 清理方法明确记录，不强行把第一轮称为可复现 cold cache。

报告中位数、离散程度、各轮值、CPU seconds/query、Go 分配及全进程峰值。多进程总工作集使用 `max_t(sum_process RSS(t))` 或统一容器采样，不能把各进程不同时刻的峰值直接相加冒充同步峰值。

并发测试在正确性和单请求实验之后进行；固定客户端并发度并保持总线程预算一致，报告吞吐、失败率与尾延迟。少量单请求样本不足以宣称稳定 P99，并发报告需要单独延长窗口和增加完成数。

### 16.5 验证矩阵

| 维度 | 最小覆盖 |
| --- | --- |
| backend | A、B、C0；资源结论必须包括 C1 |
| 数据状态 | growing、sealed、混合；shredding off / on |
| 拓扑 | 多 segment 单 worker、多 worker 单 shard、多 shard |
| 分组语义 | NULL / 空字符串 / 长字符串、重复组跨 batch、全 NULL、空输入 |
| 聚合语义 | sum/count AVG、混合普通与 distinct、时间精度、全局 TopK 反例 |
| 资源 | 正常预算、受限预算且真实 spill、输出大小超限 |
| 故障 | 取消、deadline、OOM、磁盘满 / 不可写、spill 读写 / 损坏、RPC 中断 |
| 读取故障 | typed 缺失正常 fallback；存储失败不被转成 NULL；限流 / not-ready 追踪 |
| 生命周期 | 反复创建取消、Close 与 IO 并发、零残留 pin / handle、可解释的清理失败 |

spill 测试使用增加 distinct 基数和字符串宽度的合成数据，保持可独立计算的精确结果。需要同时证明落盘字节大于零、恢复路径运行且结果正确；百万行主数据没有触发 spill，不能据此验收。

### 16.6 决策门槛

正确性、无静默 fallback、无重复贡献和可解释的资源回收是硬门槛。性能目标暂定 Q2 完整请求中位数降低至少 20%，Q1/Q3/Q4/Q5 不出现稳定超过 5% 的回退；这些是实验前目标，不是预测或实现保证。

以多轮配对结果和不确定区间判断“稳定”；环境漂移大于该量级时不按阈值硬判。若 Q2 内核更快但 HTTP 没改善，报告明确保留该结果，根据读取 / 转换 / RPC / Proxy 证据决定是否继续。若主要收益来自 A1 的框架改进，应分别归因。

有界执行另行验收：在声明的扫描、输出和磁盘限制下，受限内存场景可完成并保持正确；超出限制应返回明确错误，无部分成功或无限排队。spill 允许以更高延迟换取容量，不能要求它同时保证更快。

## 17. 后续规模化架构

**暂缓跨节点 Hash Shuffle。** 树形归并已经能完成精确聚合，但最上层仍须处理全部未折叠的唯一键。若多节点扩容实验确认高基数状态持续压满某个 Delegator 或 Proxy 的 CPU、内存或链路，且进程内归并、状态压缩和分批传输仍不能满足目标，再单独评估分区归并。评估时比较额外网络轮次、热点键倾斜和失败恢复成本。候选拓扑如下：

```text
QueryNodes：扫描 → 局部状态
                 ↓ 按 group key 分区 exchange
Aggregation workers：归并 → 全局组最终化
                 ↓ 最终候选 / 结果批次
最终排序 / TopK 合并 → Proxy 响应
```

Aggregation worker 可以先是 QueryNode 内的请求级任务。Milvus 定义 group partition、输入覆盖、attempt 和流控；Velox 执行本 worker 的片段。exact distinct 的首轮分区键通常是 `(group, distinct-value)`，后续按 group 计数归并，不能只按本地 cardinality 分区。

只有某个 worker 已收到某组的全部贡献、该组最终值已确定时，才可以依据最终聚合排序做安全的局部 TopK，并按全局排序规则合并候选。普通 shard 局部聚合不能提前截断。

该阶段需要独立设计 skew、hot group、重分区、调度与失败处理；它解决分布式容量，不能用“Velox 支持 exchange”代替 Milvus 的跨节点协议。

## 18. 实施顺序与交付

下表保留原 PoC 的实验编号和能力门槛。后续跨层改造按第 4.2 节推进，先完成 P3 的 worker 部分，再按边接入 P4 的状态传输，最后验证 P3 的全局计算覆盖。

| 阶段 | 实施内容 | 退出条件 |
| --- | --- | --- |
| P0 | 可构建隔离基线、依赖兼容 smoke、固定版本和 A 基线 | 小型 native / Velox 程序同进程运行，Go/core/library 一致 |
| P1 | C ABI / Task、类型转换、规范化状态、count/min/max，再补 sum/avg 语义 | 小数据与随机层级归并差分通过，所有接口能取消 / 释放 |
| P2 | segment backend B、分批投影；保留 Go merge | Q1–Q5 oracle 与完整 HTTP A/B/A，实际 stage 覆盖正确 |
| P3 | worker / Delegator / Proxy 归并及 Q2 fold，实验 C0 | 多 worker / shard 反例和 C0 全链路计时 |
| P4 | offsets 游标、分批输出、状态流、背压与完整性 | 输入 / 队列工作集可计费，不再保留全量响应切片 |
| P5 | 各分组阶段 spill / restore、磁盘配额、异常清理，实验 C1 | 强制 spill 和故障矩阵通过，限制与未验证项完整列出 |
| P6 | 并发和拓扑矩阵、归因、是否继续投入 | 代码、脚本、原始样本、配置 / hashes、oracle、报告齐备 |

P1–P3 不以“支持全链路有界内存”交付。P4–P5 也不能跳过前面正确性以快速获得一个 spill 演示。每阶段保留 native 控制组和回滚开关，发现依赖或语义阻塞时报告具体范围。

预期验证命令沿用仓库要求；新增 Velox native target 和 runner 参数在实现后补充，不把尚不存在的命令当成现成工具：

```bash
go test -tags dynamic,test -gcflags="all=-N -l" -count=1 \
  ./internal/sqlparser ./internal/sqlquery ./internal/agg ./internal/util/queryutil

go test -tags dynamic,test -gcflags="all=-N -l" -count=1 \
  ./internal/querynodev2/segments ./internal/proxy/dql

cmake --build cmake_build --target sql_projection_tests -j 4
cmake_build/unittest/sql_projection_tests

# 启动匹配构建的 Milvus 后执行真实 SQL E2E。
go test -tags dynamic,test -gcflags="all=-N -l" -count=1 -v \
  ./tests/e2e -run '^TestSqlQuery$' -milvus-addr localhost:19530 -timeout 10m
```

以上是后续实现的验证入口，本次文档整理没有运行它们。实现若改变 merr wire projection、oldCode 或既有 metric label，必须补跑 merr guard tests 和完整 `make test-go`。

## 19. 备选方案与取舍

| 方案 | 判断 |
| --- | --- |
| 继续优化现有 native / Go reducer | 构建成本最低，可作为控制组；若 Velox 转换和集成成本更大，应保留这一选择 |
| 只替换 segment hash agg | 必须测量的 B 组，但无法单独覆盖多层归并成本 |
| 直接使用 Velox HashAggregation 内部类 | 不采用；会暴露内部生命周期、pool、driver 和 reclaim 依赖 |
| 全链路使用 Velox opaque intermediate state | 后续可评估；v1 采用可解释、可验证的规范化状态列 |
| 让 Velox 直接扫描存储文件 | 不采用；需重复实现 Milvus 的快照、删除、growing/sealed 与 JSON 读取语义 |
| 第一版建立独立聚合服务 / shuffle | 改动面大，难以归因；在 v1 容量证据之后设计 |
| 用近似 DISTINCT 替代 Q2 | 不采用；改变查询语义，无法作为本实验的等价性能对照 |

## 20. 未决项、验证状态与参考

截至 2026-12-15，实验工作树 `poc/velox-aggregation` 已验证部分单机路径。段内双键计数实验使用 JSONBench 前 100 万行、5 个 sealed segment 和单客户端暖查询。对照与候选只改变适配库，Q2 HTTP 中位数从 201.24 ms 降至 168.36 ms，Q1 从 10.22 ms 升至 10.73 ms。实验记录位于该工作树的 `docs/benchmark-results/20261215-velox-pair/report.md`。这组结果不能量化跨 segment 下沉、跨节点状态页或统一 Velox 归并的收益。

下一步需验证统一源码构建、类型与溢出语义、原生批次交接、跨节点协议兼容性、Proxy 运行时预算和故障恢复。多机、全链路有界内存和 spill 仍待验证。按 G1–G4 分别标注实际运行、手工追踪和未验证项。

仓库参考：

- [当前 SQL Query 设计](20261104-sql-query.md)、[SQL 实现说明](../../sql-query-implementation.zh.md)。
- [JSONBench 工作负载与历史实验](../../jsonbench-e2e-design.md)、P16 最终测量记录（主工作区 `docs/benchmark-results/20261124-jsonbench-final.txt`）。
- [storage path contract](../../agent_guides/storage/path_contract.md)、[观测入口](../../agent_guides/observability/README.md)。
- [错误处理指南](../../dev/error_handling_guide.md)、[错误处理 casebook](../../dev/error_handling_casebook.md)。

Velox 参考：

- [固定源码版本](https://github.com/velox-foundation/velox/tree/04ea9d3f418c7736f227e3aa029ebc40f042b654)。
- [Task 接口](https://github.com/velox-foundation/velox/blob/04ea9d3f418c7736f227e3aa029ebc40f042b654/velox/exec/Task.h)、[HashAggregation 实现](https://github.com/velox-foundation/velox/blob/04ea9d3f418c7736f227e3aa029ebc40f042b654/velox/exec/HashAggregation.cpp)。

官网文档可能随 upstream 更新；后续实现以实验 manifest 中锁定的源码和实际执行结果为准。
