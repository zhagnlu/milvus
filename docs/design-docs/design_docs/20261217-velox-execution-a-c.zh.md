# Milvus × Velox 执行链路设计与实施计划

2026-12-17 · Milvus 基线 `e361b9e954` · 设计草案，待选型

当前工作树的实现进度见[分支详设](20261217-velox-c.zh.md)和[功能覆盖矩阵](20261217-velox-coverage.zh.md)。

## 1. 下一步先做什么

建议先用**同一个 Sealed Segment、同一份快照、同一个可空整数谓词**做两条可独立运行的路径。A 验证在现有检索链路中替换表达式求值的成本，C 验证由 Velox 调度整段计算的可行性。两者都以现有 Native 路径为正确性基准。

- **A1 先打通真实请求。** 在 `PhyFilterBitsNode` 中执行 `int_field > 100`，把排除位图交还给现有 MVCC 和后续算子。逐位比较后，再用固定候选流检验迭代过滤。
- **C1 先做独立的 Velox Task。** 由 TableScan 通过 MilvusConnector 读取 Raw 和 Vortex，输出原始段行号与可空整数。第一轮逐行核对顺序、值和 NULL。C2 再把可见性、谓词和结果适配接入真实 Query。
- **第一个共同验收点是带过滤的 COUNT(*)。** 同时核对可见行号和计数。只比较总数会漏掉选错行但数量相同的问题。之后用 ANN 前置和迭代过滤决定 C 能否承担完整检索。

原方案 B 的纯 SQL Connector 实验纳入 C1–C3。原 A 文档中的 P2 对应这里的 A1–A2。本文的 A、C 编号按执行路径划分，与 Reader 文档中的 P1.1 等读取层阶段分开。

| 决策项 | A · Milvus 驱动 | C · Velox 驱动 |
|---|---|---|
| 谁推进批次 | 现有 Milvus Task 和 Driver | 支持的段内计划由 Velox Task 和 Driver 推进 |
| 首个接入位置 | FilterBitsNode 的求值分支 | 独立 TableScan 验证后，在 Retrieve 计划执行前分流 |
| 算子间数据 | Milvus 位图、候选偏移、原生列，局部转 RowVector | 主要传递 Velox RowVector，保留行号和检索元数据 |
| 索引、MVCC、ANN | 直接复用原生算子 | 复用 Milvus 语义及 Knowhere，通过数据源或定制算子调用 |
| 主要风险 | 重复读取、格式转换、原生与 Velox 表达式语义差异 | 快照生命周期、调度与内存、跨批状态、检索场景完整性 |
| 退出方式 | 未开始执行时按表达式或算子退回原生 | 计划准备阶段按完整片段退回原生 |

两条路径均保留 Proxy、分布式调度、Load、存储布局、RPC、跨段归并与最终分页。C 的“统一”限于选中的段内执行计划。首版不改持久化格式，不让 Connector 绕过 Segment 直接访问物理文件。

## 2. 可复用的基础与当前证据

[Reader 设计与验证记录](20261217-milvus-segment-reader.zh.md) 已覆盖以下接口。下文源码路径均相对 `internal/core/`，标为“拟新增”的文件尚未实现。

| 当前代码 | 可复用能力 | 使用限制 |
|---|---|---|
| [SnapshotReader.h](../../../internal/core/src/segcore/SnapshotReader.h) | 从请求快照按字段绑定列，缺列、前缀覆盖不足可拒绝绑定 | 调用者持有读租约、快照、列和 OpContext，Reader 借用列引用 |
| [MilvusSegmentReader](../../../internal/core/src/mmap/MilvusSegmentReader.h) | Scan 对齐跨 Cell 的多列批次，Take 保留偏移顺序和重复项 | Scan 视图只活到回调结束；Take 的 owner 随批次持有。当前按列读 |
| [VeloxVectorAdapter](../../../internal/core/velox/VeloxVectorAdapter.cpp) | 原生标量和基础 Arrow 列转 RowVector | 原生列复制，Arrow 先归一化。原生列名为 c0、c1 等，Arrow 保留字段名，计划需统一映射 |

独立测试程序中 14 项用例连续三轮通过，Reader 的 6 项用例另经 ASan 和 UBSan 验证。Raw 到 ExprSet 只验证了模拟快照上的字段投影，Vortex 验证了本地文件 Scan 和 Take。构建复用了部分已有动态库。完整 master 构建、真实请求上的布尔谓词、Connector、ANN、性能和零拷贝仍待验证。可选构建开关 `MILVUS_TEST_VELOX_READER` 只控制测试。

### 两条路径共用的约定

1. **行号。** 连续输入用绝对起点和批长。过滤或重排后显式保留段内偏移，跨段还需 Segment 标识。迭代候选另带查询编号、候选位置和距离。位图不能表达重复次数或原始候选顺序。
2. **可见性。** 区分物理行数、请求 active_count 和最终可见行数。只读合法请求范围。TTL、删除、时间戳、权限和命名空间条件逐项确认由哪一层执行。不能证明等价的计划在执行前回到 Native。
3. **类型与 NULL。** 以 FieldId 和类型绑定输入通道。复合表达式内部保留三值逻辑，只在最终过滤边界接收有效的 TRUE。字典、常量和扁平输出都要能解码。未求值行不得被选回。
4. **资源与错误。** 预算同时计入缓存 pin、Arrow 临时缓冲区、Velox 池及结果物化。请求取消要传入读取与执行，释放顺序为停止生产、等待在途工作、释放向量和游标、释放池和快照。执行失败保留原错误类别，禁止推进迭代器或更新聚合状态后重放。
5. **构建隔离。** 建议在 `velox/` 建立可选编译目标，Milvus 侧通过不透明句柄调用。避免把 Velox 的 SIMD 编译选项和头文件扩散到 Segcore。先核对本地单体库是否编入所需算子、聚合和比较函数，并在测试进程验证注册。旧 PoC 的 SQL 和聚合实现需要逐项移植。

## 3. 方案 A · 在 Milvus 算子内调用 Velox

```text
Milvus Driver
  ├─ 前置过滤  FilterBitsNode → 排除位图 → MvccNode → Query 或 VectorSearchNode
  │                 └─ Scan → RowVector → Velox ExprSet
  ├─ 迭代过滤  MVCC → ANN 迭代器 → IterativeFilterNode → 补足 K 或耗尽
  │                                   └─ Take → ExprSet → 通过的候选位置
  └─ 标量投影  选中偏移 → 按需读取 → 投影或聚合 → 现有结果协议
```

### A1 · 先接入前置过滤

**落点。** [FilterBitsNode.cpp](../../../internal/core/src/exec/operator/FilterBitsNode.cpp) 的构造阶段和 `GetOutput()`。拟新增 `velox/ExpressionEvaluator.{h,cpp}` 和 `velox/ExpressionTranslator.{h,cpp}`。名称区分 Milvus 自有 ExprSet 与 Velox ExprSet。

1. 构造时识别完整谓词、类型、索引路径与快照能力。先支持可空 INT32/INT64 与同类型常量比较。能使用原生索引的请求先保留原路径。保留原有缓存命中逻辑，并让测试能证明发生了真实求值。
2. 每个执行实例准备一次表达式、字段映射和内存池。缓存未命中时只 Scan 谓词需要的列，按批调用 Velox。按批次绝对起点写回结果和有效性，复用 `ConvertPredicateToFilteredBitset` 一次，避免二次取反。
3. 排除位满足 `excluded = !(valid && value)`。FALSE 与 NULL 都排除。输出长度必须等于 active_count。保留 TTL 注入、缓存资格、统计和后续 MvccNode。Compare 模式避免新结果写入原生对照缓存。
4. 验收可空整数、无行、全真、全假、全 NULL、非字对齐尾批、跨 Cell、取消与错误。先逐位核对 MVCC 之前的排除结果，再比较可见偏移和最终 COUNT。随后扩展 AND、OR、NOT 与空值判断。仅在缺失值、短路及错误顺序等价时拆分 AND。

### A2 · 闭合迭代过滤

在 [IterativeFilterNode.cpp](../../../internal/core/src/exec/operator/IterativeFilterNode.cpp) 保留原 ANN 迭代器、每个查询的游标、距离和补取循环。对候选偏移执行 Take，用表达式输出的**批内位置**回到原候选。无偏移求值能力时继续选择原有整段位图路径。

例如偏移 `[7,2,7,9]` 对应谓词 `[TRUE,NULL,TRUE,FALSE]`，应返回位置 0 和 2，各自带回距离。固定候选流验证多查询、全部拒绝、重复、乱序、不足 K 和耗尽，再比较真实 ANN 的 ID、距离、排序与召回。

### A3–A5 · 投影、聚合与启用

| 阶段 | 改动位置和设计 | 完成条件 |
|---|---|---|
| A3 投影 | [ProjectNode.cpp](../../../internal/core/src/exec/operator/ProjectNode.cpp) 先处理聚合及 ORDER BY 的标量列。普通 Query 再查 [SegmentInterface.cpp](../../../internal/core/src/segcore/SegmentInterface.cpp) 的 FillTargetEntry，保留延迟字段与系统列 | 逐列核对顺序、值、NULL、隐藏列、PK、空输出及输出大小限制。低选择率 Take 与连续读取的切换点由实测确定 |
| A4 聚合 | 对照原生 AggregationNode，评估移植 SegmentAggregation、Pipeline、StatePage。先做 COUNT、SUM、MIN、MAX，再做 AVG 的 sum/count 合并 | 核对空输入、溢出、跨段归并、精确 DISTINCT 和最终排序分页。未支持语义仍用原生 |
| A5 启用 | 过滤、迭代、投影、聚合分别控制，默认关闭。先运行只读对照，再按场景启用 | 确认无结果分歧、缓存污染、资源泄漏及不可接受的性能退化 |

## 4. 方案 C · 用 Velox Task 执行段内计划

**推荐的分流位置。** 在 [ExecPlanNodeVisitor.cpp](../../../internal/core/src/query/ExecPlanNodeVisitor.cpp) 的 `visit(RetrievePlanNode&)` 中，等现有代码创建 QueryContext、捕获快照、设置 OpContext 后，在调用 `ExecuteTask` 前判断整个片段是否可执行。C1 仅使用独立测试入口。C2 先在 Retrieve 做分流，Search 等 C4、C5 的语义验收完成后再接入。

```text
QueryNode → Milvus 解析与路由 → Segment 请求上下文
                                ├─ 能力不足 → 原 Milvus ExecuteTask
                                └─ 计划可执行 → Velox TaskRunner
                                                   │
        MilvusSplit → TableScan → 可见性与过滤 → Project / Aggregate / TopN
                          ↑                                  │
           MilvusDataSource.next()                     MilvusResultSink
                          ↑                                  │
         快照 → Reader → Adapter                  原生结果与跨段归并
```

同一段内片段只由一套 Driver 推进。Milvus 保留请求路由、读租约、取消和结果协议。在 Milvus 算子内部为每批新建 Velox Task 会重复建计划和内存池，并增加线程互等风险。建议首版一段一个串行 Task，由调用线程拉取，验证后再试同一任务多 Split 和并行 Driver。

### C1 · Connector 与可恢复的批次读取

以下为拟新增的目录与接口，统一放在 `internal/core/velox/` 下。通用读取游标仍放在 `src/mmap/`，保持独立于 Velox。

| 文件或目录 | 责任与约束 |
|---|---|
| `connector/MilvusConnector` | 注册只读 Connector，通过 createDataSource 创建请求内数据源。首版关闭动态过滤及 Split 预加载 |
| `connector/MilvusHandles` | TableHandle 保存逻辑表、schema 版本与已接受的下推条件。ColumnHandle 绑定 FieldId、逻辑类型、输出名及隐藏行号。计划对象不保存裸指针 |
| `connector/MilvusSplit` | 标识 Segment、请求内快照标识和半开行范围。仅进程内使用。通过任务持有的上下文解析标识，校验快照代次和边界 |
| `connector/MilvusDataSource` | addSplit 绑定 Reader，next 产出拥有数据的 RowVector，记录行数、字节、读取时间和实际后端，cancel 停止读取 |
| `execution/MilvusTaskRunner` | 持有 Velox QueryCtx、内存池、任务及请求资源，投递 Split、拉取结果、处理取消与清理 |
| `plan/MilvusPlanBuilder` | 从已解析的 Milvus 计划转换支持的片段，复用 A 的类型、常量和谓词翻译，记录拒绝原因 |
| `execution/MilvusResultSink` | 将结果转为 Milvus 需要的位图、偏移或类型化列。保持现有 partial state、空结果 schema、limit 和 has_more_result 语义 |

**最先需要解决的是 Scan 与 next 的批次交接。** 现有 Scan 一次调用会持续回调到范围结束，回调返回后原生视图失效。Velox 每次 next 只拉取一批。直接保存回调中的指针会悬空，一次扫描整段再排队则会放大内存。

建议把 Reader 当前 Scan 内的多列游标、未消费切片、绝对位置和剩余行数提取到拟新增的 `SegmentBatchCursor` 实例中。保留原 Scan 接口，用循环调用同一实现。每次 `NextBatch(max_rows, visit)` 最多回调一次，在回调内完成转换，DataSource 只返回已取得所有权的 RowVector。跨 Cell 时允许短批，游标按实际读取量前进。

| DataSource 状态 | 处理 |
|---|---|
| 收到 Split | 校验上一 Split 已耗尽，校验快照和行范围，按输出通道绑定投影。空范围直接结束 |
| next(size, future) | 取请求大小、配置批长、剩余行数和 Velox 行数上限的最小值。输出名、顺序和类型必须匹配 TableScan 的 outputType |
| 当前批全部被过滤 | 继续推进或按接口返回空批，不能提前报告 Split 已耗尽 |
| 当前 Split 耗尽 | 释放游标，返回包裹空 RowVectorPtr 的 optional，允许下一次 addSplit |
| 异步等待读取 | 后续异步版返回 std::nullopt 并设置有效 future。首版采用同步拉取 |
| 取消或失败 | 通知底层 OpContext，停止产生新批，等待在途读取退出，向上保留错误与失败阶段 |

按本地 Velox 的 `connectors/Connector.h` 与 `exec/Task.h`，串行非 barrier 模式先调用 addSplit、noMoreSplits，再循环 Task::next。不要混淆 DataSource 的 Split 结束和 Task 的整体结束。当前请求的 OpContext 位于调用栈上，异步任务不得越过其生命周期。

**C1 的四个验收用例**

1. 单段读取 `(__segment_offset, int_field)`，Raw、Vortex 分别与原生 Scan 比较。记录实际后端，防止 Vortex 回退后被误计为通过。
2. 同一段拆成不等长 Split，覆盖空范围、非零起点、跨 Cell、短尾批、列重排和可空字符串。按段内偏移证明无漏读和重复。
3. COUNT(*) 没有业务投影列时，首版请求隐藏偏移列；当前 Reader 不接受空投影。独立扫描只核对物理行数，真实可见计数在 C2 验收。
4. 注入读取失败、取消、内存不足和提前停止。检查快照、pin、游标和池的释放，确保在换 Split 或 Task 退出后没有悬空视图。

### C2–C3 · 接入真实 Query 和 SQL 计算

**C2 可见性与过滤。** 首版可由 Milvus 先准备请求可见性位图，交给段内计划按原始偏移筛选。必须明确该位图是否已含 TTL 和删除标记。对需要遵守原谓词执行顺序的计划，保持原顺序或在执行前拒绝。首批仅启用无索引、无副作用的整数比较。先关闭谓词下推，用 Velox FilterProject 求值。后续把谓词逐项划为索引已处理、数据源已处理、Velox 剩余求值，避免漏算和重复计算。

首个真实请求沿用 A1 的过滤计数。随后验证只返回偏移的普通 Query，交回原有结果补取路径。当前 `setupRetrieveResult` 消费 Milvus RowVector，不能直接传入 Velox RowVector。结果若跨多个批次，按原有限额和结果类型合并，保留空结果 schema 与分页标志。

**C3 投影与聚合。** 比较两条读取策略。高选择率可连续读并过滤，低选择率可先读谓词和偏移，再经 MilvusLookup 批量 Take。普通 TableScan 若已经读取全部输出列，就没有实现延迟物化。先用实际读字节和复制量确定切换条件。随后接入 HashAggregation、TopN 和 ORDER BY，确认聚合中间态能被现有 reducer 消费。Q1–Q5 逐项检查结果类型、精确 DISTINCT、NULL、并列排序和全局分页。

### C4–C6 · 保持检索语义

以下节点建议放在 `velox/operators/`，通过 Velox 的 PlanNodeTranslator 注册自定义物理算子。向量索引仍由 Milvus 和 Knowhere 操作。

| 阶段 | 数据流及关键状态 | 验收 |
|---|---|---|
| C4 ANN 前置过滤 | Scan 保留绝对偏移 → 过滤 → 按段汇总排除位图 → 合并可见性 → MilvusVectorSearch → Lookup。每段初始全排除，仅放行确认通过的行。所有 Split 完成后每段执行一次 ANN | 对比完整位图、命中 ID、距离和顺序。覆盖全拒绝、空段、删除和 TTL。禁止先取固定 K 再过滤 |
| C5 迭代过滤 | 有状态的 MilvusIterativeFilter 内部维护每个查询的 ANN 游标、候选位置、距离、通过数量与剩余候选。循环 Take 和 ExprSet，达到 K 或耗尽才结束 | 固定候选流逐项对比通过位置、补取次数、实际结果数及取消。再用真实 ANN 验证。不能靠普通无状态 Filter 丢行后停止 |
| C6 元素及组合场景 | 保留文档偏移与元素偏移的映射、分组搜索、Hybrid 多路候选和融合、SearchIterator V2 续页语义。Growing 单独评估 | 核对元素位置、去重、页间不漏不重、更新可见性和召回。未验证的整类请求继续走原路径 |

**C7 并行化与性能。** 按请求统筹 Milvus 线程、Velox Driver 和存储并发度。先限制每段并发与在途批数，再测试多 Split、异步读取、字典及 LazyVector。多 Driver 必须先证明位图合并、段完成信号、取消传播和内存峰值可控。借用缓冲区需要证明对齐、padding、不可变性及最后一个消费者释放前的生命周期。

## 5. 实施顺序和选型门槛

| 顺序 | 任务与交付物 | 允许进入下一步的证据 |
|---|---|---|
| 0 | 在一致依赖下构建原生测试和 Velox 可选目标。固定数据、索引、时间戳、快照与候选流。加入路径、回退原因和读取后端记录 | Native 结果可复现，测试能区分真正执行、缓存命中与回退 |
| 1 | A1 整数比较和位图；C1 游标、Connector、串行 Task | A 对齐原生排除位图，C 对齐物理行流，两个后端均有证据 |
| 2 | A2 固定候选迭代；C2 真实过滤计数与结果适配 | Native、A、C 可见偏移及 COUNT 完全一致，A 的迭代行为与原生一致 |
| 3 | A3–A4 与 C3 的投影、聚合和排序 | 同一数据下比对 Q1–Q5，单列、多列、无过滤及稀疏命中分别留档 |
| 4 | C4–C6 对照 A 和 Native 的检索行为 | 前置、迭代、元素级与组合检索场景通过，缺口有明确路由规则 |
| 5 | A5 与 C7 的性能及上线评估 | 先按场景验收语义，再以同机构建、冷热分离、交错运行的数据选型 |

### 建议的运行控制

拟提供 Native、A、C、Compare 四种测试选择，默认 Native。Compare 仅用于可控的只读测试，分别创建独立执行状态，共享一致输入。不得复用已消费的迭代器，也不让对照路径写入公共缓存。每次记录请求路径、谓词与索引决策、Split 和批次数、读取行数与字节、复制字节、表达式耗时、等待时间、候选数和回退原因。执行中的真实错误要返回调用方。

### 如何决定是否继续扩大 C 的范围

- **先看正确性。** 检索覆盖与结果一致是前提。纯 SQL 通过，只能支持在已验证的 SQL 子集启用 C。原生索引更合适或语义未覆盖时保留 A 或 Native。
- **再看代价。** 在同一构建和相同请求条件下比较 P50、P95、CPU、内存峰值、实际存储读取和复制量。分开报告冷读、暖读和不同选择率。首轮不跑 QPS，原 PoC 数据不作为新路径的收益证明。
- **最后决定范围。** 若 C 的统一调度带来稳定收益且检索能力完整，再扩大 C。若只在聚合受益，按计划类型分流。若调度或物化成本抵消收益，保留 A，并依据分段耗时继续优化。当前尚无足够证据指定最终默认引擎。
