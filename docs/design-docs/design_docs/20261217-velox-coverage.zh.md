# Milvus 读取功能覆盖与回归契约

基线 `e361b9e954`，2026-12-17。范围是当前 Query、Search 及结果处理链路。写入、建索引、Load、持久化、权限入口和 RPC 保持原实现。已有 SQL 聚合 PoC 在另一个工作树，不能把它的能力计入本基线。

**现状**　两个分支都没有开启生产分流。以下是设计目标和待跑的验收用例。保留 Native 表示用户功能有原路径承接，不能据此宣称新引擎已经通过该场景。只有通过指定路径且观测到实际执行的用例才算迁移完成。

## 1. 如何判定覆盖

每个请求在执行前记录请求类型、数据来源、可见性条件、索引资格、所有算子和表达式、输入输出类型、候选模式、预算及结果协议。逐项判断后再选择执行路径。A 按可等价替换的完整求值单元选择，C 按整个段内计划选择。碰到新节点、未知枚举、新类型、缺失快照或不能完整解释的选项时，原生入口继续接收原始请求并完成自己的校验。不能静默删除未知字段，也不能把原本非法的请求变成成功。

每项至少保留三种运行记录。第一种是强制 Native 的参考结果。第二种是声明支持时强制命中新路径，发生回退则测试失败。第三种是明确不支持的组合，断言执行前回退及原因、无多读和无副作用。执行已开始后，读取异常、取消、超时、超预算和计算错误原样沿调用栈返回，不得借回退吞掉错误。

## 2. 现有功能分工和验收矩阵

| ID 与场景 | A 的处理 | C 的处理 | 验收依据 |
|---|---|---|---|
| Q01 无谓词、旧 predicates、按主键查、limit、空段 | 保留 Native 选行与结果回填 | C2 支持的 Retrieve 输出偏移，兼容分支先原生 | PK、偏移顺序、has_more_result、空 schema、total_data_cnt |
| Q02 COUNT(*)、COUNT(field)、可空过滤 | A1 仅替换谓词 | C2 显式应用可见性再计数 | 逐行比较有效位、排除位、可见 ID，空输入计数为零 |
| Q03 输出列、动态字段、系统列、向量、二次按偏移回填 | A3 保留 FillTargetEntry 的特殊分支 | C2 先交回 Milvus 做回填，C3 才接 Lookup | 列序、隐藏列、PK、缺省值、NULL、类型和结果字节上限 |
| Q04 ORDER BY、TopN、分页、延迟补列 | A3 沿用 QueryOrderByNode | C3 只在支持排序语义时下推 | 多键升降序、nulls_first、同键并列、offset+limit、跨段归并 |
| Q05 QueryIterator、SearchIterator V2 | 沿用原生续页逻辑 | C6 前整计划原生 | 数字及字符串 PK、元素游标、页边界、上页末值、空页和终止条件 |
| Q06 GROUP BY 与普通聚合 | A4 保留原合并协议 | C3 仅接入能导出等价状态的组合 | 多键、全空组、无组空输入、COUNT/SUM/MIN/MAX/AVG、溢出与跨段结果 |
| Q07 方差、标准差、百分位、精确去重 | 保留原生多阶段实现 | 实现状态转换前原生 | count/mean/m2、percentile 桶边界和二次收集、去重范围。PoC 扩展另测 |
| Q08 抽样、grep 候选预算、calc_distance、函数链 | 保留原生入口和相对顺序 | 首期整计划原生 | 固定随机源或验证抽样约束，候选字节上限、距离列名、阶段执行一次 |
| E01 数字比较、区间、IN、列间比较、算术、逻辑、空值 | A1 先做 INT32 大于常量，逐类放开 | C2 仅翻译白名单表达式 | 最小值、最大值、溢出、除零、浮点 NaN、三值真值表及短路错误顺序 |
| E02 字符串、LIKE、正则、全文、短语、模糊匹配 | 优先现有索引和求值器 | 无等价语义时整计划原生 | 空串、转义、多字节、大小写、分词、索引与无索引结果 |
| E03 JSON、动态路径、shredding、JSON stats、ARRAY | 保留投影缺失回读和原生索引 | C3 后按类型与路径单独放开 | 缺失、显式 NULL、空数组、越界、uint64、strict_cast、异构值 |
| E04 GIS、时间戳及时区、Call、模板、布隆与 Roaring 过滤 | 完整子树原生，保持缓存资格 | 未支持整计划原生 | 时区与夏令时、几何边界、参数绑定、过滤 blob 互不污染 |
| V01 Sealed、Growing、索引独占、缺列、默认列、仅后缀数据 | 仅满足快照前缀的 Sealed 启用 | C1 同限制，Growing 与无快照原生 | 相同读时间戳、schema 版本、并发发布和释放，禁止从实时状态补错列 |
| V02 删除、集合 TTL、实体 TTL、租户与权限约束 | 保留注入位置及 MvccNode | C2 逐项证明归属，无法识别则原生 | TTL 临界值、更新删除、全不可见、权限拒绝、空谓词也不能绕过限制 |
| V03 索引、缓存、两阶段检索、特征统计 | 保留原生索引优先、缓存键和代次 | C2 首期拒绝依赖特殊缓存或索引语义的计划 | 冷暖缓存、失效、缓存击穿、实际使用的索引与 feature bits，Compare 隔离 |
| V04 Raw、代理列、Vortex、Arrow、冷热读取 | 复用 Reader 和原有存储选择 | C1 逐 Split 绑定同一请求快照 | 真实后端、跨 Cell、不齐边界、空投影、乱序重复、非对齐位图、驱逐后持有 |
| S01 无过滤及前置 ANN、范围搜索 | A1 输出整段位图，Knowhere 原路径 | C4 段级汇总后一次发起检索 | nq、metric、范围边界、TopK、ID、距离、并列、空结果和补齐位置 |
| S02 迭代过滤 | A2 只替换候选求值 | C5 持有迭代器与剩余候选 | 固定候选流，逐查询记录消费位置、通过位置、补取次数、拒绝到底及不足 K |
| S03 元素级前置与迭代、视频按帧和多元素 | 复用元素映射，未支持原生 | C6 保留文档和元素双重行号 | 空元素、同文档多命中、重复映射、文档 TTL、元素偏移、去重与补列 |
| S04 分组检索、混合检索、重打分、融合 | 保留各路检索与重排 | C6 保留原生融合边界，复杂组合先原生 | 单键多键、group_size、strict/max_group_size、各路分数、BM25、boost、refine、排序 |
| S05 向量类型及索引 | 统一委托原向量执行器 | C4–C6 调用同一 Knowhere 能力 | 对基线允许的向量类型与 metric 配对逐项回归，非法组合保留错误 |
| R01 取消、超时、内存、磁盘 I/O、提前终止 | 停止当前求值，释放临时批次 | 通知 Task 和读取，等待在途工作退出 | 在首批、跨批、提交前及部分输出后注入失败，比较错误类别和释放计数 |
| R02 结果归并、跨段并发与接入控制 | 保留现有 reducer 和上下文 | C3 导出原协议，C7 才增加并发 | 不重放、不漏行、不重复计数、预算生效，开关关闭后仅走 Native |

## 3. 源码清单检查

下表由当前 Driver 与计划协议人工分组。每次升级基线，在仓库根目录运行 `python3 scripts/check_velox_coverage.py`。检查只证明名称已登记，无法证明运行语义。新增字段、组合或枚举值要更新验收用例，禁止只补名字。ID 对应上表。

| 来源 | 验收项 | 已登记名称 |
|---|---|---|
| Driver | E01 V02 S01 S02 | FilterBitsNode IterativeFilterNode MvccNode VectorSearchNode |
| Driver | Q03 Q04 Q06 Q08 | AggregationNode ProjectNode OrderByNode RandomSampleNode |
| Driver | S03 S04 | ElementFilterBitsNode IterativeElementFilterNode SearchGroupByNode RescoresNode |
| Expr | E01 | term_expr unary_expr binary_expr compare_expr unary_range_expr binary_range_expr binary_arith_op_eval_range_expr binary_arith_expr value_expr column_expr always_true_expr null_expr |
| Expr | E02 E03 E04 | exists_expr json_contains_expr call_expr gisfunction_filter_expr timestamptz_arith_compare_expr match_expr bloom_filter_expr roaring_filter_expr is_template |
| Expr | Q08 S03 | random_sample_expr element_filter_expr |
| OpType | E01 | Invalid GreaterThan GreaterEqual LessThan LessEqual Equal NotEqual Range In NotIn |
| OpType | E02 | PrefixMatch PostfixMatch Match TextMatch PhraseMatch InnerMatch RegexMatch TextMatchFuzzy |
| VectorType | S05 | BinaryVector FloatVector Float16Vector BFloat16Vector SparseFloatVector Int8Vector EmbListFloatVector EmbListFloat16Vector EmbListBFloat16Vector EmbListInt8Vector EmbListBinaryVector |
| AggregateOp | Q06 Q07 | sum count avg min max m2 mean percentile |
| PlanNode | Q01 Q03 Q08 S01 S04 V02 V03 | vector_anns predicates query output_field_ids dynamic_fields scorers plan_options score_option namespace querynode_function_chains |
| QueryPlanNode | Q01 Q02 Q04 Q05 Q06 Q08 | predicates is_count limit group_by_field_ids aggregates order_by_fields query_iterator_cursor calc_distance |
| QueryInfo | S01 S02 S04 V03 | topk metric_type search_params round_decimal group_by_field_id materialized_view_involved group_size strict_group_size bm25_avgdl query_field_id hints search_topk_ratio refine_topk_ratio group_by_field_ids max_group_size |
| QueryInfo | E03 Q05 | search_iterator_v2_info json_path json_type strict_cast |
| PlanOption | V03 | expr_use_json_stats collect_feature_bits |

## 4. 验收数据与升级顺序

- 固定基线版本、schema、快照、时间戳、请求参数、分段边界、索引和查询向量。先用可重放候选验证确定性，再用真实 ANN 测召回。浮点容差按现有算子契约确定。没有顺序承诺时比较带重复次数的结果集合，有顺序承诺时逐位置比对。
- 每轮至少包含 Raw 与 Vortex 两种实际后端、空段与多段、无命中与全命中、可空列以及非字节对齐尾批。专门构造仅一条路径支持的组合，验证回退发生在任何不可逆计算前。对无固定种子的抽样不用逐行相同作为唯一标准。
- 优先复用 FilterBitsNodeTest、EntityTTLTest、ExprCacheTest、ExprJsonIndexTest、SegmentSealedRetrieveTest、RetrieveCandidatesTest 和 SegmentRetrieveOutputFieldsTest 的模式。再用真实 QueryNode/Proxy 请求覆盖协议、归并和分页。独立测试不替代完整构建及真实请求。
- 运行记录最少包含用例 ID、期望路径、实际路径、回退原因、快照版本、输入行数、可见行号或候选位置、输出摘要、错误码及清理结果。原生承接、新路径通过、尚未验证分列汇报。性能单独用同构建交错比较 P50、P95、CPU、内存峰值、读取与复制字节，首轮不做 QPS。
