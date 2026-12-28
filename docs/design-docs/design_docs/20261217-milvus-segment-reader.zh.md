# Milvus 多列 Segment Reader 与 Velox 接入

2026-12-17，基线 `e361b9e954`。P1.1 实验。Raw 和 Vortex 已验证，Raw 已在测试内接入 Velox 字段投影。线上查询路径保持原样。

后续执行链路见 [方案 A 与方案 C 的设计、代码落点及验收计划](20261217-velox-execution-a-c.zh.md)。

## 决策

在 Segment 快照和计算引擎之间增加多列读取层。Milvus 原生算子和 Velox 共享行选择、批次边界和所有权约定。Velox 类型留在适配器和计算层。先由 Milvus Driver 调用表达式，后续也可以让 Velox Driver 通过 MilvusConnector 消费同一接口。

```text
原生算子                            Velox 执行片段
   │                                    │
原生批次适配                       VeloxVectorAdapter
   └─────────────────┬──────────────────┘
             MilvusRecordBatch
         原生列视图或 Arrow RecordBatch
                     │
            MilvusSegmentReader
                     │
    当前逐列 ColumnInterface    未来原生多列读取
          ├─ Raw
          └─ Vortex
```

新基线的 [ColumnInterface](../../../internal/core/src/mmap/ColumnInterface.h) 提供查询接口。旧 PoC 所用的 ChunkedColumnInterface 已拆分，Reader 无需访问 ChunkStorage、物理文件或 GetChunk。Milvus 继续负责 Load、快照、可见性、索引、ANN 和候选补取。本次只涉及读路径，沿用现有存储布局和 RPC。

## 接口与所有权

[MilvusSegmentReader](../../../internal/core/src/mmap/MilvusSegmentReader.h) 的每个实例绑定同一快照中的一组投影列。调用方从 GetDataScanResources 取得列，持有快照、列引用和 OpContext，传入快照行数及每列的目标类型。输出顺序与投影一致。首版要求列覆盖快照前缀。只有索引、只保留后缀、类型不支持等场景应由计划层提前选用已有路径。

| 操作 | 输出 | 生命周期 |
|---|---|---|
| Scan(start, count, batch_size, visit) | 按绝对行号递增的稠密批次，每次最多 batch_size 行 | 同步借用，回调退出前消费。复制批次结构也不会延长底层视图寿命 |
| Take(offsets) | 与输入等长的稠密批次，含乱序和重复位置 | 逐列 GetOwn，批次保存每列 owner。Raw 可能物化，Vortex 可复用已解码结果 |
| MilvusRecordBatch::FromArrow | 保存共享的 Arrow RecordBatch，直接读取其行数 | 持有原对象，保留切片、字典和缓冲区。生产方必须保证 Arrow 缓冲区所有权完整 |

Scan 为每列打开数据游标。每轮取各列未消费行数的最小值，按同一偏移切分值和有效性视图。假设两列物理边界分别为 [0, 4, 6] 和 [0, 2, 6]，按 6 行请求会交付 [0, 2)、[2, 4)、[4, 6)。只有当前列已被用尽才调用下一次 Next。即使保留物理 pin，也不能让借用视图跨越 Next 或 Seek。需要异步持有时，适配器必须取得独立所有权或复制。

有效性沿用 ValidityView，空视图表示全有效，支持展开的 bool 和有位偏移的紧凑位图。数据扫描拒绝稀疏行号、跳过的载荷、提前结束和错位批次。空范围不调用 visitor。Take 先校验全部偏移，任一列失败即释放已取得的 owner。已交付的 Scan 批次不能因后续失败而重放，消费者需放弃失败的执行实例。

## 快照绑定和执行边界

[TryBindSegmentReader](../../../internal/core/src/segcore/SnapshotReader.h) 通过同一份 SegmentReadSnapshot 的 GetColumn 借用投影列。调用者持有请求读租约、快照和 OpContext。缺列、列未覆盖快照前缀、空投影或没有数据目标时返回空结果，调用者可在执行前选择原路径。后端抛出的异常不在这里吞掉。Reader 在打开和推进游标、交付批次、校验偏移及逐列 Take 时检查取消，保留 FollyCancel。阻塞中的 I/O 依赖后端响应取消。

[VeloxVectorAdapter](../../../internal/core/velox/VeloxVectorAdapter.cpp) 将原生批次复制为拥有数据的 RowVector，按投影顺序命名为 c0、c1 等。支持布尔、有符号 8/16/32/64 位整数、浮点和字符串。原生数字读取兼容未对齐的载荷，长字符串由 Velox 持有。Arrow 分支保留字段名，只接收对应的基础类型，先用 Concatenate 归一化切片，再经 Arrow C Data Interface 将所有权交给 Velox Bridge。字典、嵌套类型及 JSON 仍需在执行前选择其他路径。Velox 内存池必须比返回向量存活更久。

## 2026-12-17 验证记录

在独立测试程序中组合 14 项用例，连续三轮全部通过。另以 ASan 和 UBSan 运行 6 项 Reader 独立测试，全部通过。

| 范围 | 验证内容 |
|---|---|
| Reader 6 项 | 跨列批次对齐、NULL、乱序重复位置、Arrow 持有、越界、部分失败清理、错误码传播和取消 |
| Raw 和代理列 3 项 | 跨 Cell 读取，区分空串与 NULL，驱逐缓存后核对 Take 字符串 |
| Vortex 1 项 | 写入本地 .vx 文件，读取整数和字符串，核对 Scan 和乱序重复 Take |
| Velox 4 项 | 模拟快照绑定真实 Raw 列，验证缺列返回空结果，Scan 和 Take 经 RowVector 送入 ExprSet 做字段投影。另测输入被改写后的长串、带偏移位图、Arrow 切片、空批次及不支持的类型 |

独立程序使用本工作树的 Reader、列和测试源码，补编锁定的 milvus-common、milvus-storage 组件及 Rust 1.95.0 桥接库，复用了已有的 Milvus 核心动态库和部分依赖。旧 VortexTranslater 与新缓存接口混用曾在析构时崩溃，按锁定版本重编 Vortex 组件后通过。尚未全量构建 master 的 all_tests。未验证服务端查询、生产快照、性能和零拷贝。

## 复跑

在当前机器的 /root/velox-build/p11 中执行 bash linksuite 可用已有对象重新链接并跑三轮，bash sanlink 复跑 Reader 检查。修改源码后须先重新编译相应对象。独立程序的结果保存在 suite.log 和 sannew.run。

完整原生测试构建可尝试启用 MILVUS_TEST_VELOX_READER，指定 VELOX_INCLUDE_DIR、VELOX_XSIMD_INCLUDE_DIR 和 VELOX_LIBRARY，分别指向 Velox 源码根目录、匹配的 xsimd 头文件目录及启用执行引擎的单体动态库。该选项默认关闭。配置后在 all_tests 使用以下过滤条件。

```shell
--gtest_filter='*SegmentReader*:VeloxVectorAdapterTest.*:VortexColumnTest.ScanAndTake'
```

## 下一步

1. 在完整构建中验证新测试目标。接入请求读租约和真实 sealed 快照，确保缺列、类型不兼容时在执行前回退。
2. 对过滤列 Scan，再按选择率决定投影列 Take 或连续读。保留候选位置、距离、重复项及各查询游标。JSON Shredding 缺失位置按原有语义回读。
3. 在执行层验证取消传播、内存预算和释放。按实际复制量、CPU、内存和延迟评估借用定宽数据的条件。Storage 原生多列输出 Arrow 后需验证 schema、行数和投影顺序。
