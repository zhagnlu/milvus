# JSONBench Q2 独立算子重放（2026-12-13）

Velox 局部聚合与归并值得继续验证。当前二进制组合未通过同进程兼容性门槛。没有启动 Milvus、测 HTTP 或验证生产环境收益。

## 输入与环境

P16 的 first-million.ndjson，SHA256 7beb29f6c036fe784754ff34d68d1f216c6cc89de12155da06f725bdf5c8536e。Python 按 Q2 条件提取 954611 行，event 和 did 均非 NULL。局部实验使用单个完整输入批次。归并实验按原始文件行序等分四段，每段 25 万行，独立计数后分别产生 90714、89626、90550、91484 个状态。合计 362374 个状态，重叠键归并后为 271874 组。四段为模拟分布。两个实验输入规模不同，不能相加预测延迟。

单机 AMD EPYC 7H12，taskset CPU 6，GOMAXPROCS=1，Velox 单 driver。C++ 使用 95607764c3 的头文件、现有 CMake 配置与 P16 加载的 core（SHA256 见 runtime.sha256），Go 使用 5ce8a50129 的 internal/agg，组数上限 100 万。工作区 rebase 有未解冲突，未做统一版本重建。PyVelox 0.2.0、PyArrow 19.0.1、NumPy 1.26.4，未验证设计指定的 Velox 源码版本。第一轮 C++ 编译与其他部分采样有重叠，第二轮反序。每轮各 2 次预热和 10 次正式测量，Go 首次预热含配置初始化和本机 etcd 连接超时。转换实验在两轮算子测完后独立运行。

## 时间（毫秒）

| 实验 | 第 1 轮中位数 | 第 2 轮中位数 | 合并中位数 |
|---|---:|---:|---:|
| Milvus GroupingSet COUNT |337.024|338.032|337.369|
| Velox SINGLE COUNT |199.766|197.998|198.795|
| Go GroupAggReducer.Merge |275.078|279.834|277.750|
| Velox SINGLE SUM(n) |107.961|108.069|108.069|

计时从准备好的列或已解码状态开始。Velox 包含计划构造和 LocalRunner 输出，Go 包含 Merge，C++ 包含建表、输出和分组对象析构。对象释放、分配器和 GC 时机不同。Go 样本范围 166.52–320.82 ms。逐次明细见 samples，原始列依次为序号、执行、Arrow 导入、Arrow 逐列导出并拼接。负序号为预热。Velox 局部含 Arrow 两端为 210.253 ms，归并含 Arrow 为 116.816 ms。未测 Go FieldData 到 Arrow 的转换。

另以 Milvus ColumnVector 在独立进程测得输入打包到 Arrow 中位数 11.303 ms，排序后的参考状态从 Arrow 写回列为 31.080 ms，两项逐次合计中位数 42.654 ms。bridge 样本列为序号、打包、写回。只覆盖本数据的非空固定列，重复利用热数据，未测跨进程传输。不能把独立计时视作同进程接入实测。

## 校验与阻塞项

每次重放都在计时外校验全部键和计数，转换实验校验列往返。另用 Velox 两级 SINGLE 先按 (event,did) 求和，再按 event 求 SUM(n)、COUNT(did)，最终 13 组与历史 P16 Q2 响应一致，未测排序。详见 fold.log。Python 整个 StructArray 导出、13 行结果的 Arrow 读取均曾崩溃。大批次改逐列导出并复制，最终 13 行用 Vector.print_all 核验，不能认定 Arrow 生命周期已安全。

普通动态加载两种顺序均发生 folly::Timekeeper 单例重复注册并中止。dlmopen 隔离后单次往返结果通过，但退出崩溃，显式 dlclose 仍失败。失败样本未计入性能数字。下一步优先统一 Folly 等依赖并重建，再验证同进程加载、反复执行及销毁。通过后再做真实 HTTP A/B。未验证 Q1/Q3–Q5、分布式 RPC、空值、内存上界和 spill。
