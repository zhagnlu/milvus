# Velox 方案 C 跨设备上下文同步与接力指南

> **同步日期**：2026-12-28
> **分支**：`poc/velox-c`（基线提交 `e361b9e954`）
> **用途**：在另一台设备拉取本分支后，快速恢复架构拍板、代码全貌、历史基准数据与本地 Velox 构建环境。

---

## 1. 新设备恢复上下文：推荐阅读顺序

如果你在另一台设备新开 AI 会话或重新接手开发，按以下顺序阅读文档即可恢复完整上下文：

1. **架构总纲与最新阶段性存档（必读）**：
   - `docs/design-docs/design_docs/20261223-velox-c-architecture-discussion.zh.md`
   - 包含：2026-12-25 拍板的单引擎路线 A + 方式 1（统一 `TableScan` 执行期索引下推）定案、全执行模式覆盖评估、标量/向量执行路径、10 万行 `-O3` 同台实测对比、P0/P1 风险清单与下一步推进顺序（Next Actions）。
2. **方案 C 详细设计与代码进度**：
   - `docs/design-docs/design_docs/20261217-velox-c.zh.md`
3. **公共底座与对照背景**：
   - `docs/design-docs/design_docs/20261217-velox-execution-a-c.zh.md`（方案 A/C 共用设计边界）
   - `docs/design-docs/design_docs/20261217-milvus-segment-reader.zh.md`（L4 `MilvusSegmentReader` 游标与读取契约）
   - `docs/design-docs/design_docs/20261217-velox-coverage.zh.md`（功能覆盖矩阵，配套脚本 `scripts/check_velox_coverage.py`）
   - `docs/design-docs/design_docs/20261217-velox-a.zh.md`（方案 A 参考对照）
   - `docs/design-docs/design_docs/20261212-velox-aggregation-jsonbench-poc.zh.md`（早期 PoC 调研背景）
4. **引用的历史基准报告**：
   - `docs/benchmark-results/20261213-velox-p0/report.md`（`summary.txt`）
   - `docs/benchmark-results/20261214-velox-o3/report.md`
   - `docs/benchmark-results/20261216-velox-p1/report.md`

---

## 2. 本分支代码地图

### L4 · 段读取与向量适配层
- `internal/core/src/segcore/SnapshotReader.h`（目前仅支持 Sealed）
- `internal/core/src/mmap/MilvusSegmentReader.{h,cpp}` & `MilvusSegmentReaderTest.cpp`
- `internal/core/src/mmap/ColumnInterfaceTest.cpp` & `VortexColumnTest.cpp`
- `internal/core/velox/VeloxVectorAdapter.{h,cpp}` & `VeloxVectorAdapterTest.cpp`

### L2/L3 · Velox 段内执行平面（方式 1 + 单引擎路线 A 核心实现）
- `internal/core/velox/SegmentExecution.h`
- `internal/core/velox/MilvusConnector.{h,cpp}`（`kIndexOnlyBitmap` / `kBitmapSlices` / `kPushedDownRows` 三模式 + Scan 内联 AVX SIMD 快路径 + `ExprSet` 兜底）
- `internal/core/velox/ScalarIndexPushdown.cpp`
- `internal/core/velox/MilvusVectorSearchNode.{h,cpp}`（Blocking `VectorSearch` + 纯 W1 `MilvusSearchSourceNode`）
- `internal/core/velox/MilvusLookupNode.{h,cpp}`
- `internal/core/velox/MilvusMvccNode.{h,cpp}`
- `internal/core/velox/MilvusVeloxPlanTranslator.{h,cpp}`
- `internal/core/velox/MilvusTaskRunner.{h,cpp}`
- `internal/core/velox/VeloxExecutionBridge.{h,cpp}`
- `internal/core/src/query/ExecPlanNodeVisitor.cpp` & `internal/core/src/common/Types.h`

### 构建与测试
- `internal/core/src/CMakeLists.txt`（新增 `MILVUS_ENABLE_VELOX` 选项，独立编译 `milvus_velox` OBJECT 目标）
- `internal/core/unittest/CMakeLists.txt`（新增 `velox_integration_tests` 目标）
- `internal/core/velox/VeloxFilterVectorSearchTest.cpp`
- `internal/core/velox/VeloxRealSegmentIntegrationTest.cpp`
- `scripts/check_velox_coverage.py`

---

## 3. 外部 Velox 依赖与构建参考（源机器记录）

本分支不内置 Velox 源码；在新机器上编译 `MILVUS_ENABLE_VELOX=ON` 需要先准备共享库 `libvelox.so` 及头文件与 `xsimd` 头文件。

### 3.1 源机器 Velox 共享库构建参数参考
源机器使用与 Milvus 相同的 Conan 依赖（Boost / Folly / fmt，通过 `-DCMAKE_PREFIX_PATH=<milvus_cmake_build>/conan` 复用），并打开单库共享模式与 `-O3`：

```bash
cmake -G Ninja \
  -S <velox-src> -B <velox-build-out> \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="<milvus_cmake_build>/conan" \
  -DCMAKE_FIND_PACKAGE_PREFER_CONFIG=ON \
  -DTREAT_WARNINGS_AS_ERRORS=OFF \
  -DBoost_SOURCE=SYSTEM -Dfolly_SOURCE=SYSTEM -Dfmt_SOURCE=SYSTEM \
  -DVELOX_BUILD_SHARED=ON \
  -DVELOX_BUILD_TESTING=OFF \
  -DVELOX_BUILD_RUNNER=OFF \
  -DVELOX_ENABLE_EXEC=ON \
  -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG -fno-gnu-unique" \
  -DVELOX_ENABLE_HIVE_CONNECTOR=OFF \
  -DVELOX_ENABLE_TPCH_CONNECTOR=OFF \
  -DVELOX_ENABLE_TPCDS_CONNECTOR=OFF \
  -DVELOX_ENABLE_PRESTO_FUNCTIONS=OFF \
  -DVELOX_ENABLE_SPARK_FUNCTIONS=OFF \
  -DVELOX_ENABLE_ICEBERG_FUNCTIONS=OFF \
  -DVELOX_ENABLE_EXAMPLES=OFF \
  -DVELOX_ENABLE_GEO=OFF \
  -DVELOX_ENABLE_PARQUET=OFF \
  -DVELOX_ENABLE_DUCKDB=OFF
```

源机器针对该快照做的少量构建补丁记录：
- 移除了 `velox/exec/CMakeLists.txt` 中的 `add_subdirectory(rpc)`；
- 在 Velox 顶层 `CMakeLists.txt` 追加了 `velox/functions/prestosql/aggregates/CountAggregate.cpp`、`SumAggregate.cpp` 以及 `aio` 链接；
- `xsimd` 使用 `10.0.0` 版本头文件。

### 3.2 Milvus Core 侧接入与单测构建参数
在 `internal/core/src/CMakeLists.txt` 中启用 Velox 后端需要传入：

```bash
-DMILVUS_ENABLE_VELOX=ON \
-DVELOX_INCLUDE_DIR=<velox-src> \
-DVELOX_XSIMD_INCLUDE_DIR=<xsimd-10.0.0>/include \
-DVELOX_LIBRARY=<velox-build-out>/lib/libvelox.so
```

对应测试目标：
- `velox_integration_tests`（包含 `MilvusSegmentReaderTest`、`VeloxVectorAdapterTest`、`VeloxFilterVectorSearchTest`、`VeloxRealSegmentIntegrationTest`）

> 注意：`master` 上全量干净构建及 `folly::Timekeeper` ODR/ABI 隔离属于已记录的 P0 议题 C，详见 `20261223-velox-c-architecture-discussion.zh.md` 第 6、7 节。

---

## 4. 下一步接力重点（摘自总纲第 7 节）

1. **短查询剩余优化**：
   - 优化 A：Scan 内联 AVX SIMD 快路径扩展支持 `AND` 组合与 `BinaryArithOpEvalRange`，并给 `ExprSet` 兜底路径去除 `ResultOwned` 与 25×4K 往返税；
   - 优化 B：优化字符串晚物化 `Take` 连续布局与 `Utf8View` 直通（压低 `W4b`）；
   - 补充 32 核高并发 QPS 压测闸门验证。
2. **三大 P0 工程底座**：
   - 议题 A：`SegmentExecution` 生命周期、异步取消与内存/错误治理（补齐 `ExprResCacheManager` Domain 3 接线与 Growing 快照）；
   - 议题 B：L4 完整去税细化设计（Arrow/Vortex 免 `Concatenate`、稳态字典直通、W4 高选择率自适应切换）；
   - 议题 C：master 单进程全量干净构建与 ABI/ODR 隔离方案 + ASan/UBSan 回归。
