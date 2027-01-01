# CPU Brute-force Search 基线实现

## 1. 基本信息

| 项目 | 内容 |
|---|---|
| 日期 | 2027-01-01 |
| 项目名称 | Vector Search Engine |
| 开发阶段 | CPU Brute-force Baseline |
| 当前状态 | Verified |
| 编程语言 | C++17 |
| 构建系统 | CMake |
| 测试框架 | 自定义 CHECK 宏 + CTest |

## 2. 阶段目标

本阶段的主要目标是实现一个正确、可测试、可扩展的 CPU 暴力向量检索基线，为后续 CPU 并行优化和 GPU 加速提供基础。

主要完成以下任务：

1. 实现连续内存布局的向量数据集管理模块。
2. 实现平方欧氏距离计算。
3. 实现 Top-K 最近邻选择算法。
4. 实现 CPU Brute-force Search。
5. 建立独立的单元测试和 CTest 集成测试体系。
6. 完善异常输入处理，确保算法在非法输入下具有明确行为。
7. 验证 Debug 和 Release 两种构建配置下的测试结果。

## 3. 模块设计与实现

### 3.1 VectorDataset

文件：

- `include/vsearch/core/vector_dataset.hpp`

实现了 `VectorDataset` 类，用于管理固定维度的向量数据集。

主要设计：

- 使用 `std::vector<float>` 保存向量数据。
- 所有向量采用连续内存布局。
- 通过 `size()` 获取向量数量。
- 通过 `dimension()` 获取向量维度。
- 通过 `operator[]` 访问指定向量。
- 通过 `at()` 提供带边界检查的访问接口。

数据布局：

```text
VectorDataset
┌──────────────────────────────────────────┐
│ Vector 0 │ Vector 1 │ Vector 2 │ ...     │
└──────────────────────────────────────────┘

Memory Layout:
[x00, x01, ..., x0D,
 x10, x11, ..., x1D,
 x20, x21, ..., x2D, ...]
```

当前采用 AoS（Array of Structures）式的向量连续存储方式，即每条向量的 D 个维度连续排列。

异常处理：

- 向量维度为 0 时抛出 `std::invalid_argument`。
- 数据元素数量计算发生整数溢出时抛出 `std::length_error`。
- `at()` 访问越界时抛出 `std::out_of_range`。

### 3.2 L2 Squared Distance

文件：

- `include/vsearch/algorithms/distance.hpp`
- `src/algorithms/distance.cpp`

实现平方欧氏距离计算：

\[
D(a,b)=\sum_{i=0}^{d-1}(a_i-b_i)^2
\]

实现特点：

- 使用单精度浮点数 `float`。
- 采用逐维累加方式计算距离。
- 不执行最终平方根运算，减少不必要的计算。
- 对输入指针、维度和非有限浮点数进行检查。

异常处理：

| 情况 | 处理方式 |
|---|---|
| 输入指针为空 | `std::invalid_argument` |
| 维度为 0 | `std::invalid_argument` |
| 输入包含 NaN | `std::invalid_argument` |
| 输入包含 Inf | `std::invalid_argument` |
| 距离计算发生浮点溢出 | `std::overflow_error` |

### 3.3 Top-K Selection

文件：

- `include/vsearch/algorithms/top_k.hpp`
- `src/algorithms/top_k.cpp`

定义最近邻结果结构：

```cpp
struct Neighbor {
    std::size_t index;
    float distance;
};
```

实现函数：

```cpp
std::vector<Neighbor> select_top_k(
    std::vector<Neighbor> candidates,
    std::size_t k
);
```

当前采用标准库排序算法：

- 当 `K = 0` 时，返回空结果。
- 当 `K < N` 时，使用 `std::partial_sort`。
- 当 `K >= N` 时，使用 `std::sort`。

排序规则：

1. 距离从小到大。
2. 距离相同时，向量索引从小到大。

这样可以保证相同输入下的排序结果具有确定性。

非有限距离处理：

- NaN 被拒绝。
- 正无穷和负无穷被拒绝。
- 非有限候选距离不会进入排序过程。

当前实现保留全部候选向量，候选存储空间复杂度为 O(N)。

### 3.4 Brute-force Search

文件：

- `include/vsearch/search/brute_force_search.hpp`
- `src/search/brute_force_search.cpp`

实现函数：

```cpp
std::vector<algorithms::Neighbor> brute_force_search(
    const core::VectorDataset& dataset,
    const std::vector<float>& query,
    std::size_t k
);
```

算法流程：

1. 检查 Query 维度是否与数据集维度一致。
2. 根据 K 和数据集大小判断是否需要返回空结果。
3. 遍历数据集中的所有向量。
4. 调用 L2 Squared Distance 计算 Query 与当前向量的距离。
5. 将向量索引和距离保存为候选结果。
6. 调用 Top-K Selection 获取最终最近邻结果。

算法复杂度：

设：

- N 为数据集向量数量。
- D 为向量维度。
- K 为需要返回的最近邻数量。

距离计算复杂度：

\[
O(ND)
\]

Top-K 选择复杂度：

当 K 小于 N 时，当前使用 `std::partial_sort`，其典型复杂度为：

\[
O(N\log K)
\]

因此整体计算复杂度可表示为：

\[
O(ND+N\log K)
\]

候选结果需要保存 N 个距离，因此额外候选存储空间为：

\[
O(N)
\]

## 4. 测试体系

### 4.1 自定义 CHECK 宏

文件：

- `tests/test_check.hpp`

由于 C++ 标准库的 `assert` 在 Release 模式下可能受到 `NDEBUG` 影响而被禁用，本项目实现了独立的 `CHECK` 宏。

其主要功能：

- 检查表达式是否成立。
- 输出失败表达式。
- 输出错误文件和行号。
- 测试失败时以非零退出状态结束。

已经通过人为制造 `CHECK(1 == 2)` 失败的方式，验证 Debug 和 Release 两种配置均能正确报告测试失败。

### 4.2 单元测试模块

当前建立了四个独立测试目标：

| 测试目标 | 测试内容 |
|---|---|
| `test_vector_dataset` | 数据集构造、数据访问、边界检查 |
| `test_distance` | 距离计算、异常输入、浮点溢出 |
| `test_top_k` | Top-K 排序、K 边界、重复距离、非有限距离 |
| `test_brute_force_search` | 最近邻搜索、维度检查、异常输入 |

### 4.3 CTest 集成

通过 CMake 的 `enable_testing()` 和 `add_test()` 注册四个测试。

测试名称：

```text
vector_dataset
distance
top_k
brute_force_search
```

当前测试结果：

| 构建配置 | 测试数量 | 结果 |
|---|---:|---|
| Debug | 4 | 全部通过 |
| Release | 4 | 全部通过 |

测试通过情况：

- 正常输入测试通过。
- 边界条件测试通过。
- NaN 和 Inf 异常输入测试通过。
- 距离计算溢出测试通过。
- Top-K 确定性排序测试通过。
- Debug 和 Release 测试断言有效性验证通过。

## 5. CMake 工程组织

当前使用 `vsearch_cpu` 作为 CPU 算法库目标名称。

包含：

```text
src/algorithms/distance.cpp
src/algorithms/top_k.cpp
src/search/brute_force_search.cpp
```

主要构建目标：

| Target | 类型 | 职责 |
|---|---|---|
| `cuda_distance_validation` | Executable | CUDA 基础验证 |
| `vsearch_cpu` | Library | CPU 算法和搜索实现 |
| `test_vector_dataset` | Executable | 数据集测试 |
| `test_distance` | Executable | 距离计算测试 |
| `test_top_k` | Executable | Top-K 测试 |
| `test_brute_force_search` | Executable | 暴力搜索测试 |

各测试程序拥有独立的入口函数，避免多个 `main()` 被链接到同一可执行目标。

## 6. 当前设计决策

### 6.1 使用连续内存布局

使用 `std::vector<float>` 保存数据，保证向量数据连续存储。

这样有利于：

- 提高 CPU Cache Locality。
- 减少内存分配次数。
- 为后续 SIMD 向量化提供基础。
- 为 CUDA Host-to-Device 数据传输提供连续内存缓冲区。

### 6.2 暂时使用标准库 Top-K

当前选择 `std::partial_sort`，而不是立即实现自定义 Heap 或其他选择算法。

原因：

- 标准库实现成熟。
- 能够提供确定性排序结果。
- 便于建立正确性基线。
- 后续可以通过 Benchmark 比较不同实现。

### 6.3 保持异常检查与高性能访问分离

`VectorDataset` 保留直接访问接口，不在每次 `operator[]` 访问时增加额外检查。

距离计算模块负责检查参与计算的浮点数是否有限。

这样可以避免在底层数据访问路径中引入不必要的检查开销。

## 7. 当前限制

本阶段主要完成串行 CPU Brute-force Search 的正确性实现，尚未完成性能优化。

目前尚未实现：

- OpenMP 多线程并行。
- AVX2 SIMD 距离计算。
- 多 Query 批量检索。
- Heap-based Top-K。
- Benchmark 性能测试。
- CPU 与 GPU 的端到端性能对比。
- ANN 索引结构。

当前没有正式性能测试数据，因此暂不对 CPU 吞吐量、QPS 或性能提升作出结论。

## 8. 下一阶段计划

下一阶段将建立 CPU Benchmark 基线。

计划内容：

1. 设计不同 N、D、K 参数组合的测试负载。
2. 测量距离计算和 Top-K 的执行时间。
3. 测量完整 Brute-force Search 的耗时。
4. 记录多次运行的统计结果。
5. 分析 CPU Cache、内存带宽和计算开销。
6. 在串行基线基础上引入 OpenMP。
7. 后续研究 AVX2 SIMD 优化。

所有性能结果均以实际测量为准，并记录实验环境、编译配置和测试参数。

## 9. 阶段总结

本阶段完成了 CPU Brute-force Search 的基础工程实现。

目前已经具备：

- 连续内存向量数据管理。
- L2 Squared Distance 计算。
- Top-K 最近邻选择。
- CPU Brute-force Search。
- 非有限浮点数异常处理。
- Debug 和 Release 双配置测试。
- CTest 集成测试体系。

该阶段建立了后续 CPU 并行优化和 GPU 向量检索研究所需的串行正确性基线。

---

**Project:** Vector Search Engine  
**Research Direction:** Design and Optimization of a High-Performance C++/CUDA Vector Search Engine for Variable-Batch Workloads  
**Development Stage:** CPU Brute-force Baseline