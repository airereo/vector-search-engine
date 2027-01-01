

# 项目基础设施搭建与 CUDA 环境验证

## 1. 基本信息

| 项目 | 内容 |
|---|---|
| 项目名称 | Vector Search Engine |
| 研究方向 | 面向多批量查询负载的 C++/CUDA 高性能向量检索引擎 |
| 日期 | 2027-01-01 |
| 项目版本 | v0.1.0 |
| 开发阶段 | Project Foundation |
| 当前状态 | Verified |

## 2. 阶段概述

本阶段主要完成项目的基础开发环境搭建、CUDA 开发环境验证、CMake 工程配置、GitHub 仓库初始化以及持续集成配置。

本阶段的核心目标是建立一个稳定、可编译、可运行、可持续扩展的 C++/CUDA 项目基础，为后续 CPU 向量检索、CUDA 距离计算、Top-K 算法和自适应执行策略的开发提供工程基础。

已完成的主要工作：

- 配置 Windows 下的 C++/CUDA 开发环境。
- 安装并验证 CUDA Toolkit。
- 配置 Visual Studio 和 CMake。
- 建立模块化项目目录。
- 实现基础 CUDA Kernel。
- 使用 CPU Reference 验证 GPU 计算结果。
- 使用 RAII 管理 CUDA 资源。
- 创建 GitHub 公开仓库。
- 配置 GitHub Actions CUDA 编译工作流。
- 发布项目初始版本 `v0.1.0`。

## 3. 开发环境

### 3.1 硬件环境

| 硬件 | 配置 |
|---|---|
| CPU | Intel Core i9-14900HX |
| CPU 核心 | 24 Physical Cores / 32 Logical Processors |
| P-Core | 8 |
| E-Core | 16 |
| GPU | NVIDIA GeForce RTX 4070 Laptop GPU |
| GPU 显存 | 8 GB |
| GPU Compute Capability | 8.9 |
| 系统内存 | 32 GB |

GPU 采用 NVIDIA Ada Lovelace 架构，支持 CUDA 并行计算。

CPU 具有 P-Core 和 E-Core 混合架构，后续可以研究不同线程配置、OpenMP 并行策略以及 CPU SIMD 优化对向量检索性能的影响。

### 3.2 软件环境

| 软件 | 版本或配置 |
|---|---|
| Operating System | Windows 11 Pro |
| IDE | Visual Studio 2022 |
| MSVC | 19.40.33811 |
| MSVC Toolset | 14.40.33807 |
| CUDA Toolkit | 13.5 |
| NVCC | 13.5.79 |
| CMake | 4.5.2 |
| Git | 2.47.0.windows.2 |
| C++ Standard | C++17 |
| CUDA C++ Standard | C++17 |
| CUDA Architecture | SM 89 |

CUDA 编译器版本通过以下命令验证：

```powershell
nvcc --version
```

验证结果显示 CUDA Toolkit 13.5 已正确安装，NVCC 可以正常工作。

## 4. 项目工程结构

项目采用 CMake 管理构建过程，按照功能模块组织源代码。

当前目录结构：

```text
vector-search-engine/
├── .github/
│   └── workflows/
│       └── cuda-build.yml
├── benchmarks/
├── docs/
│   ├── learning-notes/
│   │   ├── cuda/
│   │   ├── algorithms/
│   │   └── performance/
│   ├── development-log/
│   │   └── 2027/
│   ├── experiment-log/
│   │   └── results/
│   └── design/
├── include/
│   └── vsearch/
│       └── cuda/
│           └── distance_kernel.cuh
├── src/
│   ├── main.cpp
│   └── cuda/
│       └── distance_kernel.cu
├── tests/
├── CMakeLists.txt
├── CMakeSettings.json
├── .gitignore
└── .gitattributes
```

其中：

- `include/`：公共头文件和模块接口。
- `src/`：项目实现代码。
- `benchmarks/`：性能测试程序。
- `tests/`：功能测试和正确性测试。
- `docs/`：学习笔记、开发日志、实验日志和设计文档。
- `.github/workflows/`：GitHub Actions 自动化构建配置。

当前项目使用 `cuda_distance_validation` 作为初始 CUDA 验证程序的可执行目标。

## 5. CUDA 基础计算验证

### 5.1 向量加法验证

在正式开发向量检索算法之前，首先实现了一个基础 CUDA 向量加法程序，用于验证 CUDA Toolkit、NVCC、MSVC 和 GPU 运行环境。

测试输入：

$$
A=\{1,2,3,4,5\}
$$

$$
B=\{10,20,30,40,50\}
$$

计算结果：

$$
C=A+B
$$

程序输出：

```text
{11,22,33,44,55}
```

测试结果表明 CUDA 程序能够成功编译、运行，并通过 GPU 完成向量加法计算。

### 5.2 L2 Squared Distance Kernel

随后实现基础的 CUDA L2 Squared Distance Kernel。

给定两个 $d$ 维向量：

$$
x=(x_1,x_2,\ldots,x_d)
$$

$$
y=(y_1,y_2,\ldots,y_d)
$$

它们之间的平方欧氏距离定义为：

$$
D(x,y)=\sum_{i=1}^{d}(x_i-y_i)^2
$$

当前实现的任务是计算查询向量与多个数据库向量之间的平方欧氏距离。

本阶段暂不执行完整的 Top-K 检索，主要验证 CUDA Kernel 的计算正确性和基础执行能力。

### 5.3 CUDA 资源管理

在主程序中实现了两个基础 RAII 类。

**DeviceBuffer<T>**

用于管理 CUDA Device Memory：

- 通过 `cudaMalloc` 分配 GPU 显存。
- 通过 `cudaFree` 释放显存。
- 禁止拷贝构造和拷贝赋值，避免显存资源被重复管理。
- 通过对象生命周期自动管理资源。

**CudaEvent**

用于管理 CUDA Event：

- 创建 CUDA Event。
- 使用 Event 记录 GPU 执行时间。
- 通过 CUDA Event 计算 Kernel 平均执行时间。
- 在对象析构时释放 Event 资源。

采用 RAII 可以减少手动资源管理造成的内存泄漏和资源释放错误。

## 6. CPU 与 GPU 计算正确性验证

为了验证 CUDA Kernel 的计算正确性，使用 CPU Reference 实现相同的 L2 Squared Distance 计算，并将 CPU 和 GPU 的结果进行比较。

### 6.1 测试参数

| 参数 | 数值 |
|---|---:|
| Vector Count | 4096 |
| Dimension | 128 |
| Threads Per Block | 128 |
| Kernel Repetitions | 50 |
| GPU | RTX 4070 Laptop GPU |
| Compute Capability | 8.9 |

### 6.2 浮点误差验证

由于 CPU 和 GPU 的浮点运算顺序可能不同，因此不要求两者结果逐位完全相同，而是使用绝对误差与相对误差结合的方式进行验证。

误差判定条件：

$$
|D_{\text{GPU}}-D_{\text{CPU}}|
\leq
\epsilon_{\text{abs}}
+
\epsilon_{\text{rel}}|D_{\text{CPU}}|
$$

当前设置：

$$
\epsilon_{\text{abs}}=10^{-4}
$$

$$
\epsilon_{\text{rel}}=10^{-5}
$$

其中：

- $\epsilon_{\text{abs}}$：绝对误差容限。
- $\epsilon_{\text{rel}}$：相对误差容限。
- $D_{\text{GPU}}$：GPU 计算结果。
- $D_{\text{CPU}}$：CPU Reference 计算结果。

### 6.3 实际运行结果

```text
GPU Device: NVIDIA GeForce RTX 4070 Laptop GPU
Compute Capability: 8.9
Vector Count: 4096
Dimension: 128
Threads Per Block: 128
Kernel Average Time: 0.019599 ms
Max Absolute Error: 0.000053
Mismatch Count: 0
CPU/GPU Consistency: PASS
```

<badge color="success">验证通过</badge>

测试结果：

- GPU 成功执行距离计算 Kernel。
- CPU 和 GPU 计算结果满足误差判定条件。
- 最大绝对误差为 `0.000053`。
- 不匹配数量为 `0`。
- CPU/GPU Consistency 检查通过。

### 6.4 当前性能数据的适用范围

本次测得的：

$$
T_{\text{kernel}}=0.019599\text{ ms}
$$

仅代表当前测试参数下 CUDA Kernel 的平均执行时间。

该数据不包含完整检索流程中的所有开销，例如：

- Host to Device 数据传输时间（H2D）。
- Device to Host 数据传输时间（D2H）。
- CPU 数据预处理时间。
- Kernel Launch 开销。
- Top-K 选择与结果合并时间。
- 索引构建和其他数据管理开销。

因此，不能仅凭该数据得出 GPU 相对于 CPU 的整体性能提升结论。

后续 Benchmark 将分别测量 Kernel Latency 和 End-to-End Latency，并在相同输入数据、精度和检索条件下进行公平对比。

## 7. CMake 与 Visual Studio 配置

项目使用 CMake 管理 C++ 和 CUDA 源文件。

当前构建配置：

- C++17。
- CUDA C++17。
- CUDA Architecture：89。
- CUDA Runtime：`CUDA::cudart`。
- MSVC 编译警告级别：`/W4`。
- MSVC 合规性检查：`/permissive-`。

已完成以下验证：

1. CMake 项目配置成功。
2. Visual Studio 成功识别 CMake 项目。
3. Debug 配置编译成功。
4. Debug 程序运行成功。
5. Release 配置完成。
6. CUDA Kernel 成功编译和执行。

目前 Visual Studio IntelliSense 仍存在部分代码提示异常，但实际构建和运行测试已经通过。本阶段不将 IntelliSense 提示作为程序正确性的判断依据。

## 8. Git 与 GitHub 工程管理

已创建公开 GitHub 仓库：

[https://github.com/airereo/vector-search-engine](https://github.com/airereo/vector-search-engine)

完成的配置包括：

- 初始化 Git 仓库。
- 完成首次 Commit 和 Push。
- 配置 `.gitignore`，排除构建目录和临时文件。
- 配置 `.gitattributes`，统一文本文件换行格式。
- 创建中英文双语 README。
- 配置 GitHub Topics。
- 开启 Issues 和 Discussions。
- 配置 Main Branch Protection。
- 创建 GitHub Actions 工作流。
- 发布初始版本 `v0.1.0 - CUDA Foundation`。

### 8.1 GitHub Actions

工作流文件：

```text
.github/workflows/cuda-build.yml
```

当前 CI 流程包括：

1. Checkout Repository。
2. 安装 CMake、Ninja 和 G++。
3. 检查 NVCC 版本。
4. 使用 CMake 配置项目。
5. 执行 CUDA 项目编译。

GitHub Actions 已经成功完成两次 CUDA Build 工作流。

需要说明：GitHub Actions 当前验证的是 Linux + GCC + CUDA 13.5 环境下的配置、编译和链接，不代表在 GitHub Runner 上完成了实际 GPU 运行测试。

本地 RTX 4070 GPU 的运行验证仍然以 Windows 本地测试为准。

## 9. 当前阶段完成情况

### 已完成

- [x] Windows 11 C++/CUDA 开发环境配置。
- [x] CUDA Toolkit 13.5 安装与验证。
- [x] MSVC 与 NVCC 编译环境配置。
- [x] CMake 工程初始化。
- [x] Visual Studio Debug 构建与运行。
- [x] Release 配置。
- [x] CUDA 向量加法验证。
- [x] L2 Squared Distance Kernel 实现。
- [x] CUDA Device Memory RAII 管理。
- [x] CUDA Event 计时。
- [x] CPU Reference 实现。
- [x] CPU/GPU 数值一致性验证。
- [x] GitHub 仓库创建与代码上传。
- [x] GitHub Actions CUDA Build 验证。
- [x] 初始 Release 发布。
- [x] docs 文档目录结构建立。

### 尚未实现

以下内容属于后续开发任务，不属于当前阶段已经完成的功能：

- [ ] CPU Brute-force Search。
- [ ] CPU OpenMP 并行检索。
- [ ] CPU SIMD 优化。
- [ ] 完整 CUDA Brute-force Search。
- [ ] GPU Top-K Selection。
- [ ] 多批量查询（Batch Search）。
- [ ] GPU 显存分块与异步数据传输。
- [ ] IVF-Flat 索引。
- [ ] 自适应执行策略。
- [ ] 系统化 Benchmark。
- [ ] Recall@K 与端到端性能评估。

## 10. 下一阶段计划

下一阶段进入 CPU 向量检索基础模块的开发。

首先实现 CPU Brute-force Search，建立一个可靠的 CPU Baseline。

主要任务：

1. 设计向量数据存储结构。
2. 实现 CPU L2 Squared Distance。
3. 实现完整的 Brute-force Search。
4. 实现 Top-K 结果选择。
5. 使用测试数据验证检索正确性。
6. 建立基础 CPU 性能测试。

CPU Baseline 将作为后续 CUDA GPU Search 的对照基准。

在此基础上，逐步引入 OpenMP、SIMD 和 GPU 并行优化，研究不同 Batch Size、Vector Count 和 Dimension 下 CPU 与 GPU 的性能差异。

## 11. 阶段总结

本阶段完成了项目从开发环境搭建到基础 CUDA Kernel 验证的完整工程准备。

目前已经具备：

- 可用的 C++/CUDA 开发环境。
- 可持续扩展的 CMake 工程结构。
- 基础 CUDA 距离计算能力。
- CPU Reference 正确性验证机制。
- CUDA 资源管理和计时基础设施。
- GitHub 版本管理与自动化编译流程。

本阶段的主要成果是建立了一个经过实际编译、运行和数值验证的 CUDA 开发基础。

后续工作将从单一 CUDA Kernel 验证转向完整向量检索系统的设计与实现，并逐步开展性能分析、算法优化和不同负载下的执行策略研究。

