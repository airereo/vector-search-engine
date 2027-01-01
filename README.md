# Vector Search Engine

**A High-Performance C++/CUDA Vector Search Engine for Variable-Batch Workloads**

[English](#english) | [简体中文](#简体中文)

---

<a id="english"></a>

## English

### 1. Overview

Vector Search Engine is a research-oriented project focused on the design and optimization of a high-performance vector search engine using modern C++ and NVIDIA CUDA.

The project investigates efficient vector similarity search under variable-batch workloads, with an emphasis on GPU acceleration, parallel algorithms, memory efficiency, and adaptive execution strategies.

The long-term goal is to explore how CPU and GPU computing resources can be effectively coordinated to achieve efficient vector search across different workload characteristics.

### 2. Research Motivation

Vector similarity search is a fundamental operation in modern AI infrastructure, supporting applications such as semantic retrieval, recommendation systems, and retrieval-augmented generation (RAG).

However, different workloads introduce different performance requirements:

- Small batches may be dominated by kernel launch and data transfer overhead.
- Large batches may benefit from GPU parallelism and memory bandwidth.
- High-dimensional vectors increase computational and memory costs.
- Different values of K introduce different Top-K selection overheads.

A single execution strategy may not provide optimal performance across all workload configurations.

This project explores workload-aware optimization techniques to address these challenges.

### 3. Research Objectives

The main research objectives include:

1. **CPU/GPU Performance Analysis**  
   Investigate the performance characteristics of CPU and GPU vector search under different workload configurations.

2. **CUDA Kernel Optimization**  
   Explore thread organization, memory access patterns, parallel reduction, and kernel optimization techniques.

3. **Efficient Top-K Selection**  
   Study parallel Top-K algorithms and their integration with distance computation.

4. **Adaptive Execution Strategies**  
   Investigate workload-aware execution planning based on factors such as dataset size, vector dimension, batch size, and K.

5. **Performance Evaluation**  
   Establish reproducible benchmarks to evaluate throughput, latency, accuracy, and resource utilization.

### 4. System Architecture

The planned system consists of the following major components:

| Component | Responsibility |
|---|---|
| Vector Data Manager | Vector storage, memory layout, and data management |
| CPU Search Engine | CPU-based brute-force and parallel search |
| CUDA GPU Search Engine | GPU-accelerated distance computation and Top-K |
| ANN Search Module | Approximate nearest neighbor search |
| Adaptive Execution Planner | Workload-aware execution strategy selection |
| Benchmark & Profiling | Performance evaluation and profiling |

### 5. Technology Stack

- **Language:** C++17
- **GPU Computing:** NVIDIA CUDA
- **Build System:** CMake
- **Compiler:** MSVC / NVIDIA NVCC
- **Development Environment:** Visual Studio
- **Version Control:** Git / GitHub
- **Target GPU Architecture:** NVIDIA Ada Lovelace (Compute Capability 8.9)

### 6. Development Status

<small>Project status is updated as implementation progresses.</small>

| Module | Status |
|---|---|
| Development environment setup | Completed |
| CMake-based project structure | Completed |
| CUDA development and execution validation | Completed |
| GPU L2 squared-distance kernel | Initial implementation |
| CPU brute-force search | Planned |
| CPU parallel optimization | Planned |
| GPU Top-K selection | Planned |
| Approximate nearest neighbor search | Planned |
| Adaptive execution planner | Planned |
| Benchmarking and profiling framework | Planned |

### 7. Benchmarking Plan

The evaluation will focus on different workload configurations:

- Dataset size (N)
- Vector dimension (D)
- Query batch size (B)
- Number of nearest neighbors (K)

Planned evaluation metrics:

- Query throughput (QPS)
- Latency (P50 / P95)
- Recall@K
- Kernel execution time
- Host-to-device and device-to-host transfer time
- Memory consumption
- Index construction time

Potential baselines include CPU brute-force search, optimized CPU implementations, GPU brute-force search, and established vector search libraries.

All performance comparisons will be conducted under controlled and reproducible conditions.

### 8. Repository Structure

```text
vector-search-engine/
├── benchmarks/                # Benchmark programs
├── docs/                      # Documentation and research notes
├── include/
│   └── vsearch/
│       └── cuda/               # CUDA public interfaces
├── src/
│   ├── cuda/                   # CUDA implementations
│   └── main.cpp                # Current validation entry point
├── tests/                      # Unit and integration tests
├── CMakeLists.txt
├── CMakeSettings.json
├── .gitignore
└── README.md
```

### 9. Build Environment

The current development environment is based on:

- Windows 11
- Visual Studio
- CMake
- NVIDIA CUDA Toolkit
- NVIDIA GeForce RTX 4070 Laptop GPU

The project currently uses C++17 and CUDA 17.

Build configuration and commands may evolve as the project develops.

### 10. Research Scope

This project focuses on computer systems, GPU computing, parallel algorithms, and high-performance vector retrieval.

The research will prioritize measurable engineering improvements, reproducible experiments, and systematic performance analysis rather than relying on unverified performance claims.

### 11. License

License selection is pending.

---

<a id="简体中文"></a>

## 简体中文

### 1. 项目简介

Vector Search Engine 是一个基于现代 C++ 与 NVIDIA CUDA 的高性能向量检索引擎研究项目。

项目主要研究多批量查询负载下的向量相似度检索性能，重点关注 GPU 加速、并行算法、内存访问效率以及自适应执行策略。

项目的长期目标是探索 CPU 与 GPU 计算资源的有效协同方式，使向量检索系统能够根据不同的工作负载特征选择合适的执行策略。

### 2. 研究背景与动机

向量相似度检索是现代 AI 基础设施中的重要基础操作，广泛应用于语义检索、推荐系统以及检索增强生成（RAG）等场景。

然而，不同查询负载具有不同的性能特征：

- 小批量查询可能受到 Kernel 启动和数据传输开销的影响。
- 大批量查询能够更充分地发挥 GPU 并行计算能力和显存带宽优势。
- 高维向量会增加计算量与内存访问开销。
- 不同的 K 值会带来不同的 Top-K 选择成本。

单一执行策略很难在所有工作负载下都取得理想性能。

因此，本项目将研究面向工作负载特征的优化方法，探索不同执行策略的性能边界及其适用条件。

### 3. 研究目标

项目主要围绕以下方向展开：

1. **CPU/GPU 性能分析**

   研究不同数据规模、向量维度和查询批量下，CPU 与 GPU 向量检索的性能特征及适用范围。

2. **CUDA Kernel 优化**

   研究线程组织、显存访问模式、并行归约以及 CUDA Kernel 优化技术。

3. **高效 Top-K 选择**

   研究并行 Top-K 算法，以及距离计算与 Top-K 选择之间的融合优化。

4. **自适应执行策略**

   根据数据集规模、向量维度、查询批量和 K 值等因素，研究工作负载感知的执行计划选择机制。

5. **性能评估**

   建立可复现的基准测试体系，从吞吐量、延迟、检索准确性和资源利用率等方面评估系统性能。

### 4. 系统架构

项目计划由以下核心模块组成：

| 模块 | 主要职责 |
|---|---|
| Vector Data Manager | 向量存储、内存布局与数据管理 |
| CPU Search Engine | CPU 暴力检索及并行优化 |
| CUDA GPU Search Engine | GPU 距离计算与 Top-K 检索 |
| ANN Search Module | 近似最近邻检索 |
| Adaptive Execution Planner | 根据工作负载选择执行策略 |
| Benchmark & Profiling | 性能评估与性能分析 |

### 5. 技术栈

- **编程语言：** C++17
- **GPU 计算：** NVIDIA CUDA
- **构建系统：** CMake
- **编译器：** MSVC / NVIDIA NVCC
- **开发环境：** Visual Studio
- **版本管理：** Git / GitHub
- **目标 GPU 架构：** NVIDIA Ada Lovelace（Compute Capability 8.9）

### 6. 开发进度

| 模块 | 当前状态 |
|---|---|
| 开发环境搭建 | 已完成 |
| 基于 CMake 的项目结构 | 已完成 |
| CUDA 开发与运行验证 | 已完成 |
| GPU L2 平方距离计算 Kernel | 初步实现 |
| CPU 暴力检索 | 计划中 |
| CPU 并行优化 | 计划中 |
| GPU Top-K 选择 | 计划中 |
| 近似最近邻检索 | 计划中 |
| 自适应执行计划 | 计划中 |
| Benchmark 与 Profiling 框架 | 计划中 |

### 7. 实验与性能评估计划

实验将重点考察以下工作负载参数：

- 数据集规模（N）
- 向量维度（D）
- 查询批量（B）
- 最近邻数量（K）

计划采用以下评价指标：

- 查询吞吐量（QPS）
- 查询延迟（P50 / P95）
- Recall@K
- Kernel 执行时间
- Host-to-Device / Device-to-Host 数据传输时间
- 内存与显存占用
- 索引构建时间

计划对比的基线包括 CPU 暴力检索、优化后的 CPU 实现、GPU 暴力检索以及成熟向量检索库。

所有性能对比都将尽可能在受控、可复现的实验条件下进行。

### 8. 项目目录

```text
vector-search-engine/
├── benchmarks/                # 性能基准测试程序
├── docs/                      # 技术文档与研究笔记
├── include/
│   └── vsearch/
│       └── cuda/               # CUDA 对外接口
├── src/
│   ├── cuda/                   # CUDA 实现
│   └── main.cpp                # 当前验证程序入口
├── tests/                      # 单元测试与集成测试
├── CMakeLists.txt
├── CMakeSettings.json
├── .gitignore
└── README.md
```

### 9. 开发环境

当前项目主要开发环境：

- Windows 11
- Visual Studio
- CMake
- NVIDIA CUDA Toolkit
- NVIDIA GeForce RTX 4070 Laptop GPU

项目当前采用 C++17 与 CUDA 17。

随着项目开发推进，构建配置和具体命令可能会有所调整。

### 10. 研究定位

本项目主要属于计算机系统、GPU 计算、并行算法与高性能向量检索领域。

研究将重点关注可测量的工程优化、可复现的实验结果以及系统性的性能分析，而不是未经验证的性能提升结论。

### 11. 开源许可

许可证尚待确定。

---

**Project:** Vector Search Engine  
**Repository:** https://github.com/airereo/vector-search-engine
