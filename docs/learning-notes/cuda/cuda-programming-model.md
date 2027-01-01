

# CUDA 编程模型与执行架构

## 1. 基本信息

| 项目 | 内容 |
|---|---|
| 文档类型 | Learning Notes |
| 所属模块 | CUDA |
| 创建日期 | 2027-01-01 |
| 主题 | CUDA Programming Model |
| 关键词 | Thread、Warp、Block、Grid、SIMT、SM |
| 学习状态 | In Progress |

## 2. CUDA 编程模型概述

CUDA（Compute Unified Device Architecture）是 NVIDIA 提供的并行计算平台和编程模型，允许开发者使用 C++ 扩展编写程序，并在 NVIDIA GPU 上执行并行计算任务。

与传统 CPU 程序通常以少量执行线程处理任务不同，CUDA 将计算任务划分为大量相互独立的线程（Thread），由 GPU 组织和调度这些线程执行。

CUDA 编程模型主要涉及以下概念：

- **Thread**：线程，是 CUDA 并行执行的基本单位。
- **Warp**：线程束，由多个线程组成，是 GPU 调度和执行的重要单位。
- **Block**：线程块，由多个线程组成，可以在 Block 内进行协作和同步。
- **Grid**：网格，由多个 Block 组成，代表一次 Kernel Launch 所创建的线程集合。
- **SM（Streaming Multiprocessor）**：流式多处理器，是 NVIDIA GPU 执行 CUDA 线程的核心硬件单元。

理解这些概念之间的关系，是设计高性能 CUDA Kernel 的基础。

## 3. CUDA 线程层次结构

CUDA 使用三级逻辑层次组织并行线程：

$$
\text{Grid}\rightarrow\text{Block}\rightarrow\text{Thread}
$$

### 3.1 Thread

Thread 是 CUDA 程序中最基本的执行单位。

在 Kernel 中，每个线程通常负责一部分计算任务。例如，对于向量加法：

$$
C_i=A_i+B_i
$$

可以让每个 CUDA Thread 负责计算一个或多个元素。

示例：

```cpp
__global__ void vector_add(
    const float* A,
    const float* B,
    float* C,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }
}
```

其中：

- `threadIdx.x`：当前线程在所属 Block 内的线程索引。
- `blockIdx.x`：当前 Block 在 Grid 内的索引。
- `blockDim.x`：每个 Block 在 x 维度上的线程数量。
- `idx`：当前线程负责处理的数据索引。

对于一维 Grid 和一维 Block，线程的全局索引为：

$$
idx=blockIdx.x\times blockDim.x+threadIdx.x
$$

通过这种方式，不同线程可以处理不同的数据元素。

### 3.2 Block

Block 是由多个 Thread 组成的线程块。

同一个 Block 内的线程可以：

- 通过 Shared Memory 共享数据。
- 使用同步原语协调执行。
- 通过线程索引进行协作计算。

Block 的线程数量由 Kernel Launch 时指定。

例如：

```cpp
int block_size = 128;
int grid_size = (N + block_size - 1) / block_size;

vector_add<<<grid_size, block_size>>>(A, B, C, N);
```

其中：

- `block_size`：每个 Block 包含的线程数量。
- `grid_size`：Grid 中包含的 Block 数量。

对于一维任务，Grid 中的 Block 数量通常可以通过向上取整计算：

$$
GridSize=\left\lceil\frac{N}{BlockSize}\right\rceil
$$

由于最后一个 Block 可能存在未被数据占用的线程，因此 Kernel 内通常需要进行边界检查：

```cpp
if (idx < N) {
    // Process data
}
```

### 3.3 Grid

Grid 是一次 Kernel Launch 所创建的全部 Block 的集合。

例如：

```cpp
vector_add<<<32, 128>>>(A, B, C, N);
```

表示：

- Grid 中包含 32 个 Block。
- 每个 Block 包含 128 个 Thread。
- 总共创建 4096 个 Thread。

总线程数量：

$$
N_{\text{threads}}=GridSize\times BlockSize
$$

对于上述示例：

$$
N_{\text{threads}}=32\times128=4096
$$

需要注意，Grid 中的 Block 不保证按照某个固定顺序执行，也不保证同时执行。GPU 会根据硬件资源和调度情况安排 Block 的执行。

## 4. Warp：GPU 的重要执行单位

### 4.1 Warp 的定义

Warp 是 NVIDIA GPU 中由 32 个线程组成的线程组。

在 NVIDIA GPU 的 CUDA 编程模型中，Warp 是重要的调度和执行单位。

例如：

```cpp
int block_size = 128;
```

一个包含 128 个线程的 Block 通常由以下 Warp 组成：

$$
N_{\text{warps}}=\frac{128}{32}=4
$$

因此，一个 128-thread Block 包含 4 个 Warp。

如果 Block 的线程数量不是 32 的整数倍，最后一个 Warp 仍然会占用一个 Warp 的执行槽位，其中部分线程可能处于 inactive 状态。

### 4.2 SIMT 执行模型

SIMT（Single Instruction, Multiple Threads）是 CUDA GPU 并行执行的重要模型。

其基本思想是：

- 多个线程执行相同的指令流。
- 不同线程处理不同的数据。
- 每个线程拥有自己的寄存器状态和线程索引。

例如：

```cpp
__global__ void square(
    const float* input,
    float* output,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        output[idx] = input[idx] * input[idx];
    }
}
```

多个线程执行相同的平方计算指令，但处理不同的数据元素。

### 4.3 Warp Divergence

当同一个 Warp 中的线程由于条件判断而进入不同执行路径时，可能产生 Warp Divergence。

例如：

```cpp
if (idx % 2 == 0) {
    output[idx] = input[idx] * 2.0f;
} else {
    output[idx] = input[idx] * 3.0f;
}
```

同一个 Warp 中可能同时存在满足条件和不满足条件的线程。

对于传统分支执行路径，GPU 可能需要分别执行不同路径，并通过活动线程掩码控制哪些线程参与当前路径。

这可能降低 Warp 的执行效率。

需要注意：

- 并不是所有 `if` 语句都会产生严重的性能问题。
- 如果整个 Warp 的线程都进入同一分支，通常不会产生 Warp Divergence。
- 分支是否影响性能，需要结合实际指令、数据分布和硬件执行情况分析。

对于向量检索，距离计算通常具有较规则的数据并行结构，但边界检查、Top-K 选择和不同数据路径仍可能引入分支行为。

## 5. CUDA 线程与 GPU 硬件的关系

CUDA 的线程层次结构是逻辑抽象，实际执行由 GPU 硬件完成。

### 5.1 Streaming Multiprocessor（SM）

SM 是 NVIDIA GPU 的核心计算单元。

每个 SM 包含多个执行资源，例如：

- CUDA Cores。
- Warp Schedulers。
- Register File。
- Shared Memory。
- Load/Store Units。
- 其他执行与调度资源。

GPU 中有多个 SM，它们可以并行处理不同的 Thread Block。

当前项目使用的 RTX 4070 Laptop GPU 基于 Ada Lovelace 架构，Compute Capability 为 8.9。

### 5.2 Block 与 SM 的关系

一个 Block 在其执行期间由一个 SM 负责执行。

但是：

- 一个 SM 可以同时驻留多个 Block。
- 一个 Block 不会被拆分到多个 SM 上同时执行。
- 一个 Grid 可以包含远多于 GPU SM 数量的 Block。
- 当 SM 资源允许时，GPU 会继续调度新的 Block。

一个 SM 能够同时驻留多少个 Block，受到多种资源限制：

- Register 使用量。
- Shared Memory 使用量。
- Block 的线程数量。
- SM 的硬件资源限制。

因此，Block Size 并不是越大越好。

### 5.3 Occupancy

Occupancy（占用率）描述一个 SM 上实际驻留的 Warp 数量与该 SM 最大支持的驻留 Warp 数量之间的比例。

$$
Occupancy=
\frac{N_{\text{resident warps}}}
{N_{\text{maximum warps}}}
$$

例如，假设某个 SM 最大支持 48 个驻留 Warp，而当前实际驻留 24 个 Warp：

$$
Occupancy=\frac{24}{48}=50\%
$$

较高的 Occupancy 有助于隐藏部分内存访问延迟和指令执行延迟，但不代表一定获得更高性能。

原因包括：

- 更多线程可能导致寄存器资源竞争。
- 增加线程数量可能降低每个线程可用的资源。
- 某些 Kernel 受限于内存带宽，而不是线程数量。
- 某些计算密集型 Kernel 可能在较低 Occupancy 下获得更好的性能。

因此，Occupancy 应作为性能分析指标，而不是唯一优化目标。

## 6. CUDA Memory Hierarchy

GPU 的内存层次结构对 CUDA Kernel 性能有重要影响。

常见内存类型：

| 内存类型 | 作用范围 | 主要特点 |
|---|---|---|
| Register | Thread | 访问速度快，线程私有 |
| Local Memory | Thread | 位于设备内存体系中，通常用于寄存器溢出等情况 |
| Shared Memory | Block | Block 内线程共享，适合协作计算 |
| Global Memory | Grid / Device | 容量较大，可供多个 Kernel 访问 |
| Constant Memory | Device | 适合只读且访问模式合适的数据 |
| Cache | 硬件管理 | 缓存数据访问，降低部分访问延迟 |

### 6.1 Register

Register 是线程私有的高速存储资源。

Kernel 中的局部变量在满足条件时可能被编译器分配到 Register 中。

Register 的优点：

- 访问速度快。
- 不需要线程间同步。
- 适合保存线程自己的中间计算结果。

但是每个 SM 的 Register 总量有限。

如果 Kernel 使用过多 Register，可能降低一个 SM 能够同时驻留的 Warp 数量。

### 6.2 Shared Memory

Shared Memory 是同一个 Block 内线程可以共享的高速存储区域。

典型用途：

- 线程间数据交换。
- Reduction。
- 数据重用。
- 分块矩阵计算。
- 局部 Top-K。

例如，在 Reduction 中，可以让多个线程先计算局部结果，再将结果写入 Shared Memory，由其他线程继续合并。

使用 Shared Memory 时需要注意：

- 正确同步线程。
- 避免不必要的数据复制。
- 控制 Shared Memory 使用量。
- 注意 Shared Memory Bank Conflict。

### 6.3 Global Memory

Global Memory 是 GPU 上容量较大的设备内存。

向量检索中的数据库向量通常存储在 Global Memory 中。

例如，对于包含 $N$ 个向量、每个向量维度为 $D$ 的 FP32 数据集，其理论存储空间为：

$$
MemorySize=N\times D\times sizeof(float)
$$

由于：

$$
sizeof(float)=4\text{ bytes}
$$

因此：

$$
MemorySize=4ND\text{ bytes}
$$

Global Memory 容量较大，但其访问延迟相对较高。

在实际优化中，应重点关注：

- Memory Coalescing。
- 数据访问连续性。
- 数据重用。
- Global Memory 带宽。
- H2D 和 D2H 数据传输开销。

## 7. CUDA Kernel Launch

CUDA Kernel 通常通过以下方式启动：

```cpp
kernel<<<grid_size, block_size>>>(arguments);
```

其中：

- `grid_size`：Grid 的大小。
- `block_size`：每个 Block 的线程数量。
- `arguments`：传递给 Kernel 的参数。

例如：

```cpp
int block_size = 128;
int grid_size = (N + block_size - 1) / block_size;

vector_add<<<grid_size, block_size>>>(A, B, C, N);
```

Kernel Launch 本身并不意味着 GPU 已经完成计算。

在默认 CUDA Stream 中，Kernel Launch 通常是异步提交的，CPU 可以在 GPU 执行 Kernel 的同时继续执行后续工作。

因此，CPU 端的提交时间不能直接代表 GPU Kernel 的实际执行时间。

### 7.1 Kernel 错误检查

CUDA Kernel Launch 后，可以检查启动阶段的错误：

```cpp
kernel<<<grid_size, block_size>>>(arguments);

cudaError_t status = cudaGetLastError();

if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
}
```

如果需要确认 Kernel 执行是否已经完成，并检查执行期间的错误，可以使用：

```cpp
cudaError_t status = cudaDeviceSynchronize();

if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
}
```

需要区分：

- `cudaGetLastError()`：检查此前记录的 CUDA 错误状态。
- `cudaDeviceSynchronize()`：等待设备上的相关工作完成，并报告执行期间的错误。

在性能测试中，不应随意在每次 Kernel Launch 后插入全设备同步，因为这可能改变原本的异步执行行为。

## 8. CUDA 同步机制

CUDA 提供不同范围的同步机制。

### 8.1 Block 内同步

常见的同步函数：

```cpp
__syncthreads();
```

它用于同步同一个 Block 内的线程。

典型使用场景：

1. 多个线程写入 Shared Memory。
2. 所有相关线程完成写入。
3. 执行 `__syncthreads()`。
4. 线程继续读取 Shared Memory。

例如：

```cpp
__shared__ float shared_data[128];

int tid = threadIdx.x;

shared_data[tid] = input[tid];

__syncthreads();

// All participating threads can now read shared_data.
```

使用时必须确保同一个 Block 中所有需要参与该同步点的线程都能够到达同步位置，否则可能出现错误或未定义行为。

### 8.2 Warp 内同步

Warp 内线程可以使用 Warp-level Primitive 进行协作。

例如：

```cpp
__shfl_down_sync(mask, value, offset);
```

它可以在 Warp 内交换线程寄存器中的数据，常用于 Warp Reduction。

相较于通过 Shared Memory 进行数据交换，Warp-level Primitive 在适用场景下可以减少部分内存访问和同步开销。

### 8.3 Grid 级同步

普通 CUDA Kernel 中，不能直接假设不同 Block 可以通过 `__syncthreads()` 进行同步。

`__syncthreads()` 只负责 Block 内同步。

如果不同 Block 之间需要全局协作，通常可以：

- 使用多个 Kernel Launch，并利用 Stream 中的执行顺序。
- 使用支持 Cooperative Groups 的协作式 Kernel。
- 采用其他经过正确设计的全局协调方案。

对于本项目，初期优先采用多个 Kernel 阶段完成全局计算与结果合并，避免引入不必要的复杂同步机制。

## 9. CUDA 并行执行与向量检索的联系

理解 CUDA 编程模型后，可以将其应用到向量检索任务。

假设数据库包含：

$$
X\in\mathbb{R}^{N\times D}
$$

查询向量为：

$$
q\in\mathbb{R}^{D}
$$

需要计算查询向量与数据库中每个向量之间的距离：

$$
dist_i=\sum_{j=0}^{D-1}(X_{i,j}-q_j)^2
$$

一共有 $N$ 个距离计算任务，每个任务需要处理 $D$ 个维度。

### 9.1 一种基础并行映射

可以让一个 CUDA Thread 负责一个数据库向量的距离计算。

例如：

- 一个 Thread 负责一个向量。
- 一个 Block 包含多个 Thread。
- 一个 Grid 包含多个 Block。
- 每个 Thread 循环处理该向量的所有维度。

这种方式实现简单，适合作为基础版本。

但它并不是唯一方案。

### 9.2 后续可以研究的并行映射

随着向量维度和 Batch Size 增加，可以考虑不同的线程映射方式：

| 并行方式 | 任务分配 | 主要研究问题 |
|---|---|---|
| Thread-per-Vector | 一个线程负责一个向量 | 寄存器压力、循环开销 |
| Warp-per-Vector | 一个 Warp 合作处理一个向量 | Warp Reduction、数据访问 |
| Block-per-Vector | 一个 Block 合作处理一个向量 | Shared Memory、同步开销 |
| 多查询并行 | 多个查询共享数据库数据 | 数据复用、内存访问效率 |

具体选择需要根据以下因素进行实验：

- 数据库规模 $N$。
- 向量维度 $D$。
- 查询 Batch Size $B$。
- Top-K 参数 $K$。
- 数据存储布局。
- GPU 显存带宽。
- Kernel Launch 开销。

不能仅凭线程数量或 Occupancy 判断哪种映射更好。

## 10. 本项目后续研究重点

基于当前 CUDA 编程模型，后续重点研究以下问题：

### 10.1 Thread Block Size

比较不同 Block Size 对 Kernel 性能的影响。

候选配置：

$$
BlockSize\in\{64,128,256,512\}
$$

主要观察：

- Kernel Latency。
- Occupancy。
- Register 使用量。
- Warp 数量。
- Global Memory 访问效率。

### 10.2 Warp Reduction

在向量距离计算中，多个线程可以分别处理不同维度的差值平方：

$$
v_j=(X_{i,j}-q_j)^2
$$

然后通过并行 Reduction 得到：

$$
dist_i=\sum_{j=0}^{D-1}v_j
$$

需要研究：

- Warp Shuffle。
- Shared Memory Reduction。
- 不同维度下的线程分配。
- 非 2 的整数次幂维度的处理。
- 浮点累加误差。

### 10.3 Memory Coalescing

研究不同数据布局下，Warp 内线程访问 Global Memory 的效率。

重点比较：

- Array of Structures（AoS）。
- Structure of Arrays（SoA）。
- 不同线程映射方式。
- 不同向量维度。

### 10.4 Occupancy 与资源使用

通过 Nsight Compute 等性能分析工具观察：

- Registers Per Thread。
- Shared Memory Per Block。
- Active Warps。
- Occupancy。
- Memory Throughput。

分析线程配置与硬件资源之间的关系。

### 10.5 多批量查询

当 Batch Size 增加时，多个查询可能共享数据库向量数据。

因此需要研究：

- 多查询并行执行。
- 数据重用。
- Kernel Launch 开销。
- H2D 数据传输。
- GPU Memory Bandwidth。
- 不同 Batch Size 下的执行策略。

## 11. 核心知识总结

本篇学习笔记建立了 CUDA 编程模型的基础认识：

1. CUDA 使用 Grid、Block 和 Thread 组织并行任务。
2. Warp 通常包含 32 个线程，是重要的调度与执行单位。
3. SIMT 允许多个线程执行相同指令并处理不同数据。
4. SM 是执行 Thread Block 的核心硬件单元。
5. Register、Shared Memory 和 Global Memory 具有不同的作用范围与性能特征。
6. Occupancy 受到寄存器、Shared Memory 和线程数量等资源限制。
7. Kernel Launch 通常是异步的，不能将 CPU 提交时间直接视为 GPU 执行时间。
8. 不同 Block 之间不能依靠普通的 `__syncthreads()` 进行同步。
9. CUDA 性能优化需要结合具体工作负载和硬件资源进行实验。

## 12. 参考资料

1. NVIDIA CUDA C++ Programming Guide  
   https://docs.nvidia.com/cuda/cuda-c-programming-guide/

2. NVIDIA CUDA C++ Best Practices Guide  
   https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/

3. NVIDIA Nsight Compute Documentation  
   https://docs.nvidia.com/nsight-compute/

---

**文档状态：In Progress**

后续结合实际 CUDA Kernel 开发，继续补充 Warp Reduction、Memory Coalescing、Shared Memory 和 Occupancy 的实验结果与实践经验。

