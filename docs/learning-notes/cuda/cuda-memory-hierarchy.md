

# CUDA 内存体系与访存优化

## 1. 基本信息

| 项目 | 内容 |
|---|---|
| 文档类型 | Learning Notes |
| 所属模块 | CUDA |
| 创建日期 | 2027-01-01 |
| 主题 | CUDA Memory Hierarchy and Memory Access Optimization |
| 关键词 | Global Memory、Shared Memory、Register、Cache、Coalescing、AoS、SoA |
| 学习状态 | In Progress |

## 2. GPU 内存体系概述

GPU 的计算性能不仅取决于 CUDA Core 的数量和计算能力，还受到数据访问效率的显著影响。

在向量检索任务中，GPU 需要不断读取数据库向量、查询向量和中间计算结果。如果数据访问效率较低，即使拥有大量计算资源，也可能无法充分发挥 GPU 的计算能力。

因此，理解 GPU 的内存层次结构是 CUDA 性能优化的重要基础。

CUDA 程序中常见的内存资源包括：

- Register
- Local Memory
- Shared Memory
- Global Memory
- Constant Memory
- Texture Memory
- L1 Cache
- L2 Cache

不同内存具有不同的容量、访问延迟、作用范围和使用方式。

## 3. CUDA 内存层次结构

### 3.1 Register

Register 是 GPU 中速度较快的线程私有存储资源。

每个 CUDA Thread 拥有自己的逻辑寄存器状态。

典型用途：

- 保存线程局部变量。
- 保存中间计算结果。
- 保存循环变量。
- 保存距离计算中的局部累加值。

例如：

```cpp
__global__ void distance_kernel(
    const float* database,
    const float* query,
    float* distances,
    int dimension
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    float sum = 0.0f;

    for (int j = 0; j < dimension; ++j) {
        float diff = database[idx * dimension + j] - query[j];
        sum += diff * diff;
    }

    distances[idx] = sum;
}
```

其中 `sum` 和 `diff` 在适当情况下可以被编译器分配到 Register。

Register 的特点：

- 线程私有。
- 访问速度快。
- 容量有限。
- 不需要线程间同步。

需要注意，CUDA 源代码中的局部变量不一定全部存储在物理 Register 中。最终分配位置由编译器决定。

当寄存器需求超过硬件资源限制时，部分数据可能被放入 Local Memory，形成 Register Spilling。

### 3.2 Local Memory

Local Memory 名称中虽然包含 Local，但它并不是独立的片上高速存储器。

它在逻辑上属于线程私有存储空间，物理上通常位于设备内存体系中，并可能经过缓存。

常见产生原因：

- Register Spilling。
- 较大的线程局部数组。
- 编译器无法将某些局部数据分配到寄存器。

Local Memory 访问可能具有较高延迟，因此应关注编译器报告的寄存器使用情况和 Spill 情况。

### 3.3 Shared Memory

Shared Memory 是同一个 Thread Block 内线程可以共享的存储资源。

它适合用于线程间数据交换和数据重用。

典型场景：

- Parallel Reduction。
- Matrix Tiling。
- 数据重排。
- 局部 Top-K。
- 多线程协作计算。

示例：

```cpp
__global__ void reduction_kernel(
    const float* input,
    float* output
) {
    __shared__ float shared_data[128];

    int tid = threadIdx.x;

    shared_data[tid] = input[tid];

    __syncthreads();

    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_data[tid] += shared_data[tid + stride];
        }

        __syncthreads();
    }

    if (tid == 0) {
        output[blockIdx.x] = shared_data[0];
    }
}
```

以上示例展示了一个基础的 Block 内 Reduction。

实际优化时，可以进一步使用 Warp Shuffle 减少部分 Shared Memory 访问和同步操作。

Shared Memory 的使用需要考虑：

- 每个 Block 的 Shared Memory 占用。
- 数据访问模式。
- Bank Conflict。
- 同步开销。
- 对 Occupancy 的影响。

### 3.4 Global Memory

Global Memory 是 GPU 上容量较大的设备内存，通常用于保存数据库向量、查询向量、距离结果和索引数据。

本项目中的数据库向量矩阵可以表示为：

$$
X\in\mathbb{R}^{N\times D}
$$

其中：

- $N$：数据库向量数量。
- $D$：每个向量的维度。

如果使用 FP32 存储，数据占用空间为：

$$
MemorySize=N\times D\times 4
$$

单位为 Bytes。

例如，假设数据库包含 1,000,000 个 128 维向量：

$$
MemorySize=10^6\times128\times4
$$

$$
MemorySize=512,000,000\text{ Bytes}
$$

约为 512 MB（十进制），或约 488.28 MiB（二进制）。

Global Memory 的访问效率会受到访存模式影响，因此连续访问、Memory Coalescing 和数据重用是重要优化方向。

### 3.5 Constant Memory

Constant Memory 适合保存由 CPU 初始化、在 Kernel 执行期间只读的数据。

当同一个 Warp 中的多个线程访问相同地址时，Constant Memory 可以利用广播机制减少重复访问。

例如，查询向量在一个 Kernel 执行期间保持不变时，可以考虑 Constant Memory。

但是否采用 Constant Memory，需要考虑：

- 数据大小是否合适。
- 线程访问地址是否一致。
- 查询向量是否需要频繁更新。
- 数据传输和初始化成本。

对于较大的查询 Batch，直接使用 Global Memory 或其他数据复用方式可能更加合适。

### 3.6 Cache

GPU 具有硬件管理的缓存层次。

主要包括：

- L1 Cache。
- L2 Cache。

Cache 可以缓存部分 Global Memory 访问的数据，减少对设备内存的重复访问。

L1 Cache 通常与 SM 相关，L2 Cache 则由 GPU 多个 SM 共享。

实际缓存行为受到架构、访问模式、编译配置和硬件策略影响。

因此，不能简单地将某个内存访问的理论延迟视为实际访问延迟。

## 4. Memory Coalescing

### 4.1 什么是 Memory Coalescing

Memory Coalescing（合并访存）是指 GPU 将同一个 Warp 中多个线程的 Global Memory 访问尽可能合并为较少的内存事务。

当 Warp 内线程访问连续或相邻的内存地址时，通常更容易实现高效的合并访存。

反之，如果线程访问的地址分散，可能需要更多内存事务，降低有效带宽。

### 4.2 连续访存示例

假设一个 Warp 包含 32 个线程，每个线程读取一个 FP32 元素：

```cpp
int idx = blockIdx.x * blockDim.x + threadIdx.x;

float value = data[idx];
```

每个线程访问一个连续元素：

$$
Address(t)=Base+4t
$$

其中 $t$ 表示 Warp 内线程索引。

32 个线程总共访问：

$$
32\times4=128\text{ Bytes}
$$

这些访问地址连续，有利于硬件合并访存。

实际产生的内存事务数量和传输粒度由 GPU 架构、对齐情况以及缓存访问路径决定，不能仅根据 128 Bytes 推断固定事务数量。

### 4.3 非连续访存示例

如果线程访问：

```cpp
float value = data[idx * stride];
```

那么相邻线程的访问地址间隔为：

$$
\Delta Address=4\times stride
$$

当 `stride` 较大时，Warp 内线程访问地址可能高度分散。

这可能增加内存事务数量，降低 Global Memory 的有效带宽。

因此，设计 CUDA Kernel 时，需要特别关注线程索引与内存地址之间的映射关系。

## 5. AoS 与 SoA 数据布局

数据布局会直接影响 CUDA 线程访问 Global Memory 的方式。

常见布局包括：

- Array of Structures（AoS）。
- Structure of Arrays（SoA）。

### 5.1 Array of Structures（AoS）

AoS 将每个向量作为一个完整对象连续存储。

假设有 $N$ 个 $D$ 维向量：

$$
X=
\begin{bmatrix}
x_{0,0}&x_{0,1}&\cdots&x_{0,D-1}\\
x_{1,0}&x_{1,1}&\cdots&x_{1,D-1}\\
\vdots&\vdots&\ddots&\vdots\\
x_{N-1,0}&x_{N-1,1}&\cdots&x_{N-1,D-1}
\end{bmatrix}
$$

在连续内存中，每个向量的所有维度依次排列。

对于 FP32 数据，元素 $X_{i,j}$ 的偏移量为：

$$
Offset(i,j)=i\times D+j
$$

对应地址：

$$
Address(i,j)=Base+4(iD+j)
$$

示例：

```cpp
std::vector<float> database(N * D);
```

访问某个向量：

```cpp
float value = database[vector_id * D + dimension_id];
```

AoS 的特点：

- 单个向量内部的数据连续。
- 适合一次处理一个完整向量。
- CPU 端实现直观。
- 当一个 Warp 中不同线程分别处理不同向量的相同维度时，访问可能出现较大的地址间隔。

### 5.2 Structure of Arrays（SoA）

SoA 将不同向量的同一维度放在一起。

对于 $N$ 个 $D$ 维向量，内存按照维度组织：

$$
X_{\text{SoA}}=
\begin{bmatrix}
x_{0,0}&x_{1,0}&\cdots&x_{N-1,0}\\
x_{0,1}&x_{1,1}&\cdots&x_{N-1,1}\\
\vdots&\vdots&\ddots&\vdots\\
x_{0,D-1}&x_{1,D-1}&\cdots&x_{N-1,D-1}
\end{bmatrix}
$$

元素 $X_{i,j}$ 的偏移量为：

$$
Offset(i,j)=j\times N+i
$$

对应地址：

$$
Address(i,j)=Base+4(jN+i)
$$

示例：

```cpp
std::vector<float> database_soa(D * N);
```

访问某个向量：

```cpp
float value = database_soa[dimension_id * N + vector_id];
```

当一个 Warp 中的线程分别处理不同向量，并且访问相同维度时：

```cpp
float value = database_soa[dimension_id * N + vector_id];
```

相邻线程访问的地址连续，有利于 Memory Coalescing。

### 5.3 AoS 与 SoA 对比

| 对比维度 | AoS | SoA |
|---|---|---|
| 内存组织 | 每个向量连续存储 | 相同维度连续存储 |
| 单个向量访问 | 连续 | 跨越不同维度区域 |
| 同一维度跨向量访问 | 地址间隔较大 | 连续 |
| CPU 单向量处理 | 通常较直观 | 可能需要跨步访问 |
| GPU Thread-per-Vector | 适合研究 | 需要考虑跨步访问 |
| GPU Warp-per-Dimension | 需要考虑访存模式 | 通常更容易合并访存 |
| 典型应用 | 通用向量存储 | 面向维度并行访问的计算 |

需要注意，AoS 和 SoA 没有绝对的性能优劣。

最终效果取决于线程映射、向量维度、Batch Size、数据访问模式以及 CPU/GPU 的数据传输成本。

## 6. 向量检索中的数据布局选择

本项目的主要计算任务是查询向量与数据库向量之间的距离计算。

给定数据库：

$$
X\in\mathbb{R}^{N\times D}
$$

查询向量：

$$
q\in\mathbb{R}^{D}
$$

需要计算：

$$
dist_i=\sum_{j=0}^{D-1}(X_{i,j}-q_j)^2
$$

### 6.1 Thread-per-Vector

一种基础映射方式是一个 Thread 负责一个数据库向量。

线程内部循环遍历全部维度：

```cpp
float sum = 0.0f;

for (int j = 0; j < D; ++j) {
    float diff = database[vector_id * D + j] - query[j];
    sum += diff * diff;
}
```

如果数据库采用 AoS 布局，单个线程读取的向量维度连续。

但同一个 Warp 内不同线程处理不同向量时，在相同循环迭代位置访问的地址间隔约为：

$$
\Delta Address=4D
$$

因此，对于较大的 $D$，需要关注 Warp 内的访存合并效率。

### 6.2 Warp-per-Vector

另一种映射方式是一个 Warp 合作处理一个数据库向量。

例如：

- Warp 内不同线程负责不同维度。
- 每个线程计算部分距离。
- Warp 内通过 Reduction 合并部分结果。

每个线程的局部计算可以表示为：

$$
s_t=
\sum_{\substack{j=t\\j<D\\j+=32}}
(X_{i,j}-q_j)^2
$$

最终距离：

$$
dist_i=\sum_{t=0}^{31}s_t
$$

对于 AoS 布局，同一个 Warp 内不同线程访问同一向量的连续维度，通常更有利于合并访存。

但是需要额外考虑：

- Warp Reduction 开销。
- 向量维度是否足够大。
- 每个 Warp 的工作量。
- 数据对齐。
- 查询向量的数据复用。

### 6.3 多查询场景

当查询 Batch Size 增加时：

$$
Q\in\mathbb{R}^{B\times D}
$$

需要计算：

$$
dist_{b,i}=
\sum_{j=0}^{D-1}(Q_{b,j}-X_{i,j})^2
$$

其中：

- $B$：查询数量。
- $N$：数据库向量数量。
- $D$：向量维度。

完整距离矩阵的逻辑规模为：

$$
B\times N
$$

如果直接存储所有距离结果，FP32 所需空间为：

$$
MemorySize=4BN\text{ Bytes}
$$

当 $B$ 和 $N$ 较大时，完整距离矩阵可能占用大量显存。

因此，后续可以研究：

- 分块计算（Tiling）。
- 分块 Top-K。
- 查询向量复用。
- 数据库向量复用。
- 距离计算与 Top-K 融合。

这也是本项目研究多批量查询负载的重要原因。

## 7. Shared Memory Bank Conflict

### 7.1 Shared Memory Bank

Shared Memory 被划分为多个 Memory Bank。

不同 Bank 可以支持并行访问，但如果多个线程在同一访问阶段访问同一个 Bank 中不同地址，可能产生 Bank Conflict。

在常见的 NVIDIA GPU Shared Memory 访问模型中，Bank 数量和访问行为需要结合具体架构与访问宽度判断。

对于 32-bit 访问，常见的 32 个 Bank 模型可以作为基础分析模型。

### 7.2 Bank Conflict 示例

假设一个 Block 中的线程访问：

```cpp
__shared__ float shared_data[32][32];

int tid = threadIdx.x;

float value = shared_data[tid][0];
```

对于 32-bit 数据，假设每个 Bank 对应一个连续的 32-bit 字。

访问 `shared_data[tid][0]` 时，不同线程访问的地址间隔为 32 个 float。

在典型的 32 Bank 映射下，这些访问可能映射到相同 Bank，从而形成 Bank Conflict。

### 7.3 Padding 优化

一种常见方法是在数组维度中添加 Padding：

```cpp
__shared__ float shared_data[32][33];
```

这样可以改变相邻行之间的 Bank 映射关系，减少某些转置访问场景下的 Bank Conflict。

但 Padding 不是所有场景都需要使用。

应该根据实际访问模式和性能分析结果决定是否采用。

## 8. GPU Memory Bandwidth

GPU 的计算性能和内存带宽共同决定 Kernel 的性能边界。

### 8.1 理论内存带宽

如果显存的数据传输速率为 $R$，总线宽度为 $W$，理论带宽可以近似表示为：

$$
Bandwidth=\frac{R\times W}{8}
$$

实际使用时，需要明确 $R$ 的单位及其定义，避免将 Gbps 和 GB/s 混淆。

### 8.2 有效带宽

对于一次 Kernel 执行：

$$
EffectiveBandwidth=
\frac{BytesTransferred}{ExecutionTime}
$$

例如，一个 Kernel 实际读取和写入总计 1 GB 数据，执行时间为 0.01 秒：

$$
EffectiveBandwidth=
\frac{1\text{ GB}}{0.01\text{ s}}
=100\text{ GB/s}
$$

这里的 BytesTransferred 应基于实际访存行为或明确的流量估算，不能简单地将逻辑数据规模等同于实际显存流量。

### 8.3 Arithmetic Intensity

Arithmetic Intensity 表示每传输一个字节数据所执行的浮点运算数量：

$$
AI=\frac{FLOPs}{BytesTransferred}
$$

单位通常为：

$$
FLOPs/Byte
$$

它可以帮助判断 Kernel 更可能受到计算能力限制，还是内存带宽限制。

对于 Roofline Model：

$$
Performance\leq
\min(PeakCompute,\ Bandwidth\times AI)
$$

其中：

- $PeakCompute$：理论峰值计算性能。
- $Bandwidth$：可用内存带宽。
- $AI$：Arithmetic Intensity。

如果 Kernel 的性能主要受到内存带宽限制，增加计算单元的利用率未必能够显著提高性能。

## 9. Host 与 Device 数据传输

CUDA 程序通常需要在 CPU Host Memory 和 GPU Device Memory 之间传输数据。

常见操作：

```cpp
cudaMemcpy(
    device_data,
    host_data,
    size_bytes,
    cudaMemcpyHostToDevice
);
```

方向包括：

- Host to Device（H2D）。
- Device to Host（D2H）。
- Device to Device（D2D）。

对于向量检索，数据库向量可能需要先从 CPU 内存传输到 GPU 显存。

如果每次查询都重复传输整个数据库，传输开销可能成为性能瓶颈。

因此，后续系统设计需要区分：

1. 数据库首次加载时间。
2. 数据库常驻 GPU 时的查询时间。
3. 查询向量传输时间。
4. 检索结果回传时间。
5. 完整 End-to-End Latency。

### 9.1 Pinned Memory

Pinned Memory（Page-Locked Host Memory）是被锁定、不允许操作系统将对应页面换出的主机内存。

它可以用于优化部分 Host 与 Device 之间的数据传输。

常见分配方式：

```cpp
cudaMallocHost(&host_data, size_bytes);
```

Pinned Memory 可以配合异步数据传输使用：

```cpp
cudaMemcpyAsync(
    device_data,
    host_data,
    size_bytes,
    cudaMemcpyHostToDevice,
    stream
);
```

但 Pinned Memory 并不是越多越好。

大量锁定主机内存可能影响操作系统的内存管理，因此应根据实际传输需求控制使用量。

## 10. 本项目的内存优化研究方向

结合向量检索的工作负载，后续重点研究以下方向。

### 10.1 AoS 与 SoA 对比实验

在相同数据库规模、向量维度和查询负载下，比较两种数据布局的性能。

主要指标：

- Kernel Latency。
- Effective Memory Bandwidth。
- End-to-End Latency。
- 不同 Batch Size 下的性能变化。

### 10.2 数据分块

当数据库规模较大时，不一定需要一次性处理全部数据库向量。

可以将数据库划分为多个 Chunk：

$$
X=X_1\cup X_2\cup\cdots\cup X_m
$$

分别计算每个 Chunk 的距离，再将局部 Top-K 结果进行合并。

需要研究：

- Chunk Size。
- 显存占用。
- 数据传输开销。
- Kernel Launch 次数。
- 局部 Top-K 与全局 Top-K 合并成本。

### 10.3 多查询数据复用

当多个查询共享同一个数据库时，可以研究数据库向量在多个查询任务之间的复用。

重点分析：

- Batch Size。
- 数据库读取量。
- 查询向量缓存。
- Global Memory 带宽。
- Cache 命中行为。

### 10.4 内存与计算融合

后续可以探索将距离计算与局部 Top-K 结合，减少中间距离矩阵的写入和读取。

目标是减少不必要的 Global Memory Traffic。

但融合也可能增加 Register 使用量、Shared Memory 使用量和 Kernel 复杂度，需要通过实验验证。

## 11. 核心知识总结

1. GPU 内存包含 Register、Local Memory、Shared Memory、Global Memory 和 Cache 等不同层次。
2. Register 是线程私有资源，Shared Memory 是 Block 内共享资源。
3. Local Memory 并不意味着物理上位于片上高速存储器。
4. Memory Coalescing 能够提高 Global Memory 访问效率。
5. AoS 和 SoA 的优劣取决于数据布局与线程访问模式。
6. Shared Memory 可以用于数据复用和线程协作，但需要关注 Bank Conflict。
7. Global Memory Bandwidth 是向量检索的重要性能约束。
8. Arithmetic Intensity 可以辅助分析计算瓶颈与内存瓶颈。
9. H2D、D2H 和 Kernel 执行时间需要分别测量。
10. 数据分块、异步传输和局部 Top-K 是后续可以研究的优化方向。

## 12. 参考资料

1. NVIDIA CUDA C++ Programming Guide  
   https://docs.nvidia.com/cuda/cuda-c-programming-guide/

2. NVIDIA CUDA C++ Best Practices Guide  
   https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/

3. NVIDIA Nsight Compute Documentation  
   https://docs.nvidia.com/nsight-compute/

4. NVIDIA CUDA Samples  
   https://github.com/NVIDIA/cuda-samples

---

**文档状态：In Progress**

后续通过实际 Kernel 实验补充 AoS/SoA、Memory Coalescing、Shared Memory Bank Conflict 和数据分块的性能对比结果。

