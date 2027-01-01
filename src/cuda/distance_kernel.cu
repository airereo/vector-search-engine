//负责真正实现CUDA Kernel和启动函数
#include "vsearch/cuda/distance_kernel.cuh"

#include <cuda_runtime.h>

/*
CUDA使用三级执行组织架构：Grid、Block、Thread
Grid：一次Kernel启动的全部Block
Block：一组可以协作的线程
Thread：实际执行计算的线程
*/

//Warp：通常由32个线程组成，是GPU执行和调度的重要基本单位



namespace vsearch::cuda {

    constexpr int kThreadsPerBlock = 128;   //每个Block有128个线程，一个Block含有4个Warp

    //__global__:CUDA函数修饰符，表示该函数是一个kernel，由CPU端启动，在GPU端执行

    __global__ void l2_squared_distance_kernel(
        const float* vectors,   //数据库向量的GPU内存地址
        const float* query, //查询向量的GPU内存地址
        float* distances,   //存放距离计算结果
        int vector_count,   //数据库中向量数量N
        int dimension       //每个向量的维度D
    ) {
        //blockIdx.x表示当前Block的编号
        //让一个Block负责计算一个向量的距离

        const int vector_id = blockIdx.x;   //可以直接用Block编号作为向量编号

        //threadIdx.x表示当前Thread在Block中的编号

        const int tid = threadIdx.x;    //用于确定当前线程负责该向量中的哪些维度

        if (vector_id >= vector_count) {
            return;
        }

        //CUDA Shared Memory
        /*
        几个特点：
        1.位于GPU上
        2.由同一个Block内的线程共享
        3.延迟通常低于Global Memory
        4.生命周期于对应Block的执行相关
        */
        __shared__ float partial_sums[kThreadsPerBlock];    //保存每个线程计算出的部分距离

        //初始化线程局部累加器    不断执行local_sum += diff * diff;
        float local_sum = 0.0f;

        //计算当前向量在内存中的起始位置
        const size_t base =
            static_cast<size_t>(vector_id) * dimension;

        for (int d = tid; d < dimension; d += blockDim.x) {//blockDim.x：当前Block在x维度上的线程数量

            const float diff =
                vectors[base + d] - query[d];//base用于定位数据库中当前向量的起始位置

            local_sum += diff * diff;
        }

        partial_sums[tid] = local_sum;

        //归约
        //并行归约，将计算的128个部分距离合并成一个完整距离

        //__syncthreads() 只能用于同一个 Block 内的线程同步，不能用来同步不同 Block。
        __syncthreads();

        for (int stride = blockDim.x / 2;
            stride > 0;
            stride >>= 1) {

            if (tid < stride) {
                partial_sums[tid] += partial_sums[tid + stride];
            }

            __syncthreads();
        }

        if (tid == 0) {
            distances[vector_id] = partial_sums[0];
        }
    }

} // namespace vsearch::cuda


//普通的C++ Host函数，负责配置Kernel的启动参数，并在CPU端发起GPU任务
void launch_l2_squared_distances(
    const float* device_vectors,
    const float* device_query,
    float* device_distances,
    int vector_count,
    int dimension
) {
    if (vector_count <= 0 || dimension <= 0) {
        return;
    }

    const dim3 block_size(
        vsearch::cuda::kThreadsPerBlock
    );

    const dim3 grid_size(
        static_cast<unsigned int>(vector_count)
    );

    vsearch::cuda::l2_squared_distance_kernel
        << <grid_size, block_size >> > (//Kernel启动语法 两个参数分别意味着启动多少个Thread Block和每个Thread Block有多少个线程
            device_vectors,
            device_query,
            device_distances,
            vector_count,
            dimension
            );
}