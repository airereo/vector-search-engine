#include <cuda_runtime.h>

#include "vsearch/cuda/distance_kernel.cuh"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>


//异常处理程序
//cudaError_t 是 CUDA Runtime 定义的错误状态类型。
void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " +
            cudaGetErrorString(status)
        );
    }
}


//RAII类，资源获取即初始化
//管理GPU显存
template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count)
        : ptr_(nullptr), count_(count) {

        check_cuda(
            //在GPU设备内存中申请一块连续空间
            cudaMalloc(
                //cudaMalloc要求传入的参数类型是void**，要进行显式类型转换
                reinterpret_cast<void**>(&ptr_),
                count_ * sizeof(T)
            ),
            "cudaMalloc"
        );
    }

    ~DeviceBuffer() noexcept {
        if (ptr_ != nullptr) {
            //释放显存
            cudaFree(ptr_);
        }
    }

    //禁止拷贝和赋值，GPU内存不能重复释放
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* get() noexcept {
        return ptr_;
    }

private:
    T* ptr_;
    std::size_t count_;
};


//管理CUDA Event（事件对象）
//可以被记录到CUDA Stream中
/*
用于：
1.测量GPU操作的执行时间
2.判断某个事件之前的GPU工作是否完成
3.在不同GPU操作之间进行一定的同步和依赖管理
当前项目中主要用来测量Kernel的执行时间
*/
class CudaEvent {
public:
    CudaEvent() {
        check_cuda(
            cudaEventCreate(&event_),
            "cudaEventCreate"
        );
    }

    ~CudaEvent() noexcept {
        if (event_ != nullptr) {
            //销毁CUDA event
            cudaEventDestroy(event_);
        }
    }

    //禁止复制
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    cudaEvent_t get() const noexcept {
        return event_;
    }

private:
    cudaEvent_t event_ = nullptr;
};


int main() {

    try {

        //constexpr 明确表达了：这个值不应该在运行过程中发生改变。

        constexpr int kVectorCount = 4096;  //数据库中有4096个向量
        constexpr int kDimension = 128;     //每个向量有128个维度
        constexpr int kTimingIterations = 50;   //执行50次Kernel，用于测量平均耗时

        //计算数据库所需的元素数量  这里是4096*128
        //使用 std::size_t 可以避免先进行 int 乘法时可能出现的整数溢出问题。
        const std::size_t database_size =
            static_cast<std::size_t>(kVectorCount) * kDimension;

        //创建CPU端数组
        /*
        database	    524288 个 float	    保存数据库向量
        query	        128 个 float	    保存查询向量
        cpu_distances	4096 个 float	    保存 CPU 计算结果
        gpu_distances	4096 个 float	    保存 GPU 计算结果
        */

        std::vector<float> database(database_size);
        std::vector<float> query(kDimension);

        std::vector<float> cpu_distances(kVectorCount);
        std::vector<float> gpu_distances(kVectorCount);

        //伪随机数生成器
        std::mt19937 generator(42);
        //生成服从均匀分布的float随机数
        std::uniform_real_distribution<float> distribution(
            -1.0f, 1.0f
        );

        //填充数据库和查询变量
        for (float& value : database) {
            value = distribution(generator);
        }

        for (float& value : query) {
            value = distribution(generator);
        }


        // CPU reference implementation.
        //平方欧式距离的计算过程
        //遍历向量
        for (int i = 0; i < kVectorCount; ++i) {
            //累加器
            float sum = 0.0f;
            //遍历维度
            for (int d = 0; d < kDimension; ++d) {

                //矩阵行优先存储
                //index = i * kDimension + d
                //即数据库中第 i 个向量的第 d 维，减去查询向量的第 d 维
                const float diff =
                    database[
                        static_cast<std::size_t>(i) * kDimension + d
                    ] - query[d];

                sum += diff * diff;
            }

            cpu_distances[i] = sum;
        }


        // Query CUDA device.

        int device_id = 0;

        check_cuda(
            //查询当前设备
            cudaGetDevice(&device_id),
            "cudaGetDevice"
        );

        //获取GPU属性
        cudaDeviceProp properties{};

        //把对应 GPU 的属性填入 properties
        check_cuda(
            cudaGetDeviceProperties(&properties, device_id),
            "cudaGetDeviceProperties"
        );


        // Allocate GPU memory.

        DeviceBuffer<float> device_database(database_size);
        DeviceBuffer<float> device_query(kDimension);
        DeviceBuffer<float> device_distances(kVectorCount);


        // Host to Device.把 CPU 数据复制到 GPU

        //传输数据库向量
        check_cuda(
            cudaMemcpy(
                device_database.get(),//dst
                database.data(),//src   返回vector底层连续存储区域的首地址
                database_size * sizeof(float),//count
                cudaMemcpyHostToDevice//数据传输方向
            ),
            "Copy database H2D"
        );

        //传输查询向量
        check_cuda(
            cudaMemcpy(
                device_query.get(),
                query.data(),
                kDimension * sizeof(float),
                cudaMemcpyHostToDevice
            ),
            "Copy query H2D"
        );


        // Warm-up.

        /*
        * 第一次启动涉及的额外开销：
        - CUDA Runtime 的初始化；
        - GPU 上下文相关的初始化；
        - 首次执行时的某些准备工作；
        - GPU 时钟频率和性能状态的变化。
        如果把第一次执行直接放入正式计时，测量结果可能受到这些额外因素的干扰。
        因此我们先运行一次 Kernel，让设备进入已经执行过计算的状态，再开始正式计时。
        */

        launch_l2_squared_distances(
            device_database.get(),
            device_query.get(),
            device_distances.get(),
            kVectorCount,
            kDimension
        );

        check_cuda(cudaGetLastError(), "Warm-up kernel launch");
        check_cuda(cudaDeviceSynchronize(), "Warm-up synchronization");
        //CPU等待GPU完成


        // Kernel timing.

        //创建两个CUDAEvent对象
        CudaEvent start_event;
        CudaEvent stop_event;

        //记录开始时间
        check_cuda(
            //将开始Event记录到指定的CUDA Stream中
            cudaEventRecord(start_event.get()),
            "Record start event"
        );

        for (int i = 0; i < kTimingIterations; ++i) {

            launch_l2_squared_distances(
                device_database.get(),
                device_query.get(),
                device_distances.get(),
                kVectorCount,
                kDimension
            );

            check_cuda(
                cudaGetLastError(),
                "Kernel launch"
            );
        }

        //记录结束时间
        check_cuda(
            cudaEventRecord(stop_event.get()),
            "Record stop event"
        );
        //等待Stop Event完成
        check_cuda(
            cudaEventSynchronize(stop_event.get()),
            "Synchronize stop event"
        );

        //计算两个event之间的时间
        float elapsed_ms = 0.0f;

        check_cuda(
            cudaEventElapsedTime(
                &elapsed_ms,    //接收时间差的地址
                start_event.get(),
                stop_event.get()
            ),
            "Calculate kernel time"
        );


        // Device to Host.把 GPU 计算结果复制回 CPU

        check_cuda(
            cudaMemcpy(
                gpu_distances.data(),   //dst
                device_distances.get(),     //src
                kVectorCount * sizeof(float),
                cudaMemcpyDeviceToHost
            ),
            "Copy distances D2H"
        );


        // CPU/GPU comparison.

        float max_absolute_error = 0.0f;
        int mismatch_count = 0;

        for (int i = 0; i < kVectorCount; ++i) {

            //计算CPU和GPU计算结果的绝对误差
            const float absolute_error = std::abs(
                cpu_distances[i] - gpu_distances[i]
            );

            //记录最大绝对误差
            max_absolute_error = std::max(
                max_absolute_error,
                absolute_error
            );

            //不能要求CPU和GPU浮点结果完全相等，CPU是逐维度累加，GPU是线程并发计算，浮点数有舍入误差
            //定义误差容忍范围
            //没有设置固定值是因为数值规模越大，相对误差项也会增大
            const float tolerance =
                1.0e-4f +
                1.0e-5f * std::abs(cpu_distances[i]);

            //超出容忍范围就失配
            if (absolute_error > tolerance) {
                ++mismatch_count;
            }
        }


        // Output.

        //格式统一
        std::cout << std::fixed << std::setprecision(6);

        std::cout << "\n========== Vector Search Engine ==========\n";

        std::cout << "GPU Device: "
            << properties.name << '\n';

        std::cout << "Compute Capability: "
            << properties.major << "."
            << properties.minor << '\n';

        std::cout << "Vector Count: "
            << kVectorCount << '\n';

        std::cout << "Dimension: "
            << kDimension << '\n';

        std::cout << "Threads Per Block: 128\n";

        std::cout << "Kernel Average Time: "
            << elapsed_ms / kTimingIterations
            << " ms\n";

        std::cout << "Max Absolute Error: "
            << max_absolute_error << '\n';

        std::cout << "Mismatch Count: "
            << mismatch_count << '\n';

        std::cout << "\n========== Sample Results ==========\n";

        for (int i = 0; i < 5; ++i) {

            std::cout
                << "Vector " << i
                << " | CPU: " << cpu_distances[i]
                << " | GPU: " << gpu_distances[i]
                << '\n';
        }

        std::cout << "\nCPU/GPU Consistency: "
            << (mismatch_count == 0 ? "PASS" : "FAIL")
            << '\n';

        std::cout << "==========================================\n";

        return mismatch_count == 0 ? 0 : 1;

    }
    catch (const std::exception& error) {

        std::cerr << "ERROR: " << error.what() << '\n';

        return 1;
    }
}