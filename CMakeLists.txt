cmake_minimum_required(VERSION 3.25)    #指定项目要求的cmake最低版本

project(VectorSearchEngine LANGUAGES CXX CUDA)  #声明项目名称和使用的两种编程语言

set(CMAKE_CXX_STANDARD 17)  #项目使用c++17
set(CMAKE_CXX_STANDARD_REQUIRED ON) #要求编译器使用制定标准
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17) #设置cuda标准
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_ARCHITECTURES 89)    #指定cuda架构，为 Compute Capability 8.9 的 GPU 生成相应设备代码

find_package(CUDAToolkit REQUIRED)  #查找 CUDA Toolkit，并加载其中的相关依赖信息

add_executable(cuda_distance_validation
    src/main.cpp
    src/cuda/distance_kernel.cu
)   #创建一个名为cuda_distance_validation的可执行目标，目标由下面两个源文件组成

target_include_directories(cuda_distance_validation
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)   #设置头文件搜索路径

target_link_libraries(cuda_distance_validation
    PRIVATE
        CUDA::cudart
)   #指定链接依赖

set_target_properties(cuda_distance_validation PROPERTIES
    CUDA_ARCHITECTURES 89
)   #给指定目标设置属性

if(MSVC)
    target_compile_options(cuda_distance_validation PRIVATE
        "$<$<COMPILE_LANGUAGE:CXX>:/W4>"
        "$<$<COMPILE_LANGUAGE:CXX>:/permissive->"
    )
endif() #只有在MSVC编译器时才执行其中的设置