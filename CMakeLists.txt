cmake_minimum_required(VERSION 3.25)    #指定项目要求的cmake最低版本

project(VectorSearchEngine LANGUAGES CXX CUDA)  #声明项目名称和使用的两种编程语言

enable_testing()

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
endif() #只有在MSVC编译器时才执行其中的设置、



add_executable(test_vector_dataset
    tests/test_vector_dataset.cpp
)

target_include_directories(test_vector_dataset
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

add_library(vsearch_cpu
    src/algorithms/distance.cpp
    src/algorithms/top_k.cpp
    src/search/brute_force_search.cpp
)

target_include_directories(vsearch_cpu
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

add_executable(test_distance
    tests/test_distance.cpp
)

target_link_libraries(test_distance
    PRIVATE
        vsearch_cpu
)

add_executable(test_top_k
    tests/test_top_k.cpp
)

target_link_libraries(test_top_k
    PRIVATE
        vsearch_cpu
)

add_executable(test_brute_force_search
    tests/test_brute_force_search.cpp
)

target_link_libraries(test_brute_force_search
    PRIVATE
        vsearch_cpu
)


add_test(
    NAME vector_dataset
    COMMAND test_vector_dataset
)

add_test(
    NAME distance
    COMMAND test_distance
)

add_test(
    NAME top_k
    COMMAND test_top_k
)

add_test(
    NAME brute_force_search
    COMMAND test_brute_force_search
)