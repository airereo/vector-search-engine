#pragma once

void launch_l2_squared_distances(
    const float* device_vectors,
    const float* device_query,
    float* device_distances,
    int vector_count,
    int dimension
);//负责声明接口