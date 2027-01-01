
#pragma once

#include "vsearch/algorithms/top_k.hpp"
#include "vsearch/core/vector_dataset.hpp"

#include <cstddef>
#include <vector>

namespace vsearch::search {

    std::vector<algorithms::Neighbor> brute_force_search(
        const core::VectorDataset& dataset,
        const std::vector<float>& query,
        std::size_t k
    );

}
