
#pragma once

#include <cstddef>
#include <vector>

namespace vsearch::algorithms {

    struct Neighbor {
        std::size_t index;
        float distance;
    };

    std::vector<Neighbor> select_top_k(
        std::vector<Neighbor> candidates,
        std::size_t k
    );

}
