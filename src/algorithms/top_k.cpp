
#include "vsearch/algorithms/top_k.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vsearch::algorithms {

    std::vector<Neighbor> select_top_k(
        std::vector<Neighbor> candidates,
        std::size_t k
    ) {
        if (k == 0) {
            return {};
        }

        for (const Neighbor& candidate : candidates) {
            if (!std::isfinite(candidate.distance)) {
                throw std::invalid_argument(
                    "Candidate distance must be finite"
                );
            }
        }

        if (k >= candidates.size()) {
            std::sort(
                candidates.begin(),
                candidates.end(),
                [](const Neighbor& a, const Neighbor& b) {
                    if (a.distance != b.distance) {
                        return a.distance < b.distance;
                    }

                    return a.index < b.index;
                }
            );

            return candidates;
        }

        std::partial_sort(
            candidates.begin(),
            candidates.begin() + k,
            candidates.end(),
            [](const Neighbor& a, const Neighbor& b) {
                if (a.distance != b.distance) {
                    return a.distance < b.distance;
                }

                return a.index < b.index;
            }
        );

        candidates.resize(k);

        return candidates;
    }

}
