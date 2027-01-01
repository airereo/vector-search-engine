
#include "vsearch/search/brute_force_search.hpp"

#include "vsearch/algorithms/distance.hpp"

#include <stdexcept>
#include <utility>

namespace vsearch::search {

    std::vector<algorithms::Neighbor> brute_force_search(
        const core::VectorDataset& dataset,
        const std::vector<float>& query,
        std::size_t k
    ) {
        if (query.size() != dataset.dimension()) {
            throw std::invalid_argument(
                "Query dimension does not match dataset dimension"
            );
        }

        if (k == 0 || dataset.size() == 0) {
            return {};
        }

        std::vector<algorithms::Neighbor> candidates;
        candidates.reserve(dataset.size());

        for (std::size_t i = 0; i < dataset.size(); ++i) {
            const float distance = algorithms::l2_squared(
                query.data(),
                dataset[i],
                dataset.dimension()
            );

            candidates.push_back({
                i,
                distance
                });
        }

        return algorithms::select_top_k(
            std::move(candidates),
            k
        );
    }

}
