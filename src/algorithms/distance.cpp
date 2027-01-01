
#include "vsearch/algorithms/distance.hpp"

#include <cmath>
#include <stdexcept>

namespace vsearch::algorithms {

    float l2_squared(
        const float* a,
        const float* b,
        std::size_t dimension
    ) {
        if (a == nullptr || b == nullptr) {
            throw std::invalid_argument(
                "Input vector pointer must not be null"
            );
        }

        if (dimension == 0) {
            throw std::invalid_argument(
                "Vector dimension must be greater than zero"
            );
        }

        float sum = 0.0f;

        for (std::size_t i = 0; i < dimension; ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
                throw std::invalid_argument(
                    "Input vector contains a non-finite value"
                );
            }

            const float diff = a[i] - b[i];
            const float squared = diff * diff;
            sum += squared;

            if (!std::isfinite(sum)) {
                throw std::overflow_error(
                    "Squared L2 distance overflow"
                );
            }
        }

        return sum;
    }

}
