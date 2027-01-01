
#include "vsearch/algorithms/distance.hpp"

#include "test_check.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <limits>

using vsearch::algorithms::l2_squared;

int main() {
    {
        const float a[] = { 1.0f, 2.0f, 3.0f };
        const float b[] = { 4.0f, 5.0f, 6.0f };

        const float result = l2_squared(a, b, 3);

        CHECK(std::fabs(result - 27.0f) < 1e-6f);
    }

    {
        const float a[] = { 1.0f, 2.0f, 3.0f };

        const float result = l2_squared(a, a, 3);

        CHECK(std::fabs(result) < 1e-6f);
    }

    {
        const float a[] = { 0.0f, 0.0f, 0.0f };
        const float b[] = { 3.0f, 4.0f, 0.0f };

        const float result = l2_squared(a, b, 3);

        CHECK(std::fabs(result - 25.0f) < 1e-6f);
    }

    {
        bool null_pointer_caught = false;

        try {
            l2_squared(nullptr, nullptr, 3);
        }
        catch (const std::invalid_argument&) {
            null_pointer_caught = true;
        }

        CHECK(null_pointer_caught);
    }

    {
        const float a[] = { 1.0f };
        const float b[] = { 2.0f };

        bool invalid_dimension_caught = false;

        try {
            l2_squared(a, b, 0);
        }
        catch (const std::invalid_argument&) {
            invalid_dimension_caught = true;
        }

        CHECK(invalid_dimension_caught);
    }

    {
        const float a[] = {
            std::numeric_limits<float>::quiet_NaN()
        };
        const float b[] = { 1.0f };

        bool caught = false;

        try {
            vsearch::algorithms::l2_squared(a, b, 1);
        }
        catch (const std::invalid_argument&) {
            caught = true;
        }

        CHECK(caught);
    }

    {
        const float a[] = {
            std::numeric_limits<float>::infinity()
        };
        const float b[] = { 1.0f };

        bool caught = false;

        try {
            vsearch::algorithms::l2_squared(a, b, 1);
        }
        catch (const std::invalid_argument&) {
            caught = true;
        }

        CHECK(caught);
    }

    {
        const float a[] = { 3.0e20f };
        const float b[] = { 0.0f };

        bool caught = false;

        try {
            vsearch::algorithms::l2_squared(a, b, 1);
        }
        catch (const std::overflow_error&) {
            caught = true;
        }

        CHECK(caught);
    }

    std::cout << "Distance tests: PASS\n";

    return 0;
}
