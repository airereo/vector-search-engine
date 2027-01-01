
#include "vsearch/search/brute_force_search.hpp"

#include "test_check.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <limits>

using vsearch::core::VectorDataset;
using vsearch::search::brute_force_search;

int main() {
    {
        VectorDataset dataset(5, 2);

        const float values[5][2] = {
            {0.0f, 0.0f},
            {1.0f, 1.0f},
            {2.0f, 2.0f},
            {3.0f, 3.0f},
            {4.0f, 4.0f}
        };

        for (std::size_t i = 0; i < 5; ++i) {
            for (std::size_t j = 0; j < 2; ++j) {
                dataset[i][j] = values[i][j];
            }
        }

        const std::vector<float> query = { 1.1f, 1.1f };

        const auto result = brute_force_search(dataset, query, 3);

        CHECK(result.size() == 3);

        CHECK(result[0].index == 1);
        CHECK(std::fabs(result[0].distance - 0.02f) < 1e-6f);

        CHECK(result[1].index == 2);
        CHECK(std::fabs(result[1].distance - 1.62f) < 1e-6f);

        CHECK(result[2].index == 0);
        CHECK(std::fabs(result[2].distance - 2.42f) < 1e-6f);
    }

    {
        VectorDataset dataset(3, 2);

        dataset[0][0] = 1.0f;
        dataset[0][1] = 1.0f;

        dataset[1][0] = 2.0f;
        dataset[1][1] = 2.0f;

        dataset[2][0] = 3.0f;
        dataset[2][1] = 3.0f;

        const std::vector<float> query = { 1.0f, 1.0f };

        const auto result = brute_force_search(dataset, query, 1);

        CHECK(result.size() == 1);
        CHECK(result[0].index == 0);
        CHECK(std::fabs(result[0].distance) < 1e-6f);
    }

    {
        VectorDataset dataset(2, 2);

        dataset[0][0] = 1.0f;
        dataset[0][1] = 0.0f;

        dataset[1][0] = 0.0f;
        dataset[1][1] = 1.0f;

        const std::vector<float> query = { 0.0f, 0.0f };

        const auto result = brute_force_search(dataset, query, 5);

        CHECK(result.size() == 2);

        CHECK(result[0].index == 0);
        CHECK(result[1].index == 1);
    }

    {
        VectorDataset dataset(2, 2);

        const std::vector<float> query = { 1.0f, 1.0f };

        const auto result = brute_force_search(dataset, query, 0);

        CHECK(result.empty());
    }

    {
        VectorDataset dataset(2, 2);

        const std::vector<float> query = { 1.0f, 1.0f, 1.0f };

        bool dimension_error_caught = false;

        try {
            brute_force_search(dataset, query, 1);
        }
        catch (const std::invalid_argument&) {
            dimension_error_caught = true;
        }

        CHECK(dimension_error_caught);
    }

    {
        VectorDataset dataset(0, 2);

        const std::vector<float> query = { 1.0f, 1.0f };

        const auto result = brute_force_search(dataset, query, 3);

        CHECK(result.empty());
    }

    {
        VectorDataset dataset(2, 2);
        dataset[0][0] = 1.0f;
        dataset[0][1] = 2.0f;

        const std::vector<float> query = {
            std::numeric_limits<float>::quiet_NaN(),
            1.0f
        };

        bool caught = false;

        try {
            brute_force_search(dataset, query, 1);
        }
        catch (const std::invalid_argument&) {
            caught = true;
        }

        CHECK(caught);
    }

    {
        VectorDataset dataset(2, 2);

        const std::vector<float> query = {
            1.0f,
            std::numeric_limits<float>::infinity()
        };

        bool caught = false;

        try {
            brute_force_search(dataset, query, 1);
        }
        catch (const std::invalid_argument&) {
            caught = true;
        }

        CHECK(caught);
    }

    {
        VectorDataset dataset(1, 1);
        dataset[0][0] = 3.0e20f;

        const std::vector<float> query = { 0.0f };

        bool caught = false;

        try {
            brute_force_search(dataset, query, 1);
        }
        catch (const std::overflow_error&) {
            caught = true;
        }

        CHECK(caught);
    }

    std::cout << "Brute-force Search tests: PASS\n";

    return 0;
}
