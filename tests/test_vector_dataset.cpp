
#include "vsearch/core/vector_dataset.hpp"

#include "test_check.hpp"
#include <iostream>
#include <stdexcept>

using vsearch::core::VectorDataset;

int main() {
    VectorDataset dataset(4, 3);

    CHECK(dataset.size() == 4);
    CHECK(dataset.dimension() == 3);
    CHECK(dataset.element_count() == 12);

    float values[4][3] = {
        {1.0f, 2.0f, 3.0f},
        {4.0f, 5.0f, 6.0f},
        {7.0f, 8.0f, 9.0f},
        {10.0f, 11.0f, 12.0f}
    };

    for (std::size_t i = 0; i < dataset.size(); ++i) {
        for (std::size_t j = 0; j < dataset.dimension(); ++j) {
            dataset[i][j] = values[i][j];
        }
    }

    for (std::size_t i = 0; i < dataset.size(); ++i) {
        for (std::size_t j = 0; j < dataset.dimension(); ++j) {
            CHECK(dataset[i][j] == values[i][j]);
        }
    }

    CHECK(dataset[0][0] == 1.0f);
    CHECK(dataset[1][0] == 4.0f);
    CHECK(dataset[2][0] == 7.0f);
    CHECK(dataset[3][0] == 10.0f);

    bool out_of_range_caught = false;

    try {
        dataset.at(4);
    }
    catch (const std::out_of_range&) {
        out_of_range_caught = true;
    }

    CHECK(out_of_range_caught);

    bool invalid_dimension_caught = false;

    try {
        VectorDataset invalid_dataset(4, 0);
    }
    catch (const std::invalid_argument&) {
        invalid_dimension_caught = true;
    }

    CHECK(invalid_dimension_caught);

    std::cout << "VectorDataset tests: PASS\n";

    return 0;
}
