
#include "vsearch/algorithms/top_k.hpp"

#include "test_check.hpp"
#include <iostream>
#include <vector>
#include <limits>
#include <stdexcept>

using vsearch::algorithms::Neighbor;
using vsearch::algorithms::select_top_k;

int main() {
    {
        std::vector<Neighbor> candidates = {
            {0, 9.0f},
            {1, 2.0f},
            {2, 7.0f},
            {3, 1.0f},
            {4, 5.0f},
            {5, 3.0f},
            {6, 8.0f},
            {7, 4.0f}
        };

        const auto result = select_top_k(candidates, 3);

        CHECK(result.size() == 3);

        CHECK(result[0].index == 3);
        CHECK(result[0].distance == 1.0f);

        CHECK(result[1].index == 1);
        CHECK(result[1].distance == 2.0f);

        CHECK(result[2].index == 5);
        CHECK(result[2].distance == 3.0f);
    }

    {
        std::vector<Neighbor> candidates = {
            {0, 9.0f},
            {1, 2.0f},
            {2, 7.0f}
        };

        const auto result = select_top_k(candidates, 1);

        CHECK(result.size() == 1);
        CHECK(result[0].index == 1);
        CHECK(result[0].distance == 2.0f);
    }

    {
        std::vector<Neighbor> candidates = {
            {0, 3.0f},
            {1, 1.0f},
            {2, 2.0f}
        };

        const auto result = select_top_k(candidates, 5);

        CHECK(result.size() == 3);
        CHECK(result[0].index == 1);
        CHECK(result[1].index == 2);
        CHECK(result[2].index == 0);
    }

    {
        std::vector<Neighbor> candidates = {
            {0, 3.0f},
            {1, 1.0f}
        };

        const auto result = select_top_k(candidates, 0);

        CHECK(result.empty());
    }

    {
        std::vector<Neighbor> candidates = {
            {5, 1.0f},
            {2, 1.0f},
            {8, 1.0f},
            {1, 2.0f}
        };

        const auto result = select_top_k(candidates, 3);

        CHECK(result.size() == 3);

        CHECK(result[0].index == 2);
        CHECK(result[1].index == 5);
        CHECK(result[2].index == 8);
    }

    {
        std::vector<Neighbor> candidates;

        const auto result = select_top_k(candidates, 3);

        CHECK(result.empty());
    }

    {
        std::vector<Neighbor> candidates = {
            {0, 1.0f},
            {1, std::numeric_limits<float>::quiet_NaN()}
        };

        bool caught = false;

        try {
            select_top_k(candidates, 1);
        }
        catch (const std::invalid_argument&) {
            caught = true;
        }

        CHECK(caught);
    }
    {
        std::vector<Neighbor> candidates = {
            {0, 1.0f},
            {1, std::numeric_limits<float>::quiet_NaN()}
        };

        bool caught = false;

        try {
            select_top_k(candidates, 1);
        }
        catch (const std::invalid_argument&) {
            caught = true;
        }

        CHECK(caught);
    }

    {
        std::vector<Neighbor> candidates = {
            {0, 1.0f},
            {1, std::numeric_limits<float>::infinity()}
        };

        bool caught = false;

        try {
            select_top_k(candidates, 1);
        }
        catch (const std::invalid_argument&) {
            caught = true;
        }

        CHECK(caught);
    }

    {
        std::vector<Neighbor> candidates = {
            {0, 1.0f},
            {1, -std::numeric_limits<float>::infinity()}
        };

        bool caught = false;

        try {
            select_top_k(candidates, 1);
        }
        catch (const std::invalid_argument&) {
            caught = true;
        }

        CHECK(caught);
    }

    {
        std::vector<Neighbor> candidates = {
            {3, 3.0f},
            {1, 1.0f},
            {2, 2.0f}
        };

        const auto result = select_top_k(candidates, 3);

        CHECK(result.size() == 3);
        CHECK(result[0].index == 1);
        CHECK(result[1].index == 2);
        CHECK(result[2].index == 3);
    }

    {
        std::vector<Neighbor> candidates = {
            {2, 2.0f},
            {0, 0.0f},
            {1, 1.0f}
        };

        const auto result = select_top_k(candidates, 10);

        CHECK(result.size() == 3);
        CHECK(result[0].index == 0);
        CHECK(result[1].index == 1);
        CHECK(result[2].index == 2);
    }

    {
        std::vector<Neighbor> candidates = {
            {5, 1.0f},
            {2, 1.0f},
            {8, 1.0f},
            {1, 2.0f}
        };

        const auto result = select_top_k(candidates, 3);

        CHECK(result.size() == 3);
        CHECK(result[0].index == 2);
        CHECK(result[1].index == 5);
        CHECK(result[2].index == 8);
    }

    {
        std::vector<Neighbor> candidates = {
            {0, 3.0f},
            {1, -1.0f},
            {2, 2.0f}
        };

        const auto result = select_top_k(candidates, 2);

        CHECK(result.size() == 2);
        CHECK(result[0].index == 1);
        CHECK(result[1].index == 2);
    }

    {
        std::vector<Neighbor> candidates;

        const auto result = select_top_k(candidates, 5);

        CHECK(result.empty());
    }

    std::cout << "Top-K tests: PASS\n";

    return 0;
}
