
#pragma once

#include <cstdlib>
#include <iostream>

#define CHECK(expression)                                      \
    do {                                                       \
        if (!(expression)) {                                   \
            std::cerr                                         \
                << "[FAILED] "                                 \
                << #expression                                 \
                << "\nFile: " << __FILE__                      \
                << "\nLine: " << __LINE__                      \
                << std::endl;                                  \
            std::exit(EXIT_FAILURE);                           \
        }                                                      \
    } while (false)
