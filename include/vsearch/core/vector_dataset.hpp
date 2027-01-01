
#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace vsearch::core {

    class VectorDataset {
    public:
        VectorDataset(std::size_t count, std::size_t dimension)
            : count_(count),
            dimension_(dimension),
            data_(checked_element_count(count, dimension), 0.0f) {}

        std::size_t size() const noexcept {
            return count_;
        }

        std::size_t dimension() const noexcept {
            return dimension_;
        }

        std::size_t element_count() const noexcept {
            return data_.size();
        }

        float* data() noexcept {
            return data_.data();
        }

        const float* data() const noexcept {
            return data_.data();
        }

        float* operator[](std::size_t index) noexcept {
            return data_.data() + index * dimension_;
        }

        const float* operator[](std::size_t index) const noexcept {
            return data_.data() + index * dimension_;
        }

        float* at(std::size_t index) {
            if (index >= count_) {
                throw std::out_of_range("Vector index out of range");
            }

            return (*this)[index];
        }

        const float* at(std::size_t index) const {
            if (index >= count_) {
                throw std::out_of_range("Vector index out of range");
            }

            return (*this)[index];
        }

    private:
        static std::size_t checked_element_count(
            std::size_t count,
            std::size_t dimension
        ) {
            if (dimension == 0) {
                throw std::invalid_argument(
                    "Vector dimension must be greater than zero"
                );
            }

            if (count > static_cast<std::size_t>(-1) / dimension) {
                throw std::length_error("Dataset size overflow");
            }

            return count * dimension;
        }

        const std::size_t count_;
        const std::size_t dimension_;
        std::vector<float> data_;
    };

}
