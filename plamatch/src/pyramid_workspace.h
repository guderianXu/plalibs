#pragma once

#include <cstddef>
#include <memory>
#include <vector>

namespace plamatch::detail
{
    enum class PyramidKind { Hct, Sift };

    struct PyramidWorkspace
    {
        explicit PyramidWorkspace(std::size_t elements);
        struct AlignedDelete
        {
            void operator()(float* p) const noexcept;
        };
        std::unique_ptr<float[], AlignedDelete> pixels;
        std::size_t capacity;
        std::vector<float> scratch;

        std::size_t bytes() const;
    };

    // Separate idle budgets. Live views must not outlast the owner.
    std::shared_ptr<PyramidWorkspace> acquirePyramidWorkspace(PyramidKind kind, std::size_t elements);
} // namespace plamatch::detail
