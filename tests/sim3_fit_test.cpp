#include "plasfm/components/sim3_fit.hpp"

#include <array>
#include <cmath>
#include <vector>

int main()
{
    const double cosine = std::cos(0.35);
    const double sine = std::sin(0.35);
    const plasfm::components::SimilarityTransform expected{
        2.5,
        {cosine, -sine, 0.0,
         sine, cosine, 0.0,
         0.0, 0.0, 1.0},
        {4.0, -2.0, 1.5}};
    const std::vector<std::array<double, 3>> source{
        {0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 2.0, 0.0},
        {0.0, 0.0, 3.0}, {1.0, 2.0, 3.0}, {-2.0, 1.0, 0.5}};
    std::vector<plasfm::components::SimilarityCorrespondence> correspondences;
    for (std::size_t index = 0; index < source.size(); ++index)
    {
        correspondences.push_back({100 + index, source[index], expected.apply(source[index])});
    }

    const auto result = plasfm::components::fitSimilarity(correspondences);
    if (!result.succeeded || result.rms > 1.0e-10 ||
        std::abs(result.transform.scale - expected.scale) > 1.0e-10)
    {
        return 1;
    }
    for (std::size_t index = 0; index < expected.rotation.size(); ++index)
    {
        if (std::abs(result.transform.rotation[index] - expected.rotation[index]) > 1.0e-10)
        {
            return 1;
        }
    }
    for (std::size_t index = 0; index < expected.translation.size(); ++index)
    {
        if (std::abs(result.transform.translation[index] - expected.translation[index]) > 1.0e-10)
        {
            return 1;
        }
    }

    const auto degenerate = plasfm::components::fitSimilarity({{1, {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}},
                                                                {2, {0.0, 0.0, 0.0}, {2.0, 2.0, 2.0}}});
    if (degenerate.succeeded)
    {
        return 1;
    }
    return 0;
}
