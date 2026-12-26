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
    // A straight flight line leaves rotation around the line unconstrained.
    const auto line = plasfm::components::fitSimilarity({
        {1, {0, 0, 0}, {1, 2, 3}}, {2, {1, 0, 0}, {1, 4, 3}}, {3, {2, 0, 0}, {1, 6, 3}}});
    if (line.succeeded)
        return 1;
    const auto plane = plasfm::components::fitSimilarity({
        {1, {0, 0, 0}, {1, 2, 3}}, {2, {1, 0, 0}, {1, 4, 3}}, {3, {0, 1, 0}, {-1, 2, 3}}});
    if (!plane.succeeded || plane.rms > 1.0e-10)
        return 1;
    // Coordinate units do not change the rank of a camera trajectory.
    const auto small = plasfm::components::fitSimilarity({
        {1, {0, 0, 0}, {1, 2, 3}}, {2, {1e-10, 0, 0}, {1, 4, 3}}, {3, {0, 1e-10, 0}, {-1, 2, 3}}});
    if (!small.succeeded || small.rms > 1.0e-10 ||
        std::abs(small.transform.scale / 2.0e10 - 1.0) > 1.0e-10)
        return 1;
    // A camera-to-world rotation is left-multiplied. Neither translation
    // nor the scene scale belongs in the orientation.
    const auto camera = placamera::Pose::create(
        placamera::FrameId{"local"}, {1, 2, 3}, {1, 0, 0, 0, 0, -1, 0, 1, 0});
    const auto target = placamera::FrameId{"reference"};
    const auto aligned = plane.transform.applyPose(camera, target);
    const placamera::RotationMatrix expectedRotation{0, 0, 1, 1, 0, 0, 0, 1, 0};
    if (aligned.frame != target ||
        std::hypot(aligned.center[0] + 3, aligned.center[1] - 4, aligned.center[2] - 9) > 1.0e-10)
        return 1;
    for (std::size_t i = 0; i < expectedRotation.size(); ++i)
        if (std::abs(aligned.cameraToWorldRotation[i] - expectedRotation[i]) > 1.0e-10)
            return 1;
    return 0;
}
