#pragma once

#include "plasfm/registration/resection.hpp"

#include <array>
#include <vector>

namespace plasfm::registration::detail
{

struct CalibratedObservation
{
    const ResectionObservation* measurement;
    placamera::Vector3 bearing; // Unit direction in camera coordinates.
};

std::vector<placamera::Pose> solveP3P(std::array<CalibratedObservation, 3> sample);

ResectionResult resectTracks(const ImageInput& image, const std::vector<ResectionObservation>& observations,
                             std::uint64_t seed, const Callbacks& callbacks = {});

} // namespace plasfm::registration::detail
