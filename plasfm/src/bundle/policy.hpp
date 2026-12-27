#pragma once

#include "plasfm/bundle/frame_bundle.hpp"
#include "plasfm/options.hpp"

#include <algorithm>

namespace plasfm::bundle::detail
{
using Mask = plabundle::IntrinsicParameterMask;

inline bool hasParameters(const Mask& mask)
{
    return std::any_of(mask.begin(), mask.end(), [](bool flag) { return flag; });
}

// PlaBundle accepts K1 alone for a trusted fixed focal length. All other
// nonempty selections require focal refinement; never widen a caller's mask.
inline bool validMask(const Mask& mask)
{
    using Parameter = plabundle::IntrinsicParameter;
    return !hasParameters(mask) || mask[static_cast<std::size_t>(Parameter::FocalLength)] ||
           (mask[static_cast<std::size_t>(Parameter::RadialK1)] && std::count(mask.begin(), mask.end(), true) == 1);
}

bool respectsMask(const placamera::FramePinholeNumericState& before,
                  const placamera::FramePinholeNumericState& after, const Mask& mask);

// Registered and pending images must use the same sensor in the next resection.
bool applyCalibration(std::vector<ImageInput>& images, const FrameBundleResult& solution);

inline void configureCalibration(FrameBundleOptions& settings, const Options& options,
                                 std::optional<Mask> previous = std::nullopt)
{
    settings.refineSharedIntrinsics = false;
    switch (options.intrinsicPolicy)
    {
    case IntrinsicPolicy::Fixed:
        settings.intrinsicMask = Mask{};
        break;
    case IntrinsicPolicy::Mask:
        settings.intrinsicMask = options.intrinsicMask;
        break;
    case IntrinsicPolicy::Adaptive:
        settings.adaptiveCalibrationMask = previous.value_or(Mask{});
        break;
    case IntrinsicPolicy::Automatic:
        settings.adaptiveCalibrationMask = previous;
        settings.refineSharedIntrinsics = !previous && options.refineSharedIntrinsics;
        break;
    }
}

inline bool focalMayChange(const Options& options)
{
    return options.intrinsicPolicy != IntrinsicPolicy::Fixed &&
           (options.intrinsicPolicy != IntrinsicPolicy::Mask ||
            options.intrinsicMask[static_cast<std::size_t>(plabundle::IntrinsicParameter::FocalLength)]);
}
} // namespace plasfm::bundle::detail
