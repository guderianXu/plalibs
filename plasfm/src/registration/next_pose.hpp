#pragma once

#include "plasfm/registration/incremental.hpp"

namespace plasfm::registration::detail
{

struct NextPose
{
    EntityId imageId;
    placamera::Pose pose;
    std::size_t support;
};

// Score against one frozen reconstruction. Trials require normal support,
// while a stalled incremental pass may also use sparse, verified overlap.
std::optional<NextPose> selectNextPose(const std::vector<ImageInput>& images,
                                       const std::vector<TrackInput>& tracks,
                                       const std::vector<PointResult>& points,
                                       const std::unordered_set<EntityId>& registered,
                                       bool allowSparseRecovery, const Callbacks& callbacks = {},
                                       std::vector<RegistrationFailure>* failures = nullptr);

} // namespace plasfm::registration::detail
