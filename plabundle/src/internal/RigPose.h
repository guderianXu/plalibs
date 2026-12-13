#pragma once

#include <placamera/types.h>

#include <array>

namespace plabundle::internal
{
    bool applyRigPoseDelta(placamera::RotationMatrix* rotation,
                           placamera::Vector3* center,
                           const std::array<double, 6>& delta) noexcept;
} // namespace plabundle::internal
