#pragma once

#include "placamera/frame_camera.h"
#include "placamera/frame_kernel.h"

#include <cmath>

namespace placamera::internal
{
    inline kernel::Brown kernelBrown(const BrownConradyDistortion& d) noexcept
    {
        kernel::Brown b;
        b.k1 = d.radialK1;
        b.k2 = d.radialK2;
        b.k3 = d.radialK3;
        b.k4 = d.radialK4;
        b.p1 = d.tangentialP1;
        b.p2 = d.tangentialP2;
        b.p3 = d.tangentialP3;
        b.p4 = d.tangentialP4;
        b.affineX = d.affineX;
        b.affineY = d.affineY;
        if (d.fixedDirection)
        {
            b.field = kernel::Field::FixedDirection;
            b.aspect = d.fixedDirection->aspect;
            b.offsetX = -std::sin(d.fixedDirection->phiRadians) / b.aspect;
            b.offsetY = std::cos(d.fixedDirection->phiRadians);
        }
        else if (d.tangentialConvention == BrownTangentialConvention::Metashape)
            b.field = kernel::Field::Metashape;
        return b;
    }
}
