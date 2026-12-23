#pragma once

#include "placamera/frame_kernel.h"
#include "placamera/frame_numeric_state.h"

namespace placamera
{
    /** Snapshot static perspective or equidistant geometry for CPU and device use.
     * Unsupported projections and rolling shutter are reported explicitly.
     */
    Result<kernel::Frame> makeFrameKernel(const FramePinholeGeometry& geometry);
    Result<kernel::Frame> makeFrameKernel(const FramePinholeModel& model);
    Result<kernel::Frame> makeFrameKernel(const FramePinholeNumericState& state);
}
