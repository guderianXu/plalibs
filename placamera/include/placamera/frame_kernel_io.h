#pragma once

#include "placamera/frame_kernel.h"
#include "placamera/result.h"

#include <filesystem>

namespace placamera
{
    /** C++17 host entry point. The file defines the world axes, length units
     * and raster coordinates. No frame identity or image size is inferred.
     */
    Result<kernel::Frame> loadTsaiFrameKernel(const std::filesystem::path& path);
}
