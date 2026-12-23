#include "placamera/frame_kernel_io.h"

#include "placamera/frame_kernel_adapter.h"
#include "placamera/tsai.h"

namespace placamera
{
    Result<kernel::Frame> loadTsaiFrameKernel(const std::filesystem::path& path)
    {
        const auto geometry = loadTsaiFramePinhole(path, CameraDefinitionId("tsai"), FrameId("world"));
        if (!geometry)
            return Result<kernel::Frame>::failure(geometry.error());
        return makeFrameKernel(geometry.value());
    }
}
