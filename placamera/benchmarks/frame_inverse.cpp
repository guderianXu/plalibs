#include <placamera/frame_numeric_state.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>

int main()
{
    using namespace placamera;
    const FrameId world("benchmark");
    auto definition =
        FramePinholeDefinition::create(CameraDefinitionId("lens"), {500, 500, 500, 300}, {},
                                       PixelConvention::PixelCenter, world, false, FrameProjectionModel::Fisheye);
    auto state = FramePinholeNumericState::fromModel(
        FramePinholeModel::create(CameraInstanceId("camera"), ImageId("image"), definition, {1000, 600},
                                  Pose::create(world, {}, {1, 0, 0, 0, 1, 0, 0, 0, 1})));
    const char* labels[]{"ideal", "radial", "radial+tangential"};
    for (int mode = 0; mode < 3; ++mode)
    {
        BrownConradyDistortion distortion{};
        if (mode != 0)
        {
            distortion = {-0.05, 0.005, -0.0007, mode == 2 ? 0.0001 : 0.0, 0.0, 0.0001};
        }
        state.setDistortion(distortion);
        std::array<double, 5> times{};
        double checksum = 0;
        for (auto& elapsed : times)
        {
            const auto start = std::chrono::steady_clock::now();
            for (int y = 0; y < 600; y += 2)
            {
                for (int x = 0; x < 1000; x += 2)
                {
                    auto ray = state.imageToImagingLocus({double(x), double(y)});
                    if (!ray)
                    {
                        std::cerr << ray.message() << '\n';
                        return 1;
                    }
                    checksum += ray.value().direction[2];
                }
            }
            elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        }
        std::sort(times.begin(), times.end());
        std::cout << labels[mode] << " 150000 rays median_ms=" << times[2] << " checksum=" << checksum << '\n';
    }
}
