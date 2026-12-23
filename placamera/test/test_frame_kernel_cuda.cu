#include <placamera/frame_kernel.h>
#include <placamera/frame_kernel_io.h>
#include "result_assertions.h"

#include <cuda_runtime.h>

namespace frame_kernel_cuda_test
{
    using namespace placamera::kernel;

    struct Sample
    {
        Point2 pixel;
        Vec3 direction;
        Status status;
    };

    __global__ void evaluateFrame(Frame frame, Sample* samples)
    {
        const int i = threadIdx.x;
        const Point2 input{0.5 + 255.875*(i%9), 0.5 + 255.875*(i/9)};
        Sample s{};
        s.status = unproject(frame, input, s.direction);
        if (s.status == Status::Ok)
            s.status = projectDirection(frame, s.direction, s.pixel);
        samples[i] = s;
    }

    void checkFrame(const Frame& frame)
    {
        Sample samples[81]{};
        Sample* device = nullptr;
        PT_ASSERT_EQ(cudaMalloc(&device, sizeof(samples)), cudaSuccess);
        evaluateFrame<<<1, 81>>>(frame, device);
        const auto launch = cudaGetLastError();
        const auto copy = cudaMemcpy(samples, device, sizeof(samples), cudaMemcpyDeviceToHost);
        const auto release = cudaFree(device);
        PT_ASSERT_EQ(launch, cudaSuccess);
        PT_ASSERT_EQ(copy, cudaSuccess);
        PT_ASSERT_EQ(release, cudaSuccess);
        for (int i = 0; i < 81; ++i)
        {
            PT_SCOPED_TRACE(i);
            const Point2 p{0.5 + 255.875*(i%9), 0.5 + 255.875*(i/9)};
            Vec3 cpu{};
            PT_ASSERT_EQ(unproject(frame, p, cpu), Status::Ok);
            PT_ASSERT_EQ(samples[i].status, Status::Ok);
            PT_EXPECT_NEAR(samples[i].direction.x, cpu.x, 2e-14);
            PT_EXPECT_NEAR(samples[i].direction.y, cpu.y, 2e-14);
            PT_EXPECT_NEAR(samples[i].direction.z, cpu.z, 2e-14);
            PT_EXPECT_NEAR(samples[i].pixel.x, p.x, 1e-9);
            PT_EXPECT_NEAR(samples[i].pixel.y, p.y, 1e-9);
        }
    }

    PT_TEST(FrameKernelCuda, MatchesHostRaysAndReprojectsOnDevice)
    {
        int devices = 0;
        const auto status = cudaGetDeviceCount(&devices);
        if (status == cudaErrorNoDevice || (status == cudaSuccess && devices == 0))
            PT_SKIP("No CUDA device");
        PT_ASSERT_EQ(status, cudaSuccess);
        for (const auto file : {"physical_pinhole_01.tsai", "physical_pinhole_02.tsai",
                                "physical_equidistant_fisheye_01.tsai", "physical_equidistant_fisheye_02.tsai"})
        {
            PT_SCOPED_TRACE(file);
            const auto packed = placamera::loadTsaiFrameKernel(std::filesystem::path(PLACAMERA_TSAI_FIXTURE_DIR) / file);
            PLACAMERA_ASSERT_OK(packed);
            checkFrame(packed.value());
        }

        Frame frame{};
        frame.lens.fx = 2400;
        frame.lens.fy = 2000;
        frame.lens.cx = 1024;
        frame.lens.cy = 1024;
        frame.lens.mapping = Mapping::ObservedToIdeal;
        auto& d = frame.lens.brown;
        d.field = Field::FixedDirection;
        d.aspect = 1.2;
        d.offsetX = -0.6/d.aspect;
        d.offsetY = 0.8;
        d.p1 = 0.001;
        d.p2 = -0.002;
        d.k1 = -0.02;
        checkFrame(frame);
        frame.lens.mapping = Mapping::IdealToObserved;
        d.field = Field::OpenCv;
        checkFrame(frame);
    }
}
