#include <placamera/frame_kernel_adapter.h>
#include <placamera/tsai.h>
#include "result_assertions.h"

#include <cmath>
#include <sstream>

namespace
{
    using namespace placamera;

    // Unequal focal lengths distinguish the physical radius from the normalized ray radius.
    constexpr auto Pinhole = R"(VERSION_4
PINHOLE
fu = 12
fv = 10
cu = 5
cv = 4
u_direction = 1 0 0
v_direction = 0 1 0
w_direction = 0 0 1
C = 0 0 0
R = 1 0 0 0 1 0 0 0 1
pitch = 0.01
BrownConrady
xp = 0.03
yp = -0.02
k1 = -0.0002
k2 = 0.000003
k3 = -0.00000001
p1 = 0.0001
p2 = -0.000002
phi = 0.7
)";

    auto readPinhole(const std::string& text)
    {
        std::istringstream input(text);
        return readTsaiFramePinhole(input, CameraDefinitionId("pinhole"), FrameId("world"));
    }

    PT_TEST(FixedDirectionTsai, UsesMillimetreRadiusAndPreservesTheLensOnExport)
    {
        auto geometry = readPinhole(Pinhole);
        for (int pass = 0; pass < 2; ++pass)
        {
            PLACAMERA_ASSERT_OK(geometry);
            const auto& def = geometry.value().definition;
            PT_EXPECT_EQ(def->pixelConvention(), PixelConvention::PixelCenter);
            PT_EXPECT_EQ(def->projectionModel(), FrameProjectionModel::Perspective);
            const auto model = FramePinholeModel::create(CameraInstanceId("c"), ImageId("i"), def,
                                                         {1000, 800}, geometry.value().pose);
            const auto state = FramePinholeNumericState::fromModel(model);
            const auto packed = makeFrameKernel(state);
            PLACAMERA_ASSERT_OK(packed);
            PT_EXPECT_EQ(packed->firstPixelCenter, 0.0);
            for (ImageCoordinate image : {ImageCoordinate{503, 398}, {0, 0}, {999, 799}, {103.25, 600.5}})
            {
                const double x = (image.sample - 503) * 0.01;
                const double y = (image.line - 398) * 0.01;
                const double q = x*x + y*y;
                const double scale = 1 - 0.0002*q + 0.000003*q*q - 1e-8*q*q*q;
                const double d = 0.0001*q - 0.000002*q*q;
                const double a = (x*scale - d*std::sin(0.7)) / 12;
                const double b = (y*scale + d*std::cos(0.7)) / 10;
                kernel::Vec3 ray{};
                PT_ASSERT_EQ(kernel::unproject(*packed, {image.sample, image.line}, ray), kernel::Status::Ok);
                PT_EXPECT_NEAR(ray.x / ray.z, a, 1e-14);
                PT_EXPECT_NEAR(ray.y / ray.z, b, 1e-14);
                kernel::Point2 pixel{};
                PT_ASSERT_EQ(kernel::project(*packed, {a, b, 1}, pixel), kernel::Status::Ok);
                PT_EXPECT_NEAR(pixel.x, image.sample, 1e-9);
                PT_EXPECT_NEAR(pixel.y, image.line, 1e-9);
                const auto plane = def->undistortPixel(image);
                PLACAMERA_ASSERT_OK(plane);
                PT_EXPECT_NEAR(plane.value()[0], a, 1e-14);
                PT_EXPECT_NEAR(plane.value()[1], b, 1e-14);
                const auto projected = state.groundToImage({FrameId("world"), {a, b, 1}});
                PLACAMERA_ASSERT_OK(projected);
                PT_EXPECT_NEAR(projected.value().image.sample, image.sample, 1e-9);
                PT_EXPECT_NEAR(projected.value().image.line, image.line, 1e-9);
            }
            std::ostringstream stream;
            PLACAMERA_ASSERT_OK(writeTsaiFramePinhole(stream, geometry.value()));
            PT_EXPECT_NE(stream.str().find("BrownConrady"), std::string::npos);
            geometry = readPinhole(stream.str());
        }
    }

    PT_TEST(FixedDirectionTsai, KeepsCalibratedPlaneWhenRasterIsResampled)
    {
        const auto geometry = readPinhole(Pinhole);
        PLACAMERA_ASSERT_OK(geometry);
        const auto& def = geometry.value().definition;
        const auto scaled = def->scaledIntrinsics(CameraDefinitionId("resampled"), 0.5, 2);
        const auto original = def->undistortPixel({90, 210});
        const auto resized = scaled->undistortPixel({44.75, 420.5});
        PLACAMERA_ASSERT_OK(original);
        PLACAMERA_ASSERT_OK(resized);
        for (int i = 0; i < 2; ++i)
            PT_EXPECT_NEAR(original.value()[i], resized.value()[i], 1e-14);
        std::ostringstream stream;
        const auto result = writeTsaiFramePinhole(stream, {scaled, geometry.value().pose});
        PT_EXPECT_EQ(result.errorCode(), CameraErrorCode::UnsupportedModel);
        PT_EXPECT_TRUE(stream.str().empty());
    }

    PT_TEST(FixedDirectionTsai, RejectsMissingOrConflictingLensData)
    {
        for (const auto key : {"xp", "yp", "phi", "pitch", "p2", "k3", "BrownConrady"})
        {
            std::string text = Pinhole;
            const auto start = text.find(key);
            text.erase(start, text.find('\n', start) - start + 1);
            PT_SCOPED_TRACE(key);
            PT_EXPECT_FALSE(readPinhole(text));
        }
        for (const auto extra : {"phi = 0", "xp = nan", "TSAI", "NULL", "sat_sim_ap1 = 0",
                                 "k4 = 1", "p3 = 0.01", "u_direction = 0 1 0"})
            PT_EXPECT_FALSE(readPinhole(std::string(Pinhole) + extra + "\n"));
    }
}
