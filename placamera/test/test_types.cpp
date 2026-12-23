#include <placamera/types.h>
#include <placamera/result.h>

#include <platest/platest.hpp>
#include <placoordinate/types/CoordinateErrors.h>

#include <limits>
#include <type_traits>

namespace
{

    using namespace placamera;

    PT_TEST(PlaCameraTypesTest, StrongIdentifiersRejectBlankValues)
    {
        PT_EXPECT_THROW(FrameId(""), placoordinate::CoordinateValidationError);
        PT_EXPECT_THROW(CameraInstanceId("   \t"), CameraValidationError);
        PT_EXPECT_EQ(FrameId("body-fixed").value(), "body-fixed");
    }

    PT_TEST(PlaCameraTypesTest, ReusesPlaCoordinateFrameAndTimeTypes)
    {
        static_assert(std::is_same_v<FrameId, placoordinate::CoordinateFrameId>);
        static_assert(std::is_same_v<TimeScale, placoordinate::TimeScale>);
        static_assert(std::is_same_v<TimeReference, placoordinate::TimeReference>);
    }

    PT_TEST(PlaCameraTypesTest, PoseAcceptsOnlyProperFiniteRotations)
    {
        const RotationMatrix identity{{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}};
        const Pose pose = Pose::create(FrameId("world"), {1.0, 2.0, 3.0}, identity);
        PT_EXPECT_EQ(pose.center, (Vector3{1.0, 2.0, 3.0}));

        RotationMatrix reflection = identity;
        reflection[0] = -1.0;
        PT_EXPECT_THROW(Pose::create(FrameId("world"), {0.0, 0.0, 0.0}, reflection), CameraValidationError);
    }

    PT_TEST(PlaCameraTypesTest, TimeReferenceRejectsNonFiniteSeconds)
    {
        PT_EXPECT_THROW(TimeReference::create(TimeScale::Tdb, std::numeric_limits<double>::infinity()),
                     placoordinate::CoordinateValidationError);
        PT_EXPECT_DOUBLE_EQ(TimeReference::create(TimeScale::Relative, 12.5).seconds, 12.5);
    }

    PT_TEST(PlaCameraTypesTest, SuccessfulEvaluationHasNoErrorCode)
    {
        const auto result = EvaluationResult<int>::success(42);
        PT_ASSERT_TRUE(result);
        PT_EXPECT_EQ(result.errorCode(), CameraErrorCode::None);
        PT_EXPECT_EQ(result.value(), 42);
    }

} // namespace
