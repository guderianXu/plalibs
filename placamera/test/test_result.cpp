#include <placamera/result.h>

#include <platest/platest.hpp>

#include <memory>
#include <string>
#include <type_traits>

static_assert(!std::is_default_constructible_v<placamera::Result<int>>);
static_assert(!std::is_default_constructible_v<placamera::Result<void>>);
static_assert(!std::is_default_constructible_v<placamera::EvaluationResult<int>>);

PT_TEST(PlaCameraResult, CarriesStructuredDiagnostics)
{
    const auto failed =
        placamera::Result<int>::failure(placamera::CameraErrorCode::ParseFailure, "invalid field", "camera.txt", 17);

    PT_EXPECT_FALSE(failed);
    PT_EXPECT_EQ(failed.errorCode(), placamera::CameraErrorCode::ParseFailure);
    PT_EXPECT_EQ(failed.message(), "invalid field");
    PT_EXPECT_EQ(failed.error().source, "camera.txt");
    PT_ASSERT_TRUE(failed.error().line.has_value());
    PT_EXPECT_EQ(*failed.error().line, 17u);
}

PT_TEST(PlaCameraResult, MovesOwnedValuesWithoutExtraPointerBoilerplate)
{
    auto result = placamera::Result<std::unique_ptr<std::string>>::success(std::make_unique<std::string>("camera"));
    PT_ASSERT_TRUE(result);
    PT_EXPECT_EQ(**result, "camera");

    auto value = result.takeValue();
    PT_ASSERT_NE(value, nullptr);
    PT_EXPECT_EQ(*value, "camera");
}

PT_TEST(PlaCameraResult, UsesTheSameErrorViewForEvaluationResults)
{
    const auto failed = placamera::EvaluationResult<double>::failure(
        placamera::CameraError{placamera::CameraErrorCode::NonConvergence, "iteration limit", "rpc", std::nullopt});

    PT_EXPECT_FALSE(failed);
    PT_EXPECT_EQ(failed.errorCode(), placamera::CameraErrorCode::NonConvergence);
    PT_EXPECT_EQ(failed.error().source, "rpc");
}

PT_TEST(PlaCameraResult, RepresentsSuccessfulVoidOperations)
{
    PT_EXPECT_TRUE(placamera::Result<void>::success());
    PT_EXPECT_FALSE(placamera::Result<void>::failure(placamera::CameraErrorCode::IoFailure, "write failed"));
}
