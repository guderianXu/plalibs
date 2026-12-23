#include <placamera/isd.h>

#include <platest/platest.hpp>

PT_TEST(PlaCameraIsd, RejectsNonObjectDocument)
{
    const auto imported = placamera::parsePlanetaryLineScanIsd("[]",
                                                               placamera::CameraDefinitionId("definition"),
                                                               placamera::CameraInstanceId("instance"),
                                                               placamera::ImageId("image"));
    PT_EXPECT_FALSE(imported);
    PT_EXPECT_EQ(imported.errorCode(), placamera::CameraErrorCode::ParseFailure);
    PT_EXPECT_NE(imported.message().find("JSON object"), std::string::npos);
}
