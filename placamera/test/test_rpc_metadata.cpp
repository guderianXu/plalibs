#include <placamera/rpc_metadata.h>

#include <platest/platest.hpp>

PT_TEST(PlaCameraRpcMetadata, RejectsIncompleteDomainWithKeyName)
{
    const auto parameters = placamera::rpcParametersFromMetadata({{"line_off", "1"}});
    PT_EXPECT_FALSE(parameters);
    PT_EXPECT_EQ(parameters.errorCode(), placamera::CameraErrorCode::ParseFailure);
    PT_EXPECT_NE(parameters.message().find("SAMP_OFF"), std::string::npos);
}
