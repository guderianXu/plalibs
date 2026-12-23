#pragma once

#include <platest/platest.hpp>

// Attach the library's diagnostic only to the failing Result. Keep the
// assertion at the call site and evaluate the expression exactly once.
#define PLACAMERA_ASSERT_OK(expression)                      \
    do                                                      \
    {                                                       \
        const auto& cameraResult = (expression);            \
        if (!cameraResult)                                  \
        {                                                   \
            PT_SCOPED_TRACE(#expression << ": " << cameraResult.message()); \
            PT_ASSERT_TRUE(cameraResult);                   \
        }                                                   \
    } while (false)

#define PLACAMERA_EXPECT_OK(expression)                      \
    do                                                      \
    {                                                       \
        const auto& cameraResult = (expression);            \
        if (!cameraResult)                                  \
        {                                                   \
            PT_SCOPED_TRACE(#expression << ": " << cameraResult.message()); \
            PT_EXPECT_TRUE(cameraResult);                   \
        }                                                   \
    } while (false)
