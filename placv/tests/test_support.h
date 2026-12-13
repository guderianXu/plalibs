#pragma once

#include <array>
#include <fstream>
#include <functional>
#include <iostream>
#include <span>
#include <source_location>
#include <stdexcept>
#include <string>
#include <vector>

#include "placv/placv.h"
#include <platest/platest.hpp>

namespace test
{
    inline void require(bool condition, const char* message,
                        const std::source_location& location = std::source_location::current())
    {
        if (!condition)
        {
            const platest::ScopedTrace trace(location.file_name(), static_cast<int>(location.line()), message);
            PT_FAIL(message);
        }
    }
    template <typename Exception, typename Function>
    void throws(Function&& function, const std::source_location& location = std::source_location::current())
    {
        const platest::ScopedTrace trace(location.file_name(), static_cast<int>(location.line()),
                                         "Expected exception check");
        PT_ASSERT_THROW(function(), Exception);
    }
    inline void
    readError(const std::filesystem::path& path, placv::IoErrorCode code, placv::ImageReadOptions options = {},
              const std::source_location& location = std::source_location::current())
    {
        const platest::ScopedTrace trace(location.file_name(), static_cast<int>(location.line()),
                                         "Image read error check");
        PT_ASSERT_THROW_CHECK(static_cast<void>(placv::readImage(path, options)), placv::ImageReadError,
            ([&path, code](const placv::ImageReadError& error)
            {
                PT_ASSERT_EQ(code, error.code());
                PT_ASSERT_EQ(path, error.path());
            }));
    }
    inline std::filesystem::path
    save(const std::filesystem::path& root, const std::string& name, std::span<const std::uint8_t> bytes)
    {
        const std::filesystem::path path = root / name;
        std::ofstream stream(path, std::ios::binary);
        stream.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!stream)
        {
            throw std::runtime_error("Cannot write test fixture");
        }
        return path;
    }
    inline void append(std::vector<std::uint8_t>& bytes, std::uint64_t value, unsigned size, bool little = true)
    {
        for (unsigned i = 0; i < size; ++i)
        {
            bytes.push_back(static_cast<std::uint8_t>(value >> (8 * (little ? i : size - i - 1))));
        }
    }
    inline void text(std::vector<std::uint8_t>& bytes, const std::string& value)
    {
        bytes.insert(bytes.end(), value.begin(), value.end());
    }
    void publicHistogramTests();
    void errorColorContextTests(const std::filesystem::path& root);
    void imageTests();
    void imageScalarTests(placv::PixelType type);
    void imageValidationTests();
    void processingTests();
    void spatialTests();
    void destinationTests();
    void resampleDestinationTests();
    void simpleApiTests();
    void extendedProcessingTests();
    void geometryTests();
    void gpuTests();
    void geoTiffTests(const std::filesystem::path& root);
    void temporaryInputTests(const std::filesystem::path& root);
    void writerTests(const std::filesystem::path& root);
    void apiWorkflowTests(const std::filesystem::path& root);
    void statisticsTests();
    void maskTests();
    void optionsTransformTests();
    void reuseTests(const std::filesystem::path& root);
    void readerTests(const std::filesystem::path& root);
    void codecTests(const std::filesystem::path& root);
} // namespace test
