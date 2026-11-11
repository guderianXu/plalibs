#pragma once

#include <array>
#include <fstream>
#include <functional>
#include <iostream>
#include <span>
#include <vector>

#include "placv/placv.h"

namespace test
{
    inline void require(bool condition, const char* message)
    {
        if (!condition)
        {
            throw std::runtime_error(message);
        }
    }
    template <typename Exception, typename Function> void throws(Function&& function)
    {
        try
        {
            function();
        }
        catch (const Exception&)
        {
            return;
        }
        throw std::runtime_error("Expected exception was not thrown");
    }
    inline void
    readError(const std::filesystem::path& path, placv::IoErrorCode code, placv::ImageReadOptions options = {})
    {
        try
        {
            static_cast<void>(placv::readImage(path, options));
        }
        catch (const placv::ImageReadError& error)
        {
            require(error.code() == code, error.what());
            require(error.path() == path, "Image error lost its source path");
            return;
        }
        throw std::runtime_error("Expected ImageReadError was not thrown");
    }
    inline std::filesystem::path
    save(const std::filesystem::path& root, const std::string& name, std::span<const std::uint8_t> bytes)
    {
        const auto path = root / name;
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
