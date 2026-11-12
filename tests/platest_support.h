#pragma once

#include <filesystem>
#include <ostream>
#include <placv/placv.h>
#include <platest/platest.hpp>

namespace test
{
    extern std::filesystem::path platest_data_root;
    // All generated fixtures live below the caller-supplied directory.
    std::filesystem::path platestData(const char* name);
} // namespace test

// Test-only ADL printer; the production library does not depend on platest.
namespace placv
{
    inline std::ostream& operator<<(std::ostream& out, const ImageInfo& info)
    {
        const char* color = "Unknown";
        switch (info.colorModel)
        {
        case ColorModel::Unspecified: color = "Unspecified"; break;
        case ColorModel::Gray: color = "Gray"; break;
        case ColorModel::GrayAlpha: color = "GrayAlpha"; break;
        case ColorModel::RGB: color = "RGB"; break;
        case ColorModel::RGBA: color = "RGBA"; break;
        }
        return out << info.width << 'x' << info.height << 'x' << info.bands
                   << " type=" << pixelTypeName(info.pixelType) << " color=" << color;
    }
} // namespace placv
