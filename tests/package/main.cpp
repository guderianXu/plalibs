#include <algorithm>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>

#include <placv/placv.h>

int main(int argc, char** argv)
{
    if (argc != 2)
    {
        return 2;
    }
    try
    {
        placv::Image source({5, 4, 1, placv::PixelType::UInt16, placv::ColorModel::Gray});
        std::fill(source.samples<std::uint16_t>().begin(), source.samples<std::uint16_t>().end(), 1000);
        const placv::ConstImageView roi = source.view({1, 1, 3, 2});
        placv::Image output;
        placv::convertTo(roi, output, placv::PixelType::Float32);
        const std::byte* storage = output.bytes().data();
        placv::convertTo(roi, output, placv::PixelType::Float32);
        if (output.bytes().data() != storage || output.at<float>(2, 1) != 1000)
        {
            throw std::runtime_error("Installed ROI/conversion/storage reuse check failed");
        }
        const std::filesystem::path path(argv[1]);
        placv::writeImage(path, output);
        const placv::Image restored = placv::readImage(path);
        if (restored.info() != output.info() || restored.at<float>(2, 1) != 1000)
        {
            throw std::runtime_error("Installed Float32 TIFF round trip failed");
        }
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
