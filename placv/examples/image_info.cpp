#include <filesystem>
#include <iostream>

#include "placv/placv.h"

int main(int argc, char** argv)
{
    if (argc != 2)
    {
        std::cerr << "Usage: placv_image_info <image-path>\n";
        return 2;
    }
    try
    {
        const std::u8string path_text(argv[1], argv[1] + std::char_traits<char>::length(argv[1]));
        const placv::ImageReader reader{std::filesystem::path(path_text)};
        const auto& info = reader.info();
        std::cout << reader.metadata().format << ' ' << info.width << 'x' << info.height << " bands=" << info.bands
                  << " type=" << placv::pixelTypeName(info.pixelType) << '\n';
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
