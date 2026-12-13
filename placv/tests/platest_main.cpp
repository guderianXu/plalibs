#include <cstring>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

#include "platest_support.h"

namespace test
{
    std::filesystem::path platest_data_root;

    std::filesystem::path platestData(const char* name)
    {
        if (platest_data_root.empty())
        {
            PT_SKIP("File tests require --placv_data=PATH");
        }
        const std::filesystem::path directory = platest_data_root / name;
        std::filesystem::create_directories(directory);
        return directory;
    }
} // namespace test

int main(int argc, char** argv)
{
    try
    {
        std::vector<char*> arguments;
        arguments.push_back(argv[0]);
        for (int i = 1; i < argc; ++i)
        {
            if (std::strncmp(argv[i], "--placv_data=", 13) == 0)
            {
                if (argv[i][13] == '\0' || !test::platest_data_root.empty())
                {
                    std::cerr << "Expected one nonempty --placv_data=PATH argument\n";
                    return 2;
                }
                const char* text = argv[i] + 13;
                const std::u8string utf8(text, text + std::char_traits<char>::length(text));
                test::platest_data_root = std::filesystem::path(utf8);
            }
            else
            {
                arguments.push_back(argv[i]);
            }
        }
        const int argument_count = static_cast<int>(arguments.size());
        arguments.push_back(nullptr);
        return pt_run_all(argument_count, arguments.data());
    }
    catch (const std::exception& error)
    {
        std::cerr << "Cannot initialize PlaCV test runner: " << error.what() << '\n';
        return 2;
    }
}
