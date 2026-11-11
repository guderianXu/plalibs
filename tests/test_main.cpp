#include "test_support.h"

int main(int argc, char** argv)
{
    if (argc != 3)
    {
        return 2;
    }
    try
    {
        const std::u8string path_text(argv[2], argv[2] + std::char_traits<char>::length(argv[2]));
        const auto root = std::filesystem::path(path_text);
        std::filesystem::create_directories(root);
        const std::string group = argv[1];
        if (group == "histogram")
        {
            test::publicHistogramTests();
        }
        else if (group == "error_color_context")
        {
            test::errorColorContextTests(root);
        }
        else if (group == "image")
        {
            test::imageTests();
        }
        else if (group == "readers")
        {
            test::readerTests(root);
        }
        else if (group == "codecs")
        {
            test::codecTests(root);
        }
        else if (group == "processing")
        {
            test::processingTests();
        }
        else if (group == "spatial")
        {
            test::spatialTests();
        }
        else if (group == "destination")
        {
            test::destinationTests();
        }
        else if (group == "resample_destination")
        {
            test::resampleDestinationTests();
        }
        else if (group == "reuse")
        {
            test::reuseTests(root);
        }
        else if (group == "options_transform")
        {
            test::optionsTransformTests();
        }
        else if (group == "mask")
        {
            test::maskTests();
        }
        else if (group == "statistics")
        {
            test::statisticsTests();
        }
        else if (group == "simple_api")
        {
            test::simpleApiTests();
        }
        else if (group == "api_workflow")
        {
            test::apiWorkflowTests(root);
        }
        else if (group == "extended_processing")
        {
            test::extendedProcessingTests();
        }
        else if (group == "geometry")
        {
            test::geometryTests();
        }
        else if (group == "temporary_input")
        {
            test::temporaryInputTests(root);
        }
        else if (group == "geotiff")
        {
            test::geoTiffTests(root);
        }
        else if (group == "gpu")
        {
            test::gpuTests();
        }
        else if (group == "writers")
        {
            test::writerTests(root);
        }
        else
        {
            return 2;
        }
        std::cout << group << " passed\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
