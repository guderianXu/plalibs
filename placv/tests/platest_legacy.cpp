#include "platest_support.h"
#include "test_support.h"

// Bridge existing groups without changing their checks or expected results.
PT_TEST(LegacyImage, UInt8)
{
    PT_SCOPED_TRACE("pixel type=UInt8");
    test::imageScalarTests(placv::PixelType::UInt8);
}
PT_TEST(LegacyImage, Int8)
{
    PT_SCOPED_TRACE("pixel type=Int8");
    test::imageScalarTests(placv::PixelType::Int8);
}
PT_TEST(LegacyImage, UInt16)
{
    PT_SCOPED_TRACE("pixel type=UInt16");
    test::imageScalarTests(placv::PixelType::UInt16);
}
PT_TEST(LegacyImage, Int16)
{
    PT_SCOPED_TRACE("pixel type=Int16");
    test::imageScalarTests(placv::PixelType::Int16);
}
PT_TEST(LegacyImage, UInt32)
{
    PT_SCOPED_TRACE("pixel type=UInt32");
    test::imageScalarTests(placv::PixelType::UInt32);
}
PT_TEST(LegacyImage, Int32)
{
    PT_SCOPED_TRACE("pixel type=Int32");
    test::imageScalarTests(placv::PixelType::Int32);
}
PT_TEST(LegacyImage, Float32)
{
    PT_SCOPED_TRACE("pixel type=Float32");
    test::imageScalarTests(placv::PixelType::Float32);
}
PT_TEST(LegacyImage, Float64)
{
    PT_SCOPED_TRACE("pixel type=Float64");
    test::imageScalarTests(placv::PixelType::Float64);
}
PT_TEST(LegacyImage, validation)
{
    test::imageValidationTests();
}
PT_TEST(Legacy, processing)
{
    test::processingTests();
}
PT_TEST(Legacy, spatial)
{
    test::spatialTests();
}
PT_TEST(Legacy, statistics)
{
    test::statisticsTests();
}
PT_TEST(Legacy, destination)
{
    test::destinationTests();
}
PT_TEST(Legacy, resample_destination)
{
    test::resampleDestinationTests();
}
PT_TEST(Legacy, simple_api)
{
    test::simpleApiTests();
}
PT_TEST(Legacy, extended_processing)
{
    test::extendedProcessingTests();
}
PT_TEST(Legacy, geometry)
{
    test::geometryTests();
}
PT_TEST(Legacy, gpu)
{
    test::gpuTests();
}
PT_TEST(Legacy, mask)
{
    test::maskTests();
}
PT_TEST(Legacy, options_transform)
{
    test::optionsTransformTests();
}
PT_TEST(Legacy, histogram)
{
    test::publicHistogramTests();
}
PT_TEST(Legacy, readers)
{
    test::readerTests(test::platestData("legacy_readers"));
}
PT_TEST(Legacy, codecs)
{
    test::codecTests(test::platestData("legacy_codecs"));
}
PT_TEST(Legacy, writers)
{
    test::writerTests(test::platestData("legacy_writers"));
}
PT_TEST(Legacy, geotiff)
{
    test::geoTiffTests(test::platestData("legacy_geotiff"));
}
PT_TEST(Legacy, api_workflow)
{
    test::apiWorkflowTests(test::platestData("legacy_api_workflow"));
}
PT_TEST(Legacy, temporary_input)
{
    test::temporaryInputTests(test::platestData("legacy_temporary_input"));
}
PT_TEST(Legacy, reuse)
{
    test::reuseTests(test::platestData("legacy_reuse"));
}
PT_TEST(Legacy, error_color_context)
{
    test::errorColorContextTests(test::platestData("legacy_error_color_context"));
}
