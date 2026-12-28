#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <plamatch/hct.h>
#include <plamatch/geometry.h>
#include <plamatch/sift.h>

namespace
{
    struct Options
    {
        plamatch::MatchOptions match;
        plamatch::GeometryOptions geometry;
        float hctContrast = 0;
        bool verify = false;
        bool details = false;
    };

    Options parseOptions(const std::vector<std::filesystem::path>& args)
    {
        Options result;
        bool thresholdSet = false;
        std::size_t i = 5;
        const auto take = [&]()
        {
            if (i >= args.size())
                throw std::invalid_argument("missing option value");
            return args[i++].string();
        };
        const auto number = [&]()
        {
            const auto token = take();
            std::size_t end = 0;
            const auto value = std::stod(token, &end);
            if (end != token.size())
                throw std::invalid_argument("invalid numeric option");
            return value;
        };
        while (i < args.size())
        {
            const auto flag = take();
            if (flag == "--execution" || flag == "--plamatrix")
            {
                const auto mode = flag == "--plamatrix" ? "auto" : take();
                if (mode != "cpu" && mode != "auto" && mode != "gpu")
                    throw std::invalid_argument("unknown execution mode");
                result.match.execution.execution = mode == "cpu" ? plamatch::Execution::Cpu
                    : mode == "auto" ? plamatch::Execution::PlaMatrixAuto : plamatch::Execution::PlaMatrixGpu;
            }
            else if (flag == "--hct-contrast")
            {
                const auto token = take();
                std::size_t end = 0;
                result.hctContrast = std::stof(token, &end);
                if (args[1] != "hct" || end != token.size() || !std::isfinite(result.hctContrast) ||
                    result.hctContrast < 0)
                    throw std::invalid_argument("--hct-contrast requires hct and a finite nonnegative response");
            }
            else if (flag == "--sift-checks")
            {
                const auto token = take();
                const auto end = token.data() + token.size();
                const auto parsed = std::from_chars(token.data(), end, result.match.siftChecks);
                if (args[1] != "sift" || parsed.ec != std::errc{} || parsed.ptr != end || result.match.siftChecks == 1)
                    throw std::invalid_argument("--sift-checks requires sift and an integer of 0 or at least 2");
            }
            else if (flag == "--verify")
            {
                result.verify = true;
                const auto model = take();
                if (model == "h")
                    result.geometry.model = plamatch::GeometryModel::Homography;
                else if (model == "f")
                    result.geometry.model = plamatch::GeometryModel::Fundamental;
                else if (model == "e")
                {
                    result.geometry.model = plamatch::GeometryModel::Essential;
                    result.geometry.firstCamera = plamatch::CameraIntrinsics{number(), number(), number(), number()};
                    result.geometry.secondCamera = plamatch::CameraIntrinsics{number(), number(), number(), number()};
                }
                else
                    throw std::invalid_argument("use --verify h, f or e");
            }
            else if (flag == "--threshold")
            {
                result.geometry.threshold = number();
                thresholdSet = true;
            }
            else if (flag == "--details")
                result.details = true;
            else
                throw std::invalid_argument("unknown option: " + flag);
        }
        if (thresholdSet && !result.verify)
            throw std::invalid_argument("--threshold requires --verify");
        if (result.match.siftChecks && result.match.execution.execution != plamatch::Execution::Cpu)
            throw std::invalid_argument("--sift-checks requires CPU execution");
        return result;
    }
}

int run(int argc, const std::vector<std::filesystem::path>& argv)
{
    try
    {
        if (argc == 2 && argv[1] == "--help")
        {
            std::cout << "plamatch_cli decode INPUT OUTPUT.ppm\n"
                         "plamatch_cli gray INPUT OUTPUT.csv\n"
                         "plamatch_cli hct|sift IMAGE_A IMAGE_B OUTPUT.csv [--execution cpu|auto|gpu] [--details]\n"
                         "    [--hct-contrast VALUE] [--sift-checks N] [--verify h|f|e] [--threshold PIXELS]\n"
                         "    HCT: minimum refined LoG response (default 0).\n"
                         "    CPU SIFT: 0 = exact (default), N >= 2 = approximate candidate budget per query.\n"
                         "    For e, supply fx1 fy1 cx1 cy1 fx2 fy2 cx2 cy2 immediately after e.\n"
                         "    Verification runs on CPU and writes inliers only.\n"
                         "--plamatrix is an alias for --execution auto (extraction and matching).\n";
            return 0;
        }
        if (argc == 4 && argv[1] == "decode")
        {
            const auto image = plamatch::loadImage(argv[2]);
            std::ofstream output(argv[3], std::ios::binary);
            output << "P6\n" << image.width << ' ' << image.height << "\n255\n";
            output.write(reinterpret_cast<const char*>(image.rgb.data()),
                         static_cast<std::streamsize>(image.rgb.size()));
            if (!output)
            {
                throw std::runtime_error("cannot write decoded image");
            }
            return 0;
        }
        if (argc == 4 && argv[1] == "gray")
        {
            const auto image = plamatch::loadGrayImage(argv[2]);
            std::ofstream output(argv[3]);
            output << image.width << ',' << image.height << '\n' << std::setprecision(9);
            for (const auto sample : image.gray)
            {
                output << sample << '\n';
            }
            if (!output)
            {
                throw std::runtime_error("cannot write grayscale samples");
            }
            return 0;
        }
        if (argc < 5 || (argv[1] != "hct" && argv[1] != "sift"))
        {
            throw std::invalid_argument("use --help for usage");
        }
        const auto args = parseOptions(argv);
        const auto& options = args.match;
        const auto images = plamatch::loadGrayImages(std::span<const std::filesystem::path>(argv).subspan(2, 2));
        const auto& first = images[0];
        const auto& second = images[1];
        std::vector<plamatch::Keypoint> a, b;
        plamatch::MatchResult result;
        std::string extraction_a, extraction_b;
        if (argv[1] == "hct")
        {
            plamatch::HctOptions extraction;
            extraction.contrastThreshold = args.hctContrast;
            extraction.execution = options.execution;
            plamatch::HctIndex x(plamatch::extractHct(first, extraction)), y(plamatch::extractHct(second, extraction));
            extraction_a = x.features().execution;
            extraction_b = y.features().execution;
            result = plamatch::matchHct(x, y, options);
            a = x.features().keypoints;
            b = y.features().keypoints;
        }
        else
        {
            plamatch::SiftOptions extraction;
            extraction.execution = options.execution;
            const auto x = plamatch::extractSift(first, extraction), y = plamatch::extractSift(second, extraction);
            extraction_a = x.execution;
            extraction_b = y.execution;
            result = plamatch::matchSift(x, y, options);
            a = x.keypoints;
            b = y.keypoints;
        }
        if (args.verify)
        {
            auto verified = plamatch::verifyGeometry(a, b, result.matches, args.geometry);
            std::cout << "verified=" << verified.success << " candidates=" << verified.candidateCount
                      << " iterations=" << verified.iterations << '\n';
            result.matches = std::move(verified.inliers);
        }
        std::ofstream output(argv[4]);
        output << "first_id,second_id,x1,y1,x2,y2,distance";
        if (args.details)
            output << ",first_detector,second_detector,first_source,second_source,first_descriptor,second_descriptor,ratio";
        output << '\n' << std::setprecision(12);
        for (const auto& match : result.matches)
        {
            output << match.first << ',' << match.second << ',' << a[match.first].x << ',' << a[match.first].y << ','
                   << b[match.second].x << ',' << b[match.second].y << ',' << match.distance;
            if (args.details)
                output << ',' << a[match.first].detectorId << ',' << b[match.second].detectorId
                       << ',' << a[match.first].sourceId << ',' << b[match.second].sourceId
                       << ',' << match.firstDescriptor << ',' << match.secondDescriptor << ',' << match.ratio;
            output << '\n';
        }
        if (!output)
        {
            throw std::runtime_error("cannot write match CSV");
        }
        std::cout << "features=" << a.size() << ',' << b.size() << " matches=" << result.matches.size()
                  << " execution=" << result.execution << '\n'
                  << "extract_a=" << extraction_a << '\n'
                  << "extract_b=" << extraction_b << '\n';
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "PlaMatch: " << error.what() << '\n';
        return 1;
    }
}

// Windows uses UTF-16 argv to preserve non-ASCII image and output paths.
#if defined(_WIN32)
int wmain(int argc, wchar_t** argv)
#else
int main(int argc, char** argv)
#endif
{
    std::vector<std::filesystem::path> paths;
    for (int i = 0; i < argc; ++i)
    {
        paths.emplace_back(argv[i]);
    }
    return run(argc, paths);
}
