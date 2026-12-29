#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <plamatch/hct.h>
#include <plamatch/guided_hct.h>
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

    Options parseOptions(const std::vector<std::filesystem::path>& args, std::size_t i = 5)
    {
        Options result;
        bool thresholdSet = false;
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

    using Edge = std::array<std::size_t, 2>;

    void header(std::ostream& output, const Options& args, bool batch)
    {
        if (batch) output << "first_image,second_image,";
        output << "first_id,second_id,x1,y1,x2,y2,distance";
        if (args.details)
            output << ",first_detector,second_detector,first_source,second_source,first_descriptor,second_descriptor,ratio";
        output << '\n' << std::setprecision(12);
    }

    void writeMatches(std::ostream& output, const Options& args, const std::vector<plamatch::Keypoint>& a,
                      const std::vector<plamatch::Keypoint>& b, plamatch::MatchResult& result, const Edge* edge = nullptr)
    {
        if (args.verify)
        {
            auto verified = plamatch::verifyGeometry(a, b, result.matches, args.geometry);
            std::cout << "verified=" << verified.success << " candidates=" << verified.candidateCount
                      << " iterations=" << verified.iterations << '\n';
            result.matches = std::move(verified.inliers);
        }
        for (const auto& match : result.matches)
        {
            if (edge) output << (*edge)[0] << ',' << (*edge)[1] << ',';
            output << match.first << ',' << match.second << ',' << a[match.first].x << ',' << a[match.first].y << ','
                   << b[match.second].x << ',' << b[match.second].y << ',' << match.distance;
            if (args.details)
                output << ',' << a[match.first].detectorId << ',' << b[match.second].detectorId
                       << ',' << a[match.first].sourceId << ',' << b[match.second].sourceId
                       << ',' << match.firstDescriptor << ',' << match.secondDescriptor << ',' << match.ratio;
            output << '\n';
        }
        if (!output) throw std::runtime_error("cannot write match CSV");
    }

    int guidedBatch(const std::vector<std::filesystem::path>& argv)
    {
        std::size_t end = 3;
        while (end < argv.size() && !argv[end].native().starts_with(std::filesystem::path("--").native())) ++end;
        if (end < 5) throw std::invalid_argument("guided-batch requires an output CSV and at least two images");
        const auto args = parseOptions(argv, end);
        plamatch::GuidedHctBuilder builder;
        plamatch::GuidedHctOptions options;
        options.execution = args.match.execution.execution;
        std::vector<plamatch::GuidedHctIndex> images;
        images.reserve(end - 3);
        for (std::size_t i = 3; i < end; ++i)
            images.emplace_back(builder.extract(plamatch::loadGrayImage(argv[i]), options));
        std::ofstream output(argv[2]);
        if (!output) throw std::runtime_error("cannot open match CSV");
        header(output, args, true);
        std::vector<Edge> edges;
        std::size_t count = 0, total = 0;
        std::string seedExecution, guidedExecution;
        const auto flush = [&]
        {
            auto results = plamatch::matchGuidedHctBatch(images, edges, args.match);
            for (std::size_t i = 0; i < edges.size(); ++i)
            {
                const auto [a, b] = edges[i];
                auto& pair = results[i];
                if (seedExecution.empty()) seedExecution = pair.seeds.execution;
                if (guidedExecution.empty() && pair.seeds.matches.size() >= 10 &&
                    !images[a].detail.keypoints.empty() && !images[b].detail.keypoints.empty())
                    guidedExecution = pair.expanded.execution;
                writeMatches(output, args, images[a].detail.keypoints, images[b].detail.keypoints, pair.expanded,
                             &edges[i]);
                total += pair.expanded.matches.size();
                ++count;
                if (b + 1 == images.size()) images[a].clearDeviceCache();
            }
            edges.clear();
        };
        for (std::size_t a = 0; a < images.size(); ++a)
            for (std::size_t b = a + 1; b < images.size(); ++b)
            {
                edges.push_back({a, b});
                if (edges.size() == 16) flush();
            }
        if (!edges.empty()) flush();
        output.close();
        if (!output) throw std::runtime_error("cannot finish match CSV");
        std::cout << "images=" << images.size() << " pairs=" << count << " matches=" << total
                  << " extraction=" << images.front().detail.execution << '\n'
                  << "seed_match=" << seedExecution << " guided="
                  << (guidedExecution.empty() ? "skipped" : guidedExecution) << '\n';
        return 0;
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
                         "plamatch_cli guided-batch OUTPUT.csv IMAGE_A IMAGE_B [IMAGE_C ...] [--execution cpu|auto|gpu] [--details]\n"
                         "plamatch_cli hct|guided-hct|sift IMAGE_A IMAGE_B OUTPUT.csv [--execution cpu|auto|gpu] [--details]\n"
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
        if (argc >= 2 && argv[1] == "guided-batch") return guidedBatch(argv);
        if (argc < 5 || (argv[1] != "hct" && argv[1] != "guided-hct" && argv[1] != "sift"))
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
        if (argv[1] == "guided-hct")
        {
            plamatch::GuidedHctOptions extraction;
            extraction.execution = options.execution.execution;
            plamatch::GuidedHctBuilder builder;
            auto x = builder.extract(first, extraction);
            auto y = builder.extract(second, extraction);
            auto guided = plamatch::matchGuidedHct(x, y, options);
            std::cout << "seeds=" << guided.seeds.matches.size() << " seed_match=" << guided.seeds.execution << '\n';
            extraction_a = x.detail.execution;
            extraction_b = y.detail.execution;
            result = std::move(guided.expanded);
            a = std::move(x.detail.keypoints);
            b = std::move(y.detail.keypoints);
        }
        else if (argv[1] == "hct")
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
        std::ofstream output(argv[4]);
        header(output, args, false);
        writeMatches(output, args, a, b, result);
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
