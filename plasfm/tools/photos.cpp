#include "photo_export.hpp"

#include <charconv>
#include <cmath>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <iostream>
#include <stdexcept>

namespace
{
namespace fs = std::filesystem;
using namespace plasfm;

template <typename T>
T number(const fs::path& argument)
{
    const auto text = argument.string();
    T v{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), v);
    if (error != std::errc{} || end != text.data() + text.size())
        throw std::invalid_argument("invalid numeric option");
    return v;
}

int process(std::span<const fs::path> args)
{
    PhotoOptions options;
    std::vector<Photo> images;
    fs::path output, masks;
    if (args.empty() || args.front() == "--help")
    {
        std::cout << "plasfm_photos --output DIR [--focal-px F|auto] [--require-geometric-focal] "
                     "[--matcher guided-hct|hct] [--masks DIR] [--pairs FILE] [--adaptive] "
                     "[--keypoints-per-mpx N] [--tiepoint-limit N] [--downscale N] IMAGE...\n"
                     "Default: infer a shared focal length from image pairs. Weak motion uses a diagonal prior "
                     "unless --require-geometric-focal is set.\n";
        return args.empty() ? 2 : 0;
    }
    for (std::size_t i = 0; i < args.size(); ++i)
    {
        const auto& arg = args[i];
        const auto next = [&]() -> const fs::path&
        {
            if (++i == args.size())
                throw std::invalid_argument("missing option value");
            return args[i];
        };
        if (arg == "--output")
            output = next();
        else if (arg == "--pairs")
        {
            std::ifstream file(next());
            if (!file)
                throw std::invalid_argument("cannot open candidate pair list");
            auto& edges = options.candidatePairs.emplace();
            for (std::string line; std::getline(file, line);)
            {
                std::istringstream row(line.substr(0, line.find('#')));
                row >> std::ws;
                if (row.eof())
                    continue;
                EntityId a, b;
                std::string extra;
                if (!(row >> a >> b) || row >> extra)
                    throw std::invalid_argument("expected two one-based image IDs per line");
                edges.push_back({a, b});
            }
        }
        else if (arg == "--masks")
            masks = next();
        else if (arg == "--adaptive")
            options.solver.refineSharedIntrinsics = false;
        else if (arg == "--matcher")
        {
            const auto& matcher = next();
            if (matcher == "guided-hct")
                options.matcher = PhotoMatcher::GuidedHct;
            else if (matcher == "hct")
                options.matcher = PhotoMatcher::Hct;
            else
                throw std::invalid_argument("select either guided-hct or hct");
        }
        else if (arg == "--require-geometric-focal")
            options.requireGeometricFocal = true;
        else if (arg == "--focal-px")
        {
            const auto& value = next();
            options.focalLengthPixels = value == "auto" ? 0 : number<double>(value);
            if (value != "auto" && (!std::isfinite(options.focalLengthPixels) || options.focalLengthPixels <= 0))
                throw std::invalid_argument("expected a positive focal length or auto");
        }
        else if (arg == "--keypoints-per-mpx")
            options.keypointsPerMegapixel = number<std::size_t>(next());
        else if (arg == "--tiepoint-limit")
            options.tiePointsPerImage = number<std::size_t>(next());
        else if (arg == "--downscale")
            options.downscale = number<int>(next());
        else if (arg.native().starts_with(fs::path("--").native()))
            throw std::invalid_argument("unknown option, see --help");
        else
            images.push_back({arg, {}});
    }
    if (output.empty())
        throw std::invalid_argument("specify an output directory");
    if (options.requireGeometricFocal && options.focalLengthPixels != 0)
        throw std::invalid_argument("--require-geometric-focal requires automatic initialization");
    if (!masks.empty())
        for (auto& image : images)
            image.mask = masks / image.path.filename();

    const auto out = runPhotos(images, options);
    const auto& result = out.reconstruction;
    std::cout << (options.matcher == PhotoMatcher::GuidedHct ? "guided HCT" : "HCT")
              << " images=" << out.features.size() << " pairs=" << out.pairs.size()
              << " stationary=" << out.removedStationary << " masked=" << out.removedByMask
              << " tracks=" << out.input.tracks.size() << '\n';
    const auto& init = out.calibration;
    if (init.source != FocalSource::Unavailable)
        std::cout << "focal_source=" << tools::focalSource(init.source) << " initial_f_px="
                  << std::setprecision(17) << init.initialFocalPixels << " tested_pairs=" << init.testedPairs
                  << " informative_pairs=" << init.informativePairs << " consensus_pairs=" << init.consensusPairs
                  << '\n';
    for (const auto& d : result.diagnostics)
        std::cout << d.code << " " << d.message << '\n';
    if (result.initialImageIds)
        std::cout << "source_seed_images=" << (*result.initialImageIds)[0] - 1 << ','
                  << (*result.initialImageIds)[1] - 1 << '\n';
    if (result.succeeded() || result.status == Status::PartialSuccess)
        tools::exportPhotos(output, out);
    return result.succeeded() ? 0 : 1;
}
} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** argv)
#else
int main(int argc, char** argv)
#endif
try
{
    return process(std::vector<std::filesystem::path>(argv + 1, argv + argc));
}
catch (const std::exception& error)
{
    std::cerr << error.what() << '\n';
    return 1;
}
