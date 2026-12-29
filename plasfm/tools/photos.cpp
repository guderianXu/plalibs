#include "photo_export.hpp"

#include <charconv>
#include <cmath>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <iostream>
#include <limits>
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
                     "[--matcher guided-hct|hct] [--execution cpu|auto|gpu] [--masks DIR] [--pairs FILE] [--adaptive] "
                     "[--recover-components] [--fixed-intrinsics] [--max-focal-drift FRACTION] "
                     "[--keypoints-per-mpx N] [--tiepoint-limit N] [--downscale N] [--guided-cache-mib N] IMAGE...\n"
                     "--guided-cache-mib budgets CUDA seed/detail data (default 512, 0 for one pair at a time).\n"
                     "Default: infer a shared focal length from image pairs. Weak motion uses a diagonal prior "
                     "unless --require-geometric-focal is set.\n"
                     "--pairs, track_pair_selected and *_1based fields use one-based image IDs.\n"
                     "Legacy geometry TSV image indices, source_seed_images and *_0based fields are zero-based.\n"
                     "--recover-components saves unresolved local models in separate component_ID directories.\n";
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
        else if (arg == "--max-focal-drift")
        {
            const auto limit = number<double>(next());
            if (!std::isfinite(limit) || limit < 0)
                throw std::invalid_argument("expected a nonnegative fractional focal drift limit");
            options.solver.quality.maximumRelativeFocalDrift = limit;
        }
        else if (arg == "--recover-components")
            options.solver.recoverComponents = true;
        else if (arg == "--fixed-intrinsics")
            options.solver.intrinsicPolicy = IntrinsicPolicy::Fixed;
        else if (arg == "--adaptive")
            options.solver.refineSharedIntrinsics = false;
        else if (arg == "--execution")
        {
            const auto& mode = next();
            if (mode == "cpu") options.execution = PhotoExecution::Cpu;
            else if (mode == "auto") options.execution = PhotoExecution::PlaMatrixAuto;
            else if (mode == "gpu") options.execution = PhotoExecution::PlaMatrixGpu;
            else throw std::invalid_argument("select --execution cpu, auto or gpu");
        }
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
        else if (arg == "--guided-cache-mib")
        {
            const auto mib = number<std::size_t>(next());
            constexpr std::size_t unit = 1024 * 1024;
            if (mib > std::numeric_limits<std::size_t>::max() / unit)
                throw std::invalid_argument("guided cache size exceeds addressable memory");
            options.guidedCacheBytes = mib * unit;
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
    if (options.execution != PhotoExecution::Cpu && !out.featureExecution.empty())
    {
        std::cout << "extraction=" << out.featureExecution << " matching=" << out.matchExecution << '\n';
        if (options.matcher == PhotoMatcher::GuidedHct)
            std::cout << "guided=" << (out.guidedExecution.empty() ? "skipped" : out.guidedExecution) << '\n';
    }
    const auto& init = out.calibration;
    if (init.source != FocalSource::Unavailable)
        std::cout << "focal_source=" << tools::focalSource(init.source) << " initial_f_px="
                  << std::setprecision(17) << init.initialFocalPixels << " tested_pairs=" << init.testedPairs
                  << " informative_pairs=" << init.informativePairs << " consensus_pairs=" << init.consensusPairs
                  << '\n';
    for (const auto& d : result.diagnostics)
        std::cout << d.code << " " << d.message << '\n';
    std::cout << "status=" << tools::statusName(result.status) << " components=" << result.components.size() << '\n';
    if (result.initialImageIds)
    {
        const auto [a, b] = *result.initialImageIds;
        const auto first = images.at(a - 1).path.filename().u8string();
        const auto second = images.at(b - 1).path.filename().u8string();
        std::cout << "seed_image_ids_1based=" << a << ',' << b << '\n'
                  << "seed_image_indices_0based=" << a - 1 << ',' << b - 1 << '\n'
                  << "seed_filenames=" << std::string(first.begin(), first.end()) << ','
                  << std::string(second.begin(), second.end()) << '\n'
                  << "source_seed_images=" << a - 1 << ',' << b - 1 << '\n';
    }
    if (!result.attempts.empty())
        tools::exportDiagnostics(output, out, images);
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
