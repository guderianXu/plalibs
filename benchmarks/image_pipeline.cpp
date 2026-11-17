#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <placv/placv.h>
#include "placv_benchmark_info.h"

namespace
{
    struct Options
    {
        std::filesystem::path input;
        std::optional<placv::ImageRegion> window;
        bool full = false;
        bool allowInvalid = false;
        bool help = false;
        std::size_t repeats = 5;
        std::size_t kernel = 5;
        double sigma = 1.2;
        std::size_t maxBytes = 256ULL * 1024 * 1024;
        std::size_t ioBytes = 64ULL * 1024 * 1024;
    };

    struct Measurement
    {
        std::string stage;
        double minimum = 0.0;
        double median = 0.0;
        double maximum = 0.0;
        std::uint64_t checksum = 0;
    };

    template <typename T> T number(std::string_view text)
    {
        T result{};
        const std::from_chars_result parsed = std::from_chars(text.data(), text.data() + text.size(), result);
        if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size())
        {
            throw std::invalid_argument("Invalid numeric argument: " + std::string(text));
        }
        return result;
    }

    Options parseArgs(int argc, char** argv)
    {
        Options options;
        for (int i = 1; i < argc; ++i)
        {
            const std::string_view argument(argv[i]);
            if (argument == "--help")
            {
                options.help = true;
            }
            else if (argument == "--full")
            {
                options.full = true;
            }
            else if (argument == "--allow-invalid")
            {
                options.allowInvalid = true;
            }
            else if (argument == "--window")
            {
                if (argc - i <= 4)
                {
                    throw std::invalid_argument("--window requires x y width height");
                }
                const std::size_t x = number<std::size_t>(argv[++i]);
                const std::size_t y = number<std::size_t>(argv[++i]);
                const std::size_t width = number<std::size_t>(argv[++i]);
                const std::size_t height = number<std::size_t>(argv[++i]);
                options.window = placv::ImageRegion{x, y, width, height};
            }
            else if (argument == "--input" || argument == "--repeats" || argument == "--kernel" ||
                     argument == "--sigma" || argument == "--max-mib" || argument == "--io-mib")
            {
                if (i + 1 == argc)
                {
                    throw std::invalid_argument("Missing value for " + std::string(argument));
                }
                const std::string_view value(argv[++i]);
                if (argument == "--input")
                {
                    options.input = std::filesystem::path(std::u8string(value.begin(), value.end()));
                }
                else if (argument == "--repeats")
                {
                    options.repeats = number<std::size_t>(value);
                }
                else if (argument == "--kernel")
                {
                    options.kernel = number<std::size_t>(value);
                }
                else if (argument == "--sigma")
                {
                    options.sigma = number<double>(value);
                }
                else
                {
                    const std::size_t mib = number<std::size_t>(value);
                    if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1024 * 1024))
                    {
                        throw std::invalid_argument("Memory limits must be positive and representable");
                    }
                    if (argument == "--io-mib")
                    {
                        options.ioBytes = mib * 1024 * 1024;
                    }
                    else
                    {
                        options.maxBytes = mib * 1024 * 1024;
                    }
                }
            }
            else
            {
                throw std::invalid_argument("Unknown argument: " + std::string(argument));
            }
        }
        if (!options.help && (options.input.empty() || (options.full && options.window.has_value()) ||
            options.repeats < 3 || options.repeats > 1000 || options.kernel == 0 || options.kernel > 255 ||
            options.kernel % 2 == 0 || !std::isfinite(options.sigma) || options.sigma <= 0.0))
        {
            throw std::invalid_argument("Require --input, repeats 3..1000, odd kernel 1..255, positive finite sigma; "
                                        "--full and --window are exclusive");
        }
        return options;
    }

    std::uint64_t checksum(const placv::Image& image)
    {
        std::uint64_t result = 14695981039346656037ULL;
        for (const std::byte value : image.bytes())
        {
            result ^= std::to_integer<std::uint8_t>(value);
            result *= 1099511628211ULL;
        }
        return result;
    }

    template <typename Function> Measurement measure(const Options& options, const char* stage, Function function)
    {
        Measurement result;
        result.stage = stage;
        std::vector<double> times;
        times.reserve(options.repeats);
        for (std::size_t iteration = 0; iteration < options.repeats + 2; ++iteration)
        {
            const std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();
            const placv::Image output = function();
            const std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
            const std::uint64_t actual = checksum(output);
            if (iteration != 0 && actual != result.checksum)
            {
                throw std::runtime_error("Non-deterministic output in " + result.stage);
            }
            result.checksum = actual;
            if (iteration >= 2)
            {
                times.push_back(std::chrono::duration<double, std::milli>(end - begin).count());
            }
        }
        std::sort(times.begin(), times.end());
        result.minimum = times.front();
        const std::size_t middle = times.size() / 2;
        result.median = times.size() % 2 == 0 ? (times[middle - 1] + times[middle]) / 2.0 : times[middle];
        result.maximum = times.back();
        return result;
    }

    void addBytes(std::size_t& total, std::size_t count)
    {
        if (count > std::numeric_limits<std::size_t>::max() - total)
        {
            throw std::runtime_error("Planned buffer size overflows size_t");
        }
        total += count;
    }

    std::size_t plannedBytes(placv::ImageInfo info, placv::ImageInfo full_info, const std::string& format,
                             const Options& options)
    {
        std::size_t total = info.byteCount();
        addBytes(total, info.width * info.height); // Validity mask; product fits validated sample count.
        info.pixelType = placv::PixelType::Float32;
        addBytes(total, info.byteCount());
        addBytes(total, info.byteCount());
        placv::ImageInfo scratch = info;
        scratch.pixelType = placv::PixelType::Float64;
        scratch.height = std::min(info.height, options.kernel);
        addBytes(total, scratch.byteCount());
        scratch.height = 1;
        addBytes(total, scratch.byteCount());
        addBytes(total, options.kernel * sizeof(double));
        addBytes(total, std::min(info.height, options.kernel) * sizeof(std::size_t));
        info.width = std::max(std::size_t{1}, info.width / 2);
        info.height = std::max(std::size_t{1}, info.height / 2);
        addBytes(total, info.byteCount());
        // These codecs currently decode the full source even for a small window.
        if (format == "PNG" || format == "JPEG")
        {
            addBytes(total, full_info.byteCount());
        }
        return total;
    }

    void field(std::string_view value)
    {
        std::cout << '"';
        for (const char character : value)
        {
            if (character == '"')
            {
                std::cout << '"';
            }
            std::cout << character;
        }
        std::cout << '"';
    }

    void run(const Options& options)
    {
        placv::ImageReadOptions io;
        io.maxDecodedBytes = options.maxBytes;
        io.maxInputBytes = options.ioBytes;
        io.maxWorkingBytes = io.maxInputBytes;
        placv::ImageReader reader(options.input, io);
        const placv::ImageInfo full_info = reader.info();
        const placv::ImageRegion region = options.window.value_or(placv::ImageRegion{0, 0,
            options.full ? full_info.width : std::min(full_info.width, std::size_t{1024}),
            options.full ? full_info.height : std::min(full_info.height, std::size_t{1024})});
        placv::ConstImageView::validateRegion(full_info, region);
        placv::ImageInfo info = full_info;
        info.width = region.width;
        info.height = region.height;
        const std::size_t planned = plannedBytes(info, full_info, reader.metadata().format, options);
        if (planned > options.maxBytes)
        {
            throw std::runtime_error("Planned pixel/filter buffers need " + std::to_string(planned) +
                " bytes; choose a smaller --window or explicitly increase --max-mib. Codec and process memory are additional.");
        }
        const placv::Size target{std::max(std::size_t{1}, region.width / 2),
                                 std::max(std::size_t{1}, region.height / 2)};
        std::vector<Measurement> results;
        std::uint64_t expected_pipeline = 0;
        {
            const placv::Image source = options.full ? reader.read() : reader.readWindow(region);
            if (!options.allowInvalid)
            {
                const placv::Image mask = placv::validMask(source);
                if (placv::countNonZero(mask) != region.width * region.height)
                {
                    throw std::runtime_error("Input crop has NoData/NaN/Inf: select a valid crop or explicitly use "
                                             "--allow-invalid for raw pixel semantics (invalid values participate in filtering)");
                }
            }
            results.push_back(measure(options, options.full ? "read_full_preopened" : "read_window_preopened",
                [&]() -> placv::Image { return options.full ? reader.read() : reader.readWindow(region); }));
            results.push_back(measure(options, "convert_float32", [&]() -> placv::Image
                { return placv::convertTo(source, placv::PixelType::Float32); }));
            const placv::Image pixels = placv::convertTo(source, placv::PixelType::Float32);
            if (!options.allowInvalid)
            {
                const placv::Image mask = placv::validMask(pixels);
                if (placv::countNonZero(mask) != region.width * region.height)
                {
                    throw std::runtime_error("Float32 conversion produced nonfinite samples: select a compatible crop "
                                             "or explicitly use --allow-invalid for raw pixel semantics");
                }
            }
            results.push_back(measure(options, "gaussian", [&]() -> placv::Image
                { return placv::gaussianBlur(pixels, options.kernel, options.sigma, placv::BorderMode::Reflect101); }));
            results.push_back(measure(options, "resize_linear", [&]() -> placv::Image
                { return placv::resize(pixels, target, placv::Interpolation::Linear); }));
            const placv::Image smooth = placv::gaussianBlur(pixels, options.kernel, options.sigma);
            const placv::Image expected = placv::resize(smooth, target, placv::Interpolation::Linear);
            expected_pipeline = checksum(expected);
        }
        results.push_back(measure(options, "open_read_convert_gaussian_resize", [&]() -> placv::Image
        {
            const placv::Image source = options.full ? placv::readImage(options.input, io)
                                                   : placv::readImageWindow(options.input, region, io);
            const placv::Image pixels = placv::convertTo(source, placv::PixelType::Float32);
            const placv::Image smooth = placv::gaussianBlur(pixels, options.kernel, options.sigma);
            return placv::resize(smooth, target, placv::Interpolation::Linear);
        }));
        if (results.back().checksum != expected_pipeline)
        {
            throw std::runtime_error("Complete pipeline differs from separately evaluated stages");
        }
        std::cout.imbue(std::locale::classic());
        std::cout << "revision,compiler,platform,build,flags,sanitizers,cuda_build,input,format,stage,source_width,source_height,x,y,width,height,bands,input_dtype,compute_dtype,target_width,target_height,kernel,sigma,border,threads,warmup,repeats,allow_invalid,planned_bytes,io_input_limit,io_work_limit,min_ms,median_ms,max_ms,input_mpix_per_s,checksum_fnv64\n";
        const std::u8string path = options.input.u8string();
        const std::string input(path.begin(), path.end());
        for (const Measurement& result : results)
        {
            for (const std::string_view value : {std::string_view(benchmark_info::revision),
                std::string_view(benchmark_info::compiler), std::string_view(benchmark_info::platform),
                std::string_view(benchmark_info::configuration), std::string_view(benchmark_info::flags),
                std::string_view(benchmark_info::sanitizers), std::string_view(benchmark_info::cuda),
                std::string_view(input), std::string_view(reader.metadata().format), std::string_view(result.stage)})
            {
                field(value);
                std::cout << ',';
            }
            std::cout << full_info.width << ',' << full_info.height << ',' << region.x << ',' << region.y << ','
                << region.width << ',' << region.height << ',' << info.bands << ',' << placv::pixelTypeName(info.pixelType)
                << ",Float32," << target.width << ',' << target.height << ',' << options.kernel << ','
                << std::setprecision(17) << options.sigma << ",Reflect101,1,2," << options.repeats << ','
                << options.allowInvalid << ',' << planned << ',' << io.maxInputBytes << ',' << io.maxWorkingBytes << ','
                << result.minimum << ',' << result.median << ',' << result.maximum << ','
                << (result.median > 0.0 ? static_cast<double>(region.width * region.height) / (1000.0 * result.median) : 0.0)
                << ',' << result.checksum << '\n';
        }
    }
}

int benchmarkMain(int argc, char** argv)
{
    try
    {
        const Options options = parseArgs(argc, argv);
        if (options.help)
        {
            std::cout << "placv_benchmark --input PATH [--window X Y W H | --full] [--repeats N] "
                         "[--kernel K] [--sigma S] [--max-mib N] [--io-mib N] [--allow-invalid]\n"
                         "Defaults: upper-left crop <=1024x1024, 5 repeats after 2 warmups, K=5, sigma=1.2, "
                         "256 MiB pixel/filter budget, 64 MiB each for encoded IO and codec scratch.\n"
                         "Budgets exclude process/container overhead; use external RSS monitoring. CSV on stdout; input is read-only.\n";
        }
        else
        {
            run(options);
        }
        std::cout.flush();
        if (!std::cout)
        {
            throw std::runtime_error("Cannot write benchmark output to stdout");
        }
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "placv_benchmark: " << error.what() << '\n';
        return 1;
    }
}

#if defined(_WIN32) && defined(_MSC_VER)
int wmain(int argc, wchar_t** argv)
{
    try
    {
        // MSVC's narrow argv uses the active code page; preserve native Unicode paths.
        std::vector<std::string> arguments;
        arguments.reserve(static_cast<std::size_t>(argc));
        for (int i = 0; i < argc; ++i)
        {
            const std::u8string text = std::filesystem::path(argv[i]).u8string();
            arguments.emplace_back(text.begin(), text.end());
        }
        std::vector<char*> pointers;
        pointers.reserve(arguments.size());
        for (std::string& argument : arguments)
        {
            pointers.push_back(argument.data());
        }
        return benchmarkMain(argc, pointers.data());
    }
    catch (const std::exception& error)
    {
        std::cerr << "placv_benchmark: " << error.what() << '\n';
        return 1;
    }
}
#else
int main(int argc, char** argv)
{
    return benchmarkMain(argc, argv);
}
#endif
