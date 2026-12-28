#include <algorithm>
#include <array>
#include <atomic>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

#include <plamatch/image.h>

namespace
{
    using namespace plamatch;
    namespace fs = std::filesystem;

    void require(bool ok, const char* message)
    {
        if (!ok) throw std::runtime_error(message);
    }

    template<class F>
    void mustFail(F run, const std::string& text)
    {
        try
        {
            run();
        }
        catch (const std::exception& e)
        {
            if (std::string(e.what()).find(text) != std::string::npos) return;
            throw;
        }
        throw std::runtime_error("expected failure: " + text);
    }

    struct Files
    {
        fs::path dir = fs::temp_directory_path() / ("plamatch-batch-" + std::to_string(std::random_device{}()));
        std::vector<fs::path> paths;

        Files()
        {
            require(fs::create_directory(dir), "could not create temporary directory");
        }

        fs::path write(const fs::path& name, const std::string& data)
        {
            paths.push_back(dir / name);
            std::ofstream out(paths.back(), std::ios::binary);
            out.exceptions(std::ios::failbit | std::ios::badbit);
            out.write(data.data(), static_cast<std::streamsize>(data.size()));
            out.close();
            return paths.back();
        }

        ~Files()
        {
            std::error_code ignored;
            for (const auto& path : paths) fs::remove(path, ignored);
            fs::remove(dir, ignored);
        }
    };

    void run()
    {
        Files files;
        const auto a = files.write(u8"\u98de\u884c\u56fe.pgm", "P2\n3 1\n65535\n1 2 65535\n");
        const auto b = files.write("b.bin", "P6\n1 2\n255\nabcdef");
        const auto c = files.write("c.ppm", "P3\n1 1\n255\n17 1 6");
        const std::array paths{b, a, b, c, a, a, c, b, c, a, b};
        require(loadImages({}).empty() && loadGrayImages({}).empty(), "empty batch");
        forEachGrayImage({}, [](std::size_t, GrayImage&&) { throw std::logic_error("unexpected callback"); });
        mustFail([&] { forEachGrayImage(paths, {}); }, "callback");

        for (auto workers : {0u, 1u, 2u, 4u, 12u, std::numeric_limits<unsigned>::max()})
        {
            ImageBatchOptions options;
            options.workers = workers;
            const auto colors = loadImages(paths, options);
            const auto gray = loadGrayImages(paths, options);
            require(colors.size() == paths.size() && gray.size() == paths.size(), "batch size");
            std::array<std::atomic<unsigned>, paths.size()> calls{};
            std::atomic<unsigned> active = 0;
            std::vector<GrayImage> streamed(paths.size());
            forEachGrayImage(paths, [&](std::size_t i, GrayImage&& image)
            {
                const auto running = ++active;
                require(!workers || running <= workers, "worker bound exceeded");
                require(i < paths.size() && calls[i].fetch_add(1) == 0, "unexpected callback index");
                streamed[i] = std::move(image);
                --active;
            }, options);
            require(active == 0, "callback after return");
            for (std::size_t i = 0; i < paths.size(); ++i)
            {
                const auto original = loadImage(paths[i]);
                require(colors[i].width == original.width && colors[i].height == original.height &&
                        colors[i].rgb == original.rgb, "RGB batch order");
                const auto expected = loadGrayImage(paths[i]);
                for (const auto* item : std::array<const GrayImage*, 2>{&gray[i], &streamed[i]})
                    require(item->width == expected.width && item->height == expected.height &&
                            item->gray == expected.gray, "grayscale batch order or precision");
                require(calls[i] == 1, "callback missing");
            }
            require(gray[1].gray[1] > gray[1].gray[0], "lost 16-bit PGM precision");
        }

        ImageBatchOptions limited;
        limited.decode.maxInputBytes = 2;
        mustFail([&] { loadGrayImages(paths, limited); }, "maxInputBytes");
        limited.decode = {};
        limited.decode.maxPixels = 1;
        mustFail([&] { loadImages(paths, limited); }, "decode limits");
        limited.decode = {};
        limited.decode.maxWorkingBytes = 1;
        mustFail([&] { forEachGrayImage(paths, [](auto, auto&&) {}, limited); }, "decode limits");

        const auto missing = files.dir / u8"\u7f3a\u5931.jpg";
        const auto bad = files.write("bad.jpg", "\xff\xd8\xff");
        const std::array broken{a, missing, b, bad};
        const auto utf8 = missing.filename().u8string();
        mustFail([&] { loadImages(broken); }, std::string(utf8.begin(), utf8.end()));
        mustFail([&] { loadGrayImages(std::array{c, bad}); }, "bad.jpg");

        std::stop_source stop;
        ImageBatchOptions interrupt;
        interrupt.workers = 1;
        interrupt.cancellation = stop.get_token();
        unsigned seen = 0;
        mustFail([&]
        {
            forEachGrayImage(paths, [&](auto, const GrayImage&) { ++seen; stop.request_stop(); }, interrupt);
        }, "cancelled");
        require(seen == 1, "continued reading after cancellation");
        mustFail([&] { loadImages(broken, interrupt); }, "cancelled");
        mustFail([&] { loadGrayImages(broken, interrupt); }, "cancelled");

        struct CallbackError {};
        bool propagated = false;
        try
        {
            forEachGrayImage(paths, [](auto i, const auto&) { if (i == 1) throw CallbackError{}; });
        }
        catch (const CallbackError&)
        {
            propagated = true;
        }
        require(propagated && loadGrayImages(paths).size() == paths.size(), "callback exception or retry");
    }
} // namespace

int main()
{
    try
    {
        run();
        std::cout << "Ordered load, streaming, cancellation, limits and errors passed\n";
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
