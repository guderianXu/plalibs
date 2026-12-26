#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

#include <placv/tensor.h>
#include <plamatch/tensor.h>
#include "../../src/compute/tensor_timing.h"

namespace
{
    namespace pm = plamatrix;
    namespace detail = plamatch::tensor_detail;
    using Clock = std::chrono::steady_clock;

    double elapsed(Clock::time_point start)
    {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }

    void sample(int width, int height, int iteration, bool stages)
    {
        // Bound feature density independently of image size. Keep the rest of the pyramid full resolution.
        placv::Image a(width, height, placv::pixelTypeOf<std::uint16_t>());
        placv::Image b(width, height, placv::pixelTypeOf<std::uint16_t>());
        auto x = a.samples<std::uint16_t>(), y = b.samples<std::uint16_t>();
        std::fill(x.begin(), x.end(), 0);
        std::fill(y.begin(), y.end(), 0);
        std::mt19937 rng(42);
        for (int row = 0; row < std::min(256, height); ++row)
            for (int col = 0; col < std::min(320, width); ++col)
                x[row * width + col] = static_cast<std::uint16_t>(rng());
        for (int row = 0; row < height - 3; ++row)
            std::copy_n(x.begin() + row * width, width - 5, y.begin() + (row + 3) * width + 5);

        plamatch::HctOptions h;
        plamatch::SiftOptions s;
        plamatch::MatchOptions m;
        h.execution.execution = s.execution.execution = m.execution.execution = plamatch::Execution::PlaMatrixGpu;
        detail::StageTimes times{};
        detail::stageTimes = stages ? &times : nullptr;
        double normalize = 0, filter = 0;
        const auto prepare = [&](const placv::Image& image)
        {
            auto start = Clock::now();
            auto input = placv::convertTo(placv::upload(image), placv::PixelType::Float32, 1.0 / 65535);
            normalize += elapsed(start);
            start = Clock::now();
            auto result = placv::gaussianBlur(input, 3, 0.7);
            filter += elapsed(start);
            return result;
        };
        const auto before = pm::cudaMemoryStats();
        const auto start = Clock::now();
        auto first = prepare(a), second = prepare(b);
        const auto p = placv::shareGrayTensor(first), q = placv::shareGrayTensor(second);
        auto mark = Clock::now();
        const auto ha = plamatch::extractHctTensor(p, h), hb = plamatch::extractHctTensor(q, h);
        const double hct = elapsed(mark);
        mark = Clock::now();
        const auto sa = plamatch::extractSiftTensor(p, s), sb = plamatch::extractSiftTensor(q, s);
        const double sift = elapsed(mark);
        mark = Clock::now();
        const auto hm = plamatch::matchHct(plamatch::HctIndex(ha), plamatch::HctIndex(hb), m);
        const auto sm = plamatch::matchSift(sa, sb, m);
        const double matching = elapsed(mark), total = elapsed(start);
        detail::stageTimes = nullptr;
        const auto after = pm::cudaMemoryStats();
        for (const auto* name : {&ha.execution, &hb.execution, &sa.execution, &sb.execution, &hm.execution, &sm.execution})
            if (!name->starts_with("plamatrix:cuda:0 ")) throw std::runtime_error("Expected CUDA device 0");
        if (hm.matches.empty() || sm.matches.empty() || (stages && times.front() == 0))
            throw std::runtime_error("Missing matches or stage observer");
        std::cout << width << ',' << height << ',' << iteration << ',' << total << ',' << normalize << ',' << filter
                  << ',' << hct << ',' << sift << ',' << matching;
        for (double ms : times) std::cout << ',' << ms;
        std::cout << ',' << hm.matches.size() << ',' << sm.matches.size() << ',' << after.allocations - before.allocations
                  << ',' << after.cacheHits - before.cacheHits << ',' << after.peakActiveBytes << ',' << after.cachedBytes
                  << ',' << after.reservedBytes << std::endl;
    }
}

int main(int argc, char** argv)
{
    try
    {
        if (argc != 6) throw std::invalid_argument("pipeline_profile width height iterations vary(0/1) stages(0/1)");
        const int w = std::stoi(argv[1]), h = std::stoi(argv[2]), count = std::stoi(argv[3]);
        if (w < 128 || h < 128 || w > 8192 || h > 8192 || count < 1 || count > 1000)
            throw std::invalid_argument("Use 128..8192 pixels per axis and 1..1000 iterations");
        const bool vary = std::stoi(argv[4]) != 0, stages = std::stoi(argv[5]) != 0;
        constexpr std::array stage_columns{
            "pyramid_ms", "seeds_ms", "refine_ms", "orientation_ms", "describe_ms", "search_ms", "local_ms",
            "laplacian_ms", "laplacian_detect_ms", "selection_ms", "export_ms", "input_check_ms", "upload_ms"};
        static_assert(stage_columns.size() == static_cast<std::size_t>(detail::Stage::Count));
        std::cout << "width,height,iteration,total_ms,upload_normalize_ms,filter_ms,hct_ms,sift_ms,match_ms";
        for (const char* name : stage_columns) std::cout << ',' << name;
        std::cout << ",hct_matches,sift_matches,allocations,hits,peak_active_bytes,cached_bytes,reserved_bytes\n";
        for (int i = 0; i < count; ++i)
            sample(w - (vary ? i % 13 : 0), h - (vary ? i % 7 : 0), i, stages);
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
