#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>

#include "../src/compute/tensor_features.h"
#include "../src/compute/tensor_constants.h"
#include "../src/hct/internal.h"
#include "../src/sift/internal.h"

namespace
{
    namespace td = plamatch::tensor_detail;
    namespace pm = plamatrix;
    void require(bool value, const char* message)
    {
        if (!value)
            throw std::runtime_error(message);
    }

    void descriptors(pm::Device device)
    {
        td::TensorConstants constants(device);
        plamatch::GrayImage image{96, 100, std::vector<float>(96 * 100)};
        std::mt19937 random(71);
        for (auto& v : image.gray)
            v = (random() % 1000) / 1000.0F;
        image = plamatch::detail::gaussianBlur(image, 1.6, {});
        std::vector<float> p{47.2F, 51.3F, 2.2F, -1.9F, 1,     2,     0,    1,    0, 39.1F, 44.4F, 1.7F, 0.8F, 1,
                             1,     0,     -1,   0,     52.8F, 35.6F, 2.0F, 2.6F, 1, 2,     0,     1,    0};
        const auto points = pm::from_blob(p.data(), {3, td::Columns}, pm::TensorOptions().device(pm::kCPU)).to(device);
        const auto input = td::upload(image, device);
        for (const bool root : {false, true})
        {
            const auto actual = td::describeSift(input, points, 25, root, {}).cpu();
            for (std::size_t row = 0; row < 3; ++row)
            {
                const auto* frame = p.data() + row * td::Columns;
                const plamatch::Keypoint point{frame[0], frame[1], frame[2], frame[3]};
                plamatch::SiftDescriptor expected{};
                plamatch::sift_detail::describe(image, {frame[0], frame[1], frame[2], 1, 2},
                                                {&point, 1}, root, {&expected, 1});
                double squared = 0;
                for (std::size_t i = 0; i < 128; ++i)
                {
                    const double d = double(expected[i]) - actual.data_ptr<float>()[row * 128 + i];
                    squared += d * d;
                }
                std::cout << "fixed SIFT root=" << root << " row=" << row
                          << " descriptor L2 error=" << std::sqrt(squared) << '\n';
                require(squared < 1e-8, "fixed-geometry SIFT descriptor differs from scalar reference");
            }
        }
        const auto actual = td::describeHct(input, points, {}).cpu();
        // Cross both the legacy 128-row boundary and the larger CUDA batch, with a singleton tail.
        std::vector<float> repeated;
        for (int i = 0; i < 1025; ++i)
            repeated.insert(repeated.end(), p.begin() + (i % 3) * td::Columns, p.begin() + (i % 3 + 1) * td::Columns);
        const auto many = pm::from_blob(repeated.data(), {1025, td::Columns},
                                        pm::TensorOptions().device(pm::kCPU)).to(device);
        const auto result = td::describeHct(input, many, {}).cpu();
        for (int i = 0; i < 1025; ++i)
            require(std::memcmp(result.data_ptr<std::uint8_t>() + i * 64,
                                actual.data_ptr<std::uint8_t>() + (i % 3) * 64, 64) == 0,
                    "MLDB batch boundary changed descriptor bytes");
        for (std::size_t row = 0; row < 3; ++row)
        {
            const auto* frame = p.data() + row * td::Columns;
            const auto expected =
                plamatch::hct_detail::make_mldb_descriptor(image, frame[0], frame[1], frame[2], -frame[3]);
            plamatch::BinaryDescriptor descriptor{};
            std::copy_n(actual.data_ptr<std::uint8_t>() + row * 64, 64, descriptor.begin());
            std::cout << "fixed HCT row=" << row
                      << " descriptor bit error=" << plamatch::hammingDistance(descriptor, expected) << '\n';
            require(plamatch::hammingDistance(descriptor, expected) <= 2, "fixed-geometry HCT descriptor differs");
        }
    }

    void boundedOrientation(pm::Device device)
    {
        plamatch::GrayImage image{100, 96, std::vector<float>(9600)};
        std::mt19937 random(419);
        for (auto& value : image.gray)
            value = float(random() % 1000) / 1000;
        image = plamatch::detail::gaussianBlur(image, 1.6, {});
        const auto input = td::upload(image, device);
        td::TensorConstants constants(device);
        for (int level = 1; level <= 3; ++level)
        {
            std::vector<float> data;
            constexpr int count = 1025;
            for (int row = 0; row < count; ++row)
            {
                const float offset = float(row % 9 - 4) / 4;
                const auto scale = static_cast<float>(std::exp((level + offset) * std::log(2.0) / 3) * 1.6);
                data.insert(data.end(),
                            {float(5 + row % 80), float(6 + row * 7 % 77), scale, 0, 1, float(level), 0, 1, 0});
            }
            const auto points =
                pm::from_blob(data.data(), {count, td::Columns}, pm::TensorOptions().device(pm::kCPU)).to(device);
            const td::DeviceFeatures candidates{points, td::indices(count, points), {}};
            const int radius = static_cast<int>(std::ceil(4.5 * double(1.6F) * std::exp2((level + 1.0) / 3) + 0.5));
            const auto full = td::orient(input, candidates, true, {});
            const auto trimmed = td::orient(input, candidates, true, {}, radius);
            const auto a = full.points.cpu(), b = trimmed.points.cpu();
            const auto ai = full.detector.cpu(), bi = trimmed.detector.cpu();
            require(a.sizes() == b.sizes(), "bounded HCT orientation count");
            require(a.numel() > 0, "orientation boundary fixture must produce peaks");
            require(std::memcmp(a.data_ptr<float>(), b.data_ptr<float>(), std::size_t(a.numel()) * sizeof(float)) == 0,
                    "bounded HCT orientation must preserve every field bitwise");
            require(std::memcmp(ai.data_ptr<pm::Index>(),
                                bi.data_ptr<pm::Index>(),
                                std::size_t(ai.numel()) * sizeof(pm::Index)) == 0,
                    "bounded HCT orientation must preserve detector row order");
        }
        std::cout << "Bounded HCT orientation retains full support at scale offsets [-1,1] and borders\n";
    }

    void refinement(pm::Device device)
    {
        constexpr pm::Index h = 96, w = 100;
        std::vector<float> data(5 * h * w);
        for (pm::Index s = 0; s < 5; ++s)
            for (pm::Index y = 0; y < h; ++y)
                for (pm::Index x = 0; x < w; ++x)
                    data[(s * h + y) * w + x] =
                        static_cast<float>(0.2 - 0.001 * std::pow(x - 50.2, 2) - 0.0012 * std::pow(y - 48.1, 2) -
                                           0.02 * std::pow(s - 2.15, 2));
        std::array<pm::Index, 3> seed{2, 48, 50};
        const auto volume = pm::from_blob(data.data(), {5, h, w}, pm::TensorOptions().device(pm::kCPU)).to(device);
        const auto seeds =
            pm::from_blob(seed.data(), {1, 3}, pm::TensorOptions().device(pm::kCPU).dtype(pm::kInt64)).to(device);
        const auto detected = td::seedSift(volume, 3, 0.01).cpu();
        require(detected.size(0) == 1 && detected.data_ptr<pm::Index>()[0] == 2 &&
                    detected.data_ptr<pm::Index>()[1] == 48 && detected.data_ptr<pm::Index>()[2] == 50,
                "singleton candidate coordinates must preserve view offsets");
        for (const bool hct : {false, true})
        {
            const auto result = (hct ? td::refineHct(volume, seeds, 0) : td::refineSift(volume, seeds, 0, {})).cpu();
            std::cout << "quadratic hct=" << hct << " count=" << result.size(0) << '\n';
            require(result.size(0) == 1, "analytic quadratic extremum rejected");
            const auto* p = result.data_ptr<float>();
            require(std::abs(p[td::X] - (hct ? 50.7 : 50.2)) < 1e-4 && std::abs(p[td::Y] - (hct ? 48.6 : 48.1)) < 1e-4,
                    "quadratic subpixel location error");
            require(std::abs(p[td::Scale] - 1.6 * std::exp2(2.15 / 3)) < 1e-4, "quadratic scale error");
            require(std::abs(p[td::Response] - (hct ? 0.6 : 0.2)) < 1e-5, "quadratic response error");
        }
        const auto singular = pm::ones({5, h, w}, volume.options());
        require(td::refineHct(singular, seeds, 0).size(0) == 0 && td::refineSift(singular, seeds, 0, {}).size(0) == 0,
                "singular extrema must be rejected");
        std::array<pm::Index, 9> mixed_seeds{2, 48, 49, 2, 48, 51, -1, -20, 200};
        const auto mixed =
            pm::from_blob(mixed_seeds.data(), {3, 3}, pm::TensorOptions().device(pm::kCPU).dtype(pm::kInt64))
                .to(device);
        const auto refined = td::refineSift(volume, mixed, 0, {}).cpu();
        require(refined.size(0) == 1 && std::abs(refined.data_ptr<float>()[td::X] - 50.2) < 1e-4,
                "relocating/invalid seeds must converge, deduplicate and reject out-of-bounds rows");
    }

    void singletonView(pm::Device device)
    {
        std::array<pm::Index, 3> data{2, 48, 50};
        const auto matrix =
            pm::from_blob(data.data(), {1, 3}, pm::TensorOptions().device(pm::kCPU).dtype(pm::kInt64)).to(device);
        const auto view = matrix.select(1, 2).contiguous();
        const auto materialized = view.clone();
        const bool result = view.ge(5).item<bool>(), copied = materialized.ge(5).item<bool>();
        std::cout << "singleton Int64 view ge(5)=" << result << " clone=" << copied << '\n';
        require(copied, "materialized singleton index must compare correctly");
    }
} // namespace

int main(int argc, char**)
{
    try
    {
        std::cout << std::unitbuf;
        plamatch::ExecutionOptions execution;
        execution.execution = argc > 1 ? plamatch::Execution::PlaMatrixGpu : plamatch::Execution::PlaMatrixAuto;
        const auto device = td::resolveDevice(execution);
        std::cout << "Stage reference device=" << td::deviceName(device) << '\n';
        descriptors(device);
        boundedOrientation(device);
        singletonView(device);
        refinement(device);
        std::cout << "Tensor scalar stage references passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
