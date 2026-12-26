#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

#include "../src/compute/tensor_features.h"
#include "../src/compute/tensor_transfer.h"
#include "../src/hct/selector.h"

#if __has_include(<plamatrix/tensor/ops/hct_selection.h>) && __has_include(<plamatrix/tensor/cuda_memory.h>)
#include <plamatrix/tensor/cuda_memory.h>
#define PLAMATCH_TEST_SPATIAL_ALLOCATIONS
#endif

namespace
{
    namespace td = plamatch::tensor_detail;
    namespace pm = plamatrix;
    void require(bool value, const char* message)
    {
        if (!value)
            throw std::runtime_error(message);
    }

    void compaction(pm::Device device)
    {
        for (const pm::Index count : {0, 1, 2, 7, 32, 127, 128, 129, 256, 257, 512, 1024})
        {
            for (int pattern = 0; pattern < 4; ++pattern)
            {
                std::vector<std::uint8_t> values(static_cast<std::size_t>(count + 4), 0);
                std::vector<pm::Index> expected;
                for (pm::Index i = 0; i < count; ++i)
                {
                    const bool keep = pattern == 1 || (pattern == 2 && i % 2 == 0) || (pattern == 3 && i % 17 == 1);
                    values[i + 2] = keep;
                    if (keep)
                        expected.push_back(i);
                }
                auto mask =
                    pm::from_blob(values.data(), {count + 4}, pm::TensorOptions().dtype(pm::kBool).device(pm::kCPU))
                        .to(device)
                        .narrow(0, 2, count);
                if (count > 0 && count % 2 == 0)
                    mask = mask.view({2, count / 2});
                const auto rows = td::compact(mask);
                require(rows.dtype() == pm::kInt64 && rows.device() == device && rows.dim() == 1,
                        "Compaction must return device Int64 row vector");
                const auto host = rows.cpu();
                require(host.numel() == static_cast<pm::Index>(expected.size()), "Compaction scalar count");
                for (std::size_t i = 0; i < expected.size(); ++i)
                    require(host.data_ptr<pm::Index>()[i] == expected[i], "Compaction scalar stable row order");
            }
        }
        bool rejected = false;
        try
        {
            static_cast<void>(td::compact(pm::ones({3}, pm::TensorOptions().device(device))));
        }
        catch (const std::invalid_argument&)
        {
            rejected = true;
        }
        require(rejected, "Compaction must reject non-Bool masks");
    }

    void largeOrientation(pm::Device device, const plamatch::ExecutionOptions& execution)
    {
#if defined(PLAMATCH_TEST_SPATIAL_ALLOCATIONS) && __has_include(<plamatrix/tensor/ops/hct_pyramid.h>) && \
    __has_include(<plamatrix/tensor/ops/image_keypoints.h>) && __has_include(<plamatrix/tensor/ops/image_filters.h>)
        if (!device.is_cuda()) return;
        constexpr pm::Index count = 65539;
        std::vector<float> gradient(32 * 32), rows(count * td::Columns);
        for (std::size_t i = 0; i < gradient.size(); ++i) gradient[i] = float(i % 32) / 32;
        for (pm::Index i = 0; i < count; ++i)
        {
            auto* p = rows.data() + i * td::Columns;
            p[td::X] = i == 65536 ? 0.5f : 15.5f;
            p[td::Y] = 15.5f;
            p[td::Scale] = 1;
            p[td::Level] = float(1 + i % 3);
        }
        const auto cpu = pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32);
        const auto image = pm::from_blob(gradient.data(), {32, 32}, cpu).to(device);
        const auto points = pm::from_blob(rows.data(), {count, td::Columns}, cpu).to(device);
        const td::DeviceFeatures input{points, td::indices(count, points), {}};
        const auto before = pm::cudaMemoryStats(device).allocations;
        const auto oriented = td::orient(image, input, true, execution, 5);
        const auto requests = pm::cudaMemoryStats(device).allocations - before;
        const auto ids = oriented.detector.cpu();
        require(ids.numel() == count - 1, "uncapped orientation count at batch boundary");
        for (pm::Index i = 0; i < ids.numel(); ++i)
            require(ids.data_ptr<pm::Index>()[i] == i + (i >= 65536), "orientation order across batches");
        std::cout << "Uncapped orientation allocation requests=" << requests << '\n';
        require(requests < 100, "uncapped HCT fell back to per-level Tensor peak calculations");
        const auto mixed = td::orientHctPyramid({image, image, image}, input, execution);
        require(mixed.detector.eq(oriented.detector).sum().item<pm::Index>() == ids.numel() &&
                    mixed.points.eq(oriented.points).sum().item<pm::Index>() == oriented.points.numel(),
                "cross-level HCT histogram batches differ from a single plane");
#endif
    }

    void hctExport(pm::Device device, const plamatch::ExecutionOptions& execution)
    {
        constexpr int n = 12;
        float rows[n][td::Columns]{};
        pm::Index ids[n]{};
        std::uint8_t bytes[n][64]{};
        for (int i = 0; i < n; ++i)
        {
            const int octave = i / 2;
            rows[i][td::X] = 12.21f + octave;
            rows[i][td::Y] = 10.34f + octave;
            rows[i][td::Scale] = 2.125f;
            rows[i][td::Octave] = float(octave);
            rows[i][td::Polarity] = i < 6 ? -1.f : 1.f;
            rows[i][td::Angle] = float(i) / 8;
            ids[i] = 100 + 3 * octave;
            for (int k = 0; k < 64; ++k) bytes[i][k] = std::uint8_t(i * 64 + k);
        }
        const auto cpu = pm::TensorOptions().device(pm::kCPU);
        const td::DeviceFeatures features{
            pm::from_blob(rows, {n, td::Columns}, cpu.dtype(pm::kFloat32)).to(device),
            pm::from_blob(ids, {n}, cpu.dtype(pm::kInt64)).to(device),
            pm::from_blob(bytes, {n, 64}, cpu.dtype(pm::kUInt8)).to(device)};
        for (float scale : {0.5f, 1.f, 2.f, 4.f, 8.f})
        {
            plamatch::HctFeatures output{8192, 8192, {}, {}};
#ifdef PLAMATCH_TEST_SPATIAL_ALLOCATIONS
            const auto before = device.is_cuda() ? pm::cudaMemoryStats(device).allocations : 0;
#endif
            td::exportFeatures(features, output.keypoints, &output.descriptors, nullptr, scale, execution);
            require(output.keypoints.size() == n && output.descriptors.size() == n, "HCT export shape");
            for (int i = 0; i < n; ++i)
            {
                const float factor = std::ldexp(scale, i / 2);
                const auto& p = output.keypoints[i];
                require(p.x == (rows[i][td::X] - 0.5f) * factor && p.y == (rows[i][td::Y] - 0.5f) * factor &&
                            p.scale == rows[i][td::Scale] * factor && p.orientation == rows[i][td::Angle] &&
                            p.detectorId == std::size_t(ids[i]) && p.sourceId == std::size_t(i / 2 * 2) &&
                            std::equal(output.descriptors[i].begin(), output.descriptors[i].end(), bytes[i]),
                        "HCT export must preserve Float32 geometry, identities and descriptor rows");
            }
#ifdef PLAMATCH_TEST_SPATIAL_ALLOCATIONS
            if (device.is_cuda())
                require(pm::cudaMemoryStats(device).allocations == before, "HCT export allocated CUDA temporaries");
#endif
        }
    }

    void packedMatching(pm::Device device, const plamatch::ExecutionOptions& execution)
    {
        std::mt19937 random(521);
        const auto make = [&](std::size_t count)
        {
            plamatch::HctFeatures features{1024, 1024, {}, {}};
            for (std::size_t i = 0; i < count; ++i)
            {
                features.keypoints.push_back({double(10 + i % 100), double(20 + i / 100), 1, 0, 1, i, i, 1});
                plamatch::BinaryDescriptor descriptor;
                for (auto& byte : descriptor)
                    byte = static_cast<std::uint8_t>(random());
                descriptor[62] &= 3;
                descriptor[63] = 0;
                features.descriptors.push_back(descriptor);
            }
            features.validate();
            return features;
        };
        auto first = make(129), second = make(513);
        second.descriptors[0] = first.descriptors[0];
        second.descriptors[512] = first.descriptors[0];
        first.descriptors[128] = second.descriptors[511];
        const auto a = td::uploadMatch(first, device), b = td::uploadMatch(second, device);
        const auto words = a.descriptor.cpu();
#if defined(PLAMATRIX_TENSOR_DISTANCE_API)
        if (device.is_cuda())
        {
            require(words.dtype() == pm::kUInt8 && words.size(1) == 64, "CUDA HCT must keep 64 bytes per row");
            for (std::size_t row = 0; row < first.descriptors.size(); ++row)
                require(std::equal(first.descriptors[row].begin(), first.descriptors[row].end(),
                                   words.data_ptr<std::uint8_t>() + row * 64),
                        "CUDA HCT upload changed MLDB bytes");

            plamatch::MatchOptions options;
            options.execution = execution;
            options.localConsistency = false;
            for (const bool grouped : {false, true})
            {
                auto sample = make(130);
                // Exact duplicates across polarities must never compete for the same top-2.
                for (std::size_t i = 0; i < 65; ++i)
                {
                    const auto negative = grouped ? i : 2 * i;
                    const auto positive = grouped ? i + 65 : 2 * i + 1;
                    sample.keypoints[negative].polarity = -1;
                    sample.descriptors[positive] = sample.descriptors[negative];
                }
                const plamatch::HctIndex index(std::move(sample));
                td::TransferMetrics metrics;
                struct Observe
                {
                    td::TransferMetrics* previous = td::transferMetrics;
                    ~Observe() { td::transferMetrics = previous; }
                } observe;
                td::transferMetrics = &metrics;
                for (int run = 0; run < 2; ++run)
                {
#if defined(PLAMATCH_TEST_SPATIAL_ALLOCATIONS) && __has_include(<plamatrix/tensor/ops/hct_matching.h>)
                    const auto before = pm::cudaMemoryStats(device).allocations;
#endif
                    const auto result = plamatch::matchHct(index, index, options);
#if defined(PLAMATCH_TEST_SPATIAL_ALLOCATIONS) && __has_include(<plamatrix/tensor/ops/hct_matching.h>)
                    if (run)
                        require(pm::cudaMemoryStats(device).allocations - before <= 48,
                                "HCT cached small matches scheduled too many temporaries");
#endif
                    require(index.deviceUploadCount() == 1 && result.directionalCount == 260 &&
                                result.matches.size() == 130, "HCT polarity grouping and index reuse");
                    for (std::size_t i = 0; i < result.matches.size(); ++i)
                    {
                        const auto& match = result.matches[i];
                        require(match.first == i && match.second == i && match.firstDescriptor == i &&
                                    match.secondDescriptor == i && match.distance == 0 && match.ratio == 0,
                                "HCT grouped and interleaved row identity");
                    }
                    if (grouped)
                        require(metrics.uploadBytes == 130 * (64 + 2 * sizeof(float) + 2 * sizeof(pm::Index)),
                                "Already grouped CUDA descriptors should not upload per-row polarity");
                }
            }
        }
        else
#endif
        {
            require(words.dtype() == pm::kInt64 && words.size(1) == 32, "HCT packed descriptor shape/dtype");
            for (std::size_t row = 0; row < first.descriptors.size(); ++row)
                for (std::size_t lane = 0; lane < 32; ++lane)
                {
                    const auto expected = pm::Index(first.descriptors[row][lane * 2]) |
                                          (pm::Index(first.descriptors[row][lane * 2 + 1]) << 8);
                    require(words.data_ptr<pm::Index>()[row * 32 + lane] == expected,
                            "HCT byte pair packing must not depend on host endianness");
                }
        }
        td::DeviceNearest reverse;
        const auto nearest = td::nearestDevice(a.descriptor, b.descriptor, true, execution, &reverse);
        const auto oracle = td::nearestDevice(b.descriptor, a.descriptor, true, execution);
        const auto ri = reverse.indices.cpu(), oi = oracle.indices.cpu();
        const auto rd = reverse.distances.cpu(), od = oracle.distances.cpu();
        require(ri.numel() == oi.numel() && rd.numel() == od.numel() &&
                std::equal(ri.data_ptr<pm::Index>(), ri.data_ptr<pm::Index>() + ri.numel(), oi.data_ptr<pm::Index>()) &&
                std::equal(rd.data_ptr<float>(), rd.data_ptr<float>() + rd.numel(), od.data_ptr<float>()),
                "packed Hamming reverse tile equivalence");
        const auto ids = nearest.indices.cpu(), values = nearest.distances.cpu();
        for (std::size_t row = 0; row < first.descriptors.size(); ++row)
        {
            std::vector<std::pair<std::uint32_t, std::size_t>> expected;
            for (std::size_t target = 0; target < second.descriptors.size(); ++target)
                expected.emplace_back(plamatch::hammingDistance(first.descriptors[row], second.descriptors[target]),
                                      target);
            std::partial_sort(expected.begin(), expected.begin() + 2, expected.end());
            for (std::size_t rank = 0; rank < 2; ++rank)
            {
                require(ids.data_ptr<pm::Index>()[row * 2 + rank] == static_cast<pm::Index>(expected[rank].second),
                        "packed Hamming top-2 identities/ties across query and target tile boundaries");
                require(values.data_ptr<float>()[row * 2 + rank] == expected[rank].first,
                        "packed Hamming distance must equal the byte scalar oracle exactly");
            }
        }
        require(ids.data_ptr<pm::Index>()[0] == 0 && ids.data_ptr<pm::Index>()[1] == 512,
                "equal Hamming distances across target blocks must prefer original row order");
        std::cout << "Packed Hamming scalar oracle, byte order and cross-tile top-2 ties passed\n";
    }

    void siftMatching(pm::Device device, const plamatch::ExecutionOptions& execution)
    {
        // A small exact difference in the last component must survive reduction.
        // Two identical targets straddle the CUDA 1024-row chunk boundary.
        const auto options = pm::TensorOptions().device(device).dtype(pm::kFloat32);
        auto a = pm::full({3, 128}, 0.5, options);
        auto b = pm::full({1025, 128}, 0.5, options);
        constexpr float step = 1.0f / 65536;
        a.select(0, 1).select(0, 127).fill_(0.5f + 3 * step);
        b.select(1, 127).fill_(0.5f + 4 * step);
        for (const auto row : {7, 1024})
            b.select(0, row).select(0, 127).fill_(0.5f + step);
        td::DeviceNearest reverse;
        const auto forward = td::nearestDevice(a, b, false, execution, &reverse);
        const auto check = [&](const td::DeviceNearest& result, pm::Index row, pm::Index first,
                               pm::Index second, float d1, float d2)
        {
            require(result.indices.device() == device && result.distances.device() == device, "SIFT result device");
            const auto ids = result.indices.select(0, row).cpu();
            const auto d = result.distances.select(0, row).cpu();
            require(ids.data_ptr<pm::Index>()[0] == first && ids.data_ptr<pm::Index>()[1] == second,
                    "SIFT top-2 tie order");
            require(d.data_ptr<float>()[0] == d1 && d.data_ptr<float>()[1] == d2,
                    "SIFT direct squared distance");
        };
        constexpr float unit = step * step;
        check(forward, 0, 7, 1024, unit, unit);
        check(forward, 1, 0, 1, unit, unit);
        check(reverse, 1024, 0, 2, unit, unit);
        check(reverse, 0, 1, 0, unit, 16 * unit);
        const auto single = td::nearestDevice(a, b.narrow(0, 7, 1), false, execution);
        check(single, 0, 0, 0, unit, std::numeric_limits<float>::infinity());
        std::cout << "SIFT close descriptors, bidirectional ties and singleton padding passed\n";
    }

    void distanceMedian(pm::Device device, const plamatch::ExecutionOptions& execution)
    {
        std::mt19937 random(937);
        for (const int count : {1, 8, 511, 512, 513, 4097})
        {
            for (const int pattern : {0, 1, 2, 3, 4})
            {
                std::vector<float> values(count);
                for (auto& value : values)
                {
                    if (pattern == 0)
                        value = std::bit_cast<float>(static_cast<std::uint32_t>(random() % 0x7f800001U));
                    else if (pattern == 1)
                        value = 0;
                    else if (pattern == 2)
                        value = std::numeric_limits<float>::infinity();
                    else if (pattern == 3)
                        value = std::bit_cast<float>(static_cast<std::uint32_t>(1 + random() % 512));
                    else
                        value = float(random() % 17);
                }
                auto expected = values;
                std::nth_element(expected.begin(), expected.begin() + count / 2, expected.end());
                const auto input =
                    pm::from_blob(values.data(), {count}, pm::TensorOptions().dtype(pm::kFloat32)).to(device);
                const auto actual = td::upperMedianDistance(input, execution).item<float>();
                require(std::bit_cast<std::uint32_t>(actual) == std::bit_cast<std::uint32_t>(expected[count / 2]),
                        "upper distance median must exactly match independent nth_element, including ties/infinity");
            }
        }
        std::cout << "Exact Float32 distance median scalar oracle passed\n";
    }

    void order(pm::Device device, const plamatch::ExecutionOptions& execution)
    {
        for (const int count : {0, 1, 2, 3, 17, 65, 511, 512, 513})
        {
            std::vector<pm::Index> first(count), second(count);
            for (int i = 0; i < count; ++i)
            {
                first[i] = (pm::Index(1) << 40) + (i * 7) % 5;
                second[i] = -(i % 3);
            }
            const auto options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kInt64);
            const auto a = pm::from_blob(first.data(), {count}, options).to(device);
            const auto b = pm::from_blob(second.data(), {count}, options).to(device);
            const auto actual = td::stableOrder({a, b}, execution).cpu();
            const auto float_key = (a - (pm::Index(1) << 40)).to(pm::kFloat32) - 2.25;
            const auto float_order = td::stableOrder({float_key, b}, execution).cpu();
            std::vector<pm::Index> expected(count);
            std::iota(expected.begin(), expected.end(), pm::Index(0));
            std::stable_sort(expected.begin(),
                             expected.end(),
                             [&](auto x, auto y)
                             { return std::pair{first[x], second[x]} < std::pair{first[y], second[y]}; });
            for (int i = 0; i < count; ++i)
            {
                require(actual.data_ptr<pm::Index>()[i] == expected[i], "stable device lexicographic order");
                require(float_order.data_ptr<pm::Index>()[i] == expected[i], "stable device float order");
            }
        }
        std::vector<pm::Index> input{7, 3, 7, 1, 3, 1, 7}, expected{0, 1, 0, 3, 1, 3, 0};
        const auto tensor =
            pm::from_blob(input.data(), {7}, pm::TensorOptions().device(pm::kCPU).dtype(pm::kInt64)).to(device);
        const auto canonical = td::canonicalSources(tensor, execution).cpu();
        for (int i = 0; i < 7; ++i)
            require(canonical.data_ptr<pm::Index>()[i] == expected[i], "first original canonical row");
        for (const pm::Index count : {17, 512, 513})
        {
            std::vector<pm::Index> repeated(static_cast<std::size_t>(count));
            for (pm::Index i = 0; i < count; ++i)
                repeated[i] = (pm::Index(1) << 40) + (i * 13) % 17;
            const auto ids = pm::from_blob(repeated.data(), {count}, tensor.options().device(pm::kCPU)).to(device);
            const auto actual = td::canonicalSources(ids, execution).cpu();
            for (pm::Index i = 0; i < count; ++i)
            {
                const auto first = std::find(repeated.begin(), repeated.end(), repeated[i]) - repeated.begin();
                require(actual.data_ptr<pm::Index>()[i] == first, "wide canonical identities across size boundary");
            }
        }
        std::vector<pm::Index> wide{pm::Index(1) << 40, 2, 3, 4, 5};
        const auto sums =
            td::prefixSum(pm::from_blob(wide.data(), {5}, tensor.options().device(pm::kCPU)).to(device)).cpu();
        pm::Index total = 0;
        for (int i = 0; i < 5; ++i)
        {
            total += wide[i];
            require(sums.data_ptr<pm::Index>()[i] == total, "wide integer prefix sum");
        }
    }

    void selector(pm::Device device, const plamatch::ExecutionOptions& execution)
    {
        std::mt19937 random(79);
        std::vector<plamatch::hct_detail::Row> rows;
        std::vector<float> data;
        for (std::size_t i = 0; i < 173; ++i)
        {
            plamatch::hct_detail::Row row;
            row.x = float(20 + random() % 81);
            row.y = float(20 + random() % 81);
            row.scale = float(1 + random() % 5);
            row.response = float(random() % 8);
            row.orientation = float(int(random() % 100) - 50) / 10;
            row.level = int(i % 3) + 1;
            row.octave = int(i % 3);
            row.laplacian_sign = i % 2 ? 1 : -1;
            row.detector_id = i;
            rows.push_back(row);
            data.insert(data.end(),
                        {row.x,
                         row.y,
                         row.scale,
                         row.orientation,
                         row.response,
                         float(row.level),
                         float(row.octave),
                         float(row.laplacian_sign),
                         0});
        }
        const auto points =
            pm::from_blob(data.data(), {173, td::Columns}, pm::TensorOptions().device(pm::kCPU)).to(device);
        const auto geometry = [](const auto& row)
        {
            const float factor = std::ldexp(1.0F, row.octave);
            return std::array<float, 4>{
                (row.x - 0.5F) * factor + 0.5F, (row.y - 0.5F) * factor + 0.5F, row.scale * factor, row.response};
        };
        for (const std::size_t limit : {8U, 64U, 128U, 512U})
        {
            const auto expected = plamatch::hct_detail::spatial_select_exact(rows, limit, 0, 512, 512, geometry);
            const auto actual = td::selectSpatial(points, limit, 512, 512, 1, true, execution).cpu();
            require(actual.numel() == static_cast<pm::Index>(expected.size()), "spatial water-fill quota count");
            for (std::size_t i = 0; i < expected.size(); ++i)
                require(actual.data_ptr<pm::Index>()[i] == static_cast<pm::Index>(expected[i].detector_id),
                        "spatial quota, multi-key ties and original row order");
        }
    }

    void largeSelector(pm::Device device, const plamatch::ExecutionOptions& execution)
    {
        if (!device.is_cuda()) return;
        // More than one quota-scan block, with dense duplicate keys, sparse cells,
        // image-edge points and an incomplete final sorting tile.
        constexpr pm::Index count = 13007;
        std::vector<float> data;
        std::mt19937 rng(51);
        for (pm::Index i = 0; i < count; ++i)
        {
            const int level = int(i % 3) + 1;
            const int octave = int(i % 4);
            data.insert(data.end(), {float(rng() % 512), float(rng() % 256), float(1 + rng() % 6),
                                     float(i % 7), float(i % 19), float(level), float(octave),
                                     i % 2 ? -1.f : 1.f, 0.f});
        }
        const auto input = pm::from_blob(data.data(), {count, td::Columns}, pm::TensorOptions().device(pm::kCPU));
        const auto uploaded = input.to(device);
        for (const bool oriented : {false, true})
        {
            const auto expected = td::selectSpatial(input, 4097, 1024, 512, 0.5f, oriented, {});
#ifdef PLAMATCH_TEST_SPATIAL_ALLOCATIONS
            const auto before = pm::cudaMemoryStats(device).allocations;
#endif
            const auto rows = td::selectSpatial(uploaded, 4097, 1024, 512, 0.5f, oriented, execution);
#ifdef PLAMATCH_TEST_SPATIAL_ALLOCATIONS
            const auto requests = pm::cudaMemoryStats(device).allocations - before;
            std::cout << "Spatial selection allocation requests=" << requests << '\n';
            require(requests < 32, "spatial selection still materializes per-key and per-iteration tensors");
#endif
            const auto result = rows.cpu();
            require(result.numel() == 4097 && result.numel() == expected.numel() &&
                        std::equal(result.data_ptr<pm::Index>(), result.data_ptr<pm::Index>() + result.numel(),
                                   expected.data_ptr<pm::Index>()),
                    "large HCT selector differs from stable multi-pass Tensor selection");
        }
    }

    std::vector<pm::Index> scalarFilter(const std::vector<float>& a, const std::vector<float>& b)
    {
        const std::size_t count = a.size() / 2, k = std::min<std::size_t>(10, count);
        const auto neighborhoods = [&](const auto& xy)
        {
            std::vector<std::vector<std::pair<float, std::size_t>>> result(count);
            for (std::size_t q = 0; q < count; ++q)
            {
                for (std::size_t t = 0; t < count; ++t)
                {
                    const float dx = xy[q * 2] - xy[t * 2], dy = xy[q * 2 + 1] - xy[t * 2 + 1];
                    result[q].emplace_back(dx * dx + dy * dy, t);
                }
                std::sort(result[q].begin(), result[q].end());
                result[q].resize(k);
            }
            return result;
        };
        auto na = neighborhoods(a), nb = neighborhoods(b);
        const auto threshold = [&](const auto& nearest)
        {
            std::vector<float> fifth;
            for (const auto& row : nearest)
                fifth.push_back(row[4].first);
            std::sort(fifth.begin(), fifth.end());
            return fifth[count / 2] * 4;
        };
        const float ta = threshold(na), tb = threshold(nb), radius = 512.0F * 0.050000001F;
        std::vector<pm::Index> result;
        for (std::size_t q = 0; q < count; ++q)
        {
            std::vector<std::size_t> sa, sb;
            for (std::size_t r = 0; r < k; ++r)
            {
                if (na[q][r].first <= (r < 5 ? ta : radius * radius))
                    sa.push_back(na[q][r].second);
                if (nb[q][r].first <= (r < 5 ? tb : radius * radius))
                    sb.push_back(nb[q][r].second);
            }
            std::size_t common = 0;
            for (auto i : sa)
                common += std::find(sb.begin(), sb.end(), i) != sb.end();
            if (common >= 3)
                result.push_back(static_cast<pm::Index>(q));
        }
        return result;
    }

    void largeLocal(pm::Device device, const plamatch::ExecutionOptions& execution)
    {
#if defined(PLAMATCH_TEST_SPATIAL_ALLOCATIONS) && __has_include(<plamatrix/tensor/ops/nearest_xy.h>)
        if (!device.is_cuda()) return;
        constexpr int count = 1031;
        std::vector<float> a, b;
        for (int i = 0; i < count; ++i)
        {
            // Repeated positions and equidistant neighbors across two full 512-row tiles.
            const float x = float(8 * (i % 32)), y = float(8 * ((i / 32) % 32));
            a.insert(a.end(), {x, y});
            b.insert(b.end(), {i % 7 ? x + 2 : 300 - x, i % 5 ? y + 3 : 300 - y});
        }
        const auto cpu = pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32);
        const auto x = pm::from_blob(a.data(), {count, 2}, cpu).to(device);
        const auto y = pm::from_blob(b.data(), {count, 2}, cpu).to(device);
        const auto expected = scalarFilter(a, b);
        const auto before = pm::cudaMemoryStats(device).allocations;
        const auto actual = td::localFilter(x, y, 512, 512, execution).cpu();
        const auto requests = pm::cudaMemoryStats(device).allocations - before;
        require(actual.numel() == static_cast<pm::Index>(expected.size()) &&
                    std::equal(expected.begin(), expected.end(), actual.data_ptr<pm::Index>()),
                "large local consistency differs from stable brute-force neighbors");
        std::cout << "Local filtering allocation requests=" << requests << '\n';
#if __has_include(<plamatrix/tensor/ops/hct_matching.h>)
        require(requests <= 24, "local consistency scheduled too many temporaries");
#else
        require(requests < 128, "local consistency allocated pairwise distance tiles");
#endif
#endif
    }

    void local(pm::Device device, const plamatch::ExecutionOptions& execution)
    {
        std::mt19937 random(97);
        std::vector<float> a, b;
        for (int i = 0; i < 23; ++i)
        {
            const float x = float(random() % 300), y = float(random() % 300);
            a.insert(a.end(), {x, y});
            b.insert(b.end(), {i < 16 ? x + 8 : float(random() % 300), i < 16 ? y + 6 : float(random() % 300)});
        }
        const auto options = pm::TensorOptions().device(pm::kCPU);
        const auto x = pm::from_blob(a.data(), {23, 2}, options).to(device),
                   y = pm::from_blob(b.data(), {23, 2}, options).to(device);
        const auto actual = td::localFilter(x, y, 512, 512, execution).cpu();
        const auto expected = scalarFilter(a, b);
        require(actual.numel() == static_cast<pm::Index>(expected.size()),
                "local consistency count against brute-force oracle");
        for (std::size_t i = 0; i < expected.size(); ++i)
            require(actual.data_ptr<pm::Index>()[i] == expected[i], "local consistency identities against oracle");
        require(td::localFilter(x.narrow(0, 0, 7), y.narrow(0, 0, 7), 512, 512, execution).numel() == 0,
                "local consistency requires more than seven matches");
        const auto small = x.narrow(0, 0, 8).clone();
        for (int repeat = 0; repeat < 8; ++repeat)
        {
            const auto translated = td::localFilter(small, small + 3, 96, 96, execution).cpu();
            require(translated.numel() == 8, "eight exact translations must survive repeated local filtering");
            for (pm::Index i = 0; i < 8; ++i)
                require(translated.data_ptr<pm::Index>()[i] == i, "small translated local-filter row identity");
        }
    }

    void matching(const plamatch::ExecutionOptions& execution)
    {
        plamatch::HctFeatures a{32, 32, {}, {}};
        for (std::size_t i = 0; i < 4; ++i)
        {
            const auto detector = std::numeric_limits<std::size_t>::max() - i / 2;
            a.keypoints.push_back({8 + double(i), 8, 1, double(i), 1, detector, (i / 2) * 2, 1});
            plamatch::BinaryDescriptor descriptor{};
            for (std::size_t bit = 0; bit < i * 100; ++bit)
                descriptor[bit / 8] |= std::uint8_t(1U << (bit % 8));
            a.descriptors.push_back(descriptor);
        }
        plamatch::MatchOptions options;
        options.execution = execution;
        options.localConsistency = false;
        const auto result = plamatch::matchHct(plamatch::HctIndex(a), plamatch::HctIndex(a), options);
        std::cout << "canonical directional=" << result.directionalCount << " before=" << result.beforeLocalFilter
                  << " final=" << result.matches.size() << '\n';
        require(result.directionalCount == 8 && result.beforeLocalFilter == 2 && result.matches.size() == 2,
                "orientation canonicalization and full-width unsigned detector identities");
        require(result.matches[0].first == 0 && result.matches[0].second == 0 && result.matches[1].first == 2 &&
                    result.matches[1].second == 2,
                "canonical matching row identities");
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
        std::cout << "Postprocess device=" << td::deviceName(device) << '\n';
        hctExport(device, execution);
        largeOrientation(device, execution);
        compaction(device);
        packedMatching(device, execution);
        siftMatching(device, execution);
        distanceMedian(device, execution);
        std::cout << "Compaction scalar counts and row order passed\n";
        order(device, execution);
        std::cout << "Stable order and canonical identities passed\n";
        selector(device, execution);
        largeSelector(device, execution);
        std::cout << "Spatial quota scalar oracle passed\n";
        local(device, execution);
        largeLocal(device, execution);
        std::cout << "Local consistency brute-force oracle passed\n";
        matching(execution);
        std::cout << "Canonical matching passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
