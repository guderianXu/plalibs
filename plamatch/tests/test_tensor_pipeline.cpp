#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <type_traits>

#include <plamatch/hct.h>
#include <plamatch/sift.h>
#include <plamatch/tensor.h>

#if __has_include(<plamatrix/tensor/ops/hct_pyramid.h>) && __has_include(<plamatrix/tensor/cuda_memory.h>)
#include <plamatrix/tensor/cuda_memory.h>
#define PLAMATCH_TEST_PYRAMID_BATCH
#endif

#include "../src/compute/tensor_backend.h"
#include "../src/compute/tensor_transfer.h"
#include "../src/image_ops.h"

namespace
{
    namespace td = plamatch::tensor_detail;
    namespace pm = plamatrix;

    void require(bool condition, const char* message)
    {
        if (!condition)
        {
            throw std::runtime_error(message);
        }
    }

    template <class Function> void mustThrow(Function function)
    {
        bool failed = false;
        try
        {
            function();
        }
        catch (const std::exception&)
        {
            failed = true;
        }
        require(failed, "explicit unavailable/cancelled execution must throw");
    }

    std::vector<td::Seed> scalarHct(const std::vector<float>& data, int h, int w)
    {
        const auto at = [&](int s, int y, int x) { return data[(s * h + y) * w + x]; };
        std::vector<td::Seed> result;
        for (int level = 1; level <= 3; level += 2)
        {
            for (int y = 2; y + 2 < h; y += 2)
            {
                for (int x = 2; x + 2 < w; x += 2)
                {
                    std::array<td::Seed, 8> samples;
                    int index = 0, hi = 0, lo = 0;
                    for (int s = 0; s < 2; ++s)
                        for (int yy = 0; yy < 2; ++yy)
                            for (int xx = 0; xx < 2; ++xx)
                                samples[index++] = {level + s, y + yy, x + xx};
                    const auto value = [&](int i)
                    {
                        const auto& p = samples[i];
                        return at(p[0], p[1], p[2]);
                    };
                    for (int i = 1; i < 8; ++i)
                    {
                        if (value(i) > value(hi))
                            hi = i;
                        if (value(i) < value(lo))
                            lo = i;
                    }
                    for (const auto [chosen, maximum] : {std::pair{hi, true}, std::pair{lo, false}})
                    {
                        const auto p = samples[chosen];
                        if ((!maximum && hi == lo) || p[0] > 3 || p[1] + 2 >= h || p[2] + 2 >= w ||
                            (maximum ? value(chosen) < 0 : value(chosen) > 0))
                            continue;
                        bool keep = true;
                        for (int ds = -1; ds <= 1; ++ds)
                            for (int dy = -1; dy <= 1; ++dy)
                                for (int dx = -1; dx <= 1; ++dx)
                                {
                                    const int s = p[0] + ds, yy = p[1] + dy, xx = p[2] + dx;
                                    if (s >= level && s < level + 2 && yy >= y && yy < y + 2 && xx >= x && xx < x + 2)
                                        continue;
                                    if (maximum ? value(chosen) <= at(s, yy, xx) : value(chosen) >= at(s, yy, xx))
                                        keep = false;
                                }
                        if (keep)
                            result.push_back(p);
                    }
                }
            }
        }
        return result;
    }

    void extrema(pm::Device device)
    {
        for (const auto [h, w] : {std::pair{19, 21}, std::pair{20, 22}, std::pair{260, 260}, std::pair{262, 262}})
        {
            std::vector<float> data(5 * h * w);
            std::mt19937 rng(19);
            for (auto& v : data)
                v = (int(rng() % 999) - 499) / 1000.0F;
            const auto set = [&](int s, int y, int x, float v) { data[(s * h + y) * w + x] = v; };
            set(1, 10, 10, 2);
            set(1, 10, 11, 2);
            set(3, 6, 14, -2);
            set(3, 6, 15, -2);
            auto volume = pm::from_blob(data.data(), {5, h, w}, pm::TensorOptions().device(pm::kCPU)).to(device);
            const auto actual = td::hctSeeds(volume, {}), expected = scalarHct(data, h, w);
            require(actual == expected, "HCT source-block ties/order/odd borders differ from scalar oracle");
            require(std::find(actual.begin(), actual.end(), td::Seed{1, 10, 10}) != actual.end(),
                    "positive plateau missing");
            require(std::find(actual.begin(), actual.end(), td::Seed{1, 10, 11}) == actual.end(),
                    "second plateau sample retained");
        }
        std::vector<float> values(5 * 19 * 21, 0);
        values[(1 * 19 + 8) * 21 + 8] = 1;
        values[(2 * 19 + 12) * 21 + 12] = -1;
        values[(2 * 19 + 6) * 21 + 5] = values[(2 * 19 + 6) * 21 + 6] = 1;
        const auto volume = pm::from_blob(values.data(), {5, 19, 21}, pm::TensorOptions().device(pm::kCPU)).to(device);
        const auto seeds = td::siftSeeds(volume, 3, 0.01);
        require(seeds == std::vector<td::Seed>{{1, 8, 8}, {2, 12, 12}},
                "SIFT polarity/strict plateau/border/order mismatch");
    }

    plamatch::GrayImage scene()
    {
        plamatch::GrayImage image{160, 160, std::vector<float>(160 * 160, 0.1F)};
        std::mt19937 rng(513);
        for (int i = 0; i < 65; ++i)
        {
            const int cx = 20 + rng() % 110, cy = 20 + rng() % 110;
            const double sigma = 1.2 + (rng() % 35) / 10.0;
            for (int y = 0; y < 160; ++y)
                for (int x = 0; x < 160; ++x)
                    image.at(x, y) += static_cast<float>(
                        0.5 * std::exp(-((x - cx) * (x - cx) + (y - cy) * (y - cy)) / (2 * sigma * sigma)));
        }
        for (auto& v : image.gray)
            v = std::min(1.0F, v);
        return image;
    }

    // Independent Float32 oracle: each pair, product and addition rounds separately.
    plamatch::GrayImage orderedGaussian(const plamatch::GrayImage& image, double sigma)
    {
        const int radius = static_cast<int>(4 * sigma + 1);
        std::vector<float> kernel(radius + 1);
        const float variance = static_cast<float>(sigma * sigma);
        double sum = -1;
        for (int k = 0; k <= radius; ++k)
        {
            kernel[k] = static_cast<float>(std::exp(-0.5 * k * k / variance));
            sum += static_cast<double>(kernel[k] * 2);
        }
        for (auto& weight : kernel)
            weight = static_cast<float>(weight / sum);
        auto source = image, target = image;
        for (int axis = 1; axis >= 0; --axis)
        {
            for (std::size_t y = 0; y < image.height; ++y)
                for (std::size_t x = 0; x < image.width; ++x)
                {
                    volatile float value = source.at(x, y) * kernel[0];
                    for (int k = 1; k <= radius; ++k)
                    {
                        const auto position = axis == 1 ? x : y;
                        const auto end = (axis == 1 ? image.width : image.height) - 1;
                        const auto left = position < std::size_t(k) ? 0 : position - k;
                        const auto right = std::min(end, position + k);
                        volatile float pair = axis == 1 ? source.at(left, y) + source.at(right, y)
                                                        : source.at(x, left) + source.at(x, right);
                        volatile float term = pair * kernel[k];
                        value = value + term;
                    }
                    target.at(x, y) = value;
                }
            source = target;
        }
        return target;
    }

    void images(pm::Device device)
    {
        auto image = scene();
        const auto input = td::upload(image, device);
        for (const double sigma : {0.8, 1.52, 3.1})
        {
            const auto expected = plamatch::detail::gaussianBlur(image, sigma, {});
            const auto actual = td::downloadImage(td::gaussianBlur(input, sigma, {}));
            const auto streaming = td::downloadImage(td::gaussianBlur(input, sigma, {}, false));
            float streaming_error = 0;
            for (std::size_t i = 0; i < actual.gray.size(); ++i)
                streaming_error = std::max(streaming_error, std::abs(actual.gray[i] - streaming.gray[i]));
            require(streaming_error < 2e-6F, "Batched Gaussian exceeds Float32 streaming tolerance");
            float error = 0;
            for (std::size_t i = 0; i < image.gray.size(); ++i)
                error = std::max(error, std::abs(actual.gray[i] - expected.gray[i]));
            require(error < 2e-6F, "Gaussian replicate boundary/coefficients drift");
        }
        for (const auto [h, w] : {std::pair{1, 1}, std::pair{3, 5}, std::pair{79, 81}})
        {
            plamatch::GrayImage tiny{std::size_t(w), std::size_t(h), std::vector<float>(h * w)};
            for (std::size_t i = 0; i < tiny.gray.size(); ++i)
                tiny.gray[i] = float(i % 3) / 2;
            const auto device_image = td::upload(tiny, device);
            const auto batched = td::downloadImage(td::gaussianBlur(device_image, 3.1, {}));
            const auto streaming = td::downloadImage(td::gaussianBlur(device_image, 3.1, {}, false));
            float error = 0;
            for (std::size_t i = 0; i < batched.gray.size(); ++i)
                error = std::max(error, std::abs(batched.gray[i] - streaming.gray[i]));
            require(error < 2e-6F, "Gaussian tiny replicate borders changed");
        }
        const auto up = td::downloadImage(td::upsampleHighest(input));
        const auto expected = plamatch::detail::upsampleHighest(image);
        require(up.width == 319 && up.gray == expected.gray, "HCT 2W-1 upsample differs from scalar");
        const auto down = td::downloadImage(td::decimate(input, 4));
        require(down.gray == plamatch::detail::decimate(image, 4).gray, "decimation geometry differs");
        // Exercise row and column tile boundaries as well as replicate borders.
        for (const auto [h, w] :
             {std::pair{3, 5}, std::pair{257, 263}, std::pair{1, 65540}, std::pair{513, 521}, std::pair{1, 262150}})
        {
            plamatch::GrayImage signed_image{std::size_t(w), std::size_t(h), std::vector<float>(h * w)};
            std::mt19937 rng(702);
            for (auto& sample : signed_image.gray)
                sample = static_cast<float>(static_cast<int>(rng() % 4097) - 2048) / 2048;
            const auto reference = orderedGaussian(signed_image, 4.0);
            const auto ordered = td::downloadImage(td::gaussianBlur(td::upload(signed_image, device), 4.0, {}, false));
            require(std::memcmp(reference.gray.data(), ordered.gray.data(), reference.gray.size() * sizeof(float)) == 0,
                    "Ordered Gaussian changed center-first Float32 rounding or tile boundaries");
        }
    }

    template <class Features> void compare(const Features& cpu, const Features& tensor)
    {
        require(!cpu.keypoints.empty(), "extraction fixture must contain features");
        std::size_t common = 0;
        std::size_t geometry_common = 0;
        for (std::size_t i = 0; i < cpu.keypoints.size(); ++i)
        {
            const auto& p = cpu.keypoints[i];
            const bool geometry_match =
                std::any_of(tensor.keypoints.begin(),
                            tensor.keypoints.end(),
                            [&](const auto& q)
                            { return std::hypot(p.x - q.x, p.y - q.y) < 0.05 && std::abs(p.scale - q.scale) < 0.02; });
            geometry_common += geometry_match;
            const auto found = std::find_if(tensor.keypoints.begin(),
                                            tensor.keypoints.end(),
                                            [&](const auto& q)
                                            {
                                                return std::hypot(p.x - q.x, p.y - q.y) < 0.05 &&
                                                       std::abs(p.scale - q.scale) < 0.02 &&
                                                       std::abs(p.orientation - q.orientation) < 0.02;
                                            });
            if (found == tensor.keypoints.end())
                continue;
            ++common;
            const auto row = static_cast<std::size_t>(found - tensor.keypoints.begin());
            if constexpr (std::is_same_v<Features, plamatch::HctFeatures>)
            {
                require(plamatch::hammingDistance(cpu.descriptors[i], tensor.descriptors[row]) <= 8,
                        "HCT Tensor descriptor drift at corresponding keypoint");
            }
            else
            {
                double squared = 0;
                for (std::size_t d = 0; d < 128; ++d)
                {
                    const double difference = double(cpu.descriptors[i][d]) - tensor.descriptors[row][d];
                    squared += difference * difference;
                }
                // Direction assignment now also runs in Float32 on the device.
                // Its accepted angular difference changes the spatial/orientation
                // vote frame. Fixed-frame descriptor accuracy is tested separately.
                const double tolerance = 0.005 + 2 * std::abs(p.orientation - found->orientation);
                require(squared < tolerance * tolerance, "SIFT descriptor drift exceeds orientation tolerance");
            }
        }
        std::cout << "CPU/Tensor features=" << cpu.keypoints.size() << '/' << tensor.keypoints.size()
                  << " geometry=" << geometry_common << " oriented=" << common << '\n';
        require(geometry_common >= 0.95 * cpu.keypoints.size(),
                "Tensor extraction geometry differs from CPU reference");
        const double direction_fraction = std::is_same_v<Features, plamatch::HctFeatures> ? 0.95 : 0.90;
        require(common >= direction_fraction * cpu.keypoints.size(),
                "Tensor orientation peaks differ from CPU reference");
        require(std::abs(double(cpu.keypoints.size()) - tensor.keypoints.size()) <= 0.1 * cpu.keypoints.size(),
                "Tensor feature count drift");
        require(tensor.execution.find("refine, orientation,") != std::string::npos &&
                    tensor.execution.find("cpu (") == std::string::npos,
                "Tensor feature stages must remain on the selected device");
    }

    template <typename Features> void sameFeatures(const Features& a, const Features& b)
    {
        require(a.width == b.width && a.height == b.height && a.execution == b.execution &&
                    a.descriptors == b.descriptors && a.keypoints.size() == b.keypoints.size(),
                "resident descriptors, shape or device changed");
        for (std::size_t i = 0; i < a.keypoints.size(); ++i)
        {
            const auto& x = a.keypoints[i];
            const auto& y = b.keypoints[i];
            require(x.x == y.x && x.y == y.y && x.scale == y.scale && x.orientation == y.orientation &&
                        x.response == y.response && x.detectorId == y.detectorId && x.sourceId == y.sourceId &&
                        x.polarity == y.polarity,
                    "resident keypoint or identity changed");
        }
    }

    void residentInputs(pm::Device device, const plamatch::ExecutionOptions& execution)
    {
        if (!device.is_cpu() && !device.is_cuda()) return;
        const auto host = scene();
        auto input = td::upload(host, device);
        auto padded = pm::full({163, 173}, -1, input.options());
        auto roi = padded.narrow(0, 2, 160).narrow(1, 3, 160);
        roi.copy_(input);
        auto offset = pm::full({161, 160}, -1, input.options()).narrow(0, 1, 160);
        offset.copy_(input);
        auto mask = pm::ones(roi.sizes(), roi.options());
        mask.narrow(1, 0, 80).fill_(0);
        const auto host_mask = td::downloadImage(mask);
        plamatch::HctOptions h;
        plamatch::SiftOptions s;
        s.rootSift = true;
        h.execution = s.execution = execution;
        const auto a = plamatch::extractHct(host, h, &host_mask);
        const auto b = plamatch::extractSift(host, s);
        require(!a.keypoints.empty() && !b.keypoints.empty(), "resident feature fixture is empty");
        td::TransferMetrics transfers;
        {
            struct Observe
            {
                td::TransferMetrics* previous = td::transferMetrics;
                ~Observe() { td::transferMetrics = previous; }
            } observe;
            td::transferMetrics = &transfers;
            sameFeatures(a, plamatch::extractHctTensor(roi, h, &mask));
            const auto root = plamatch::extractSiftTensor(offset, s);
            require(root.rootSift, "resident RootSIFT option lost");
            sameFeatures(b, root);
            mask.fill_(0);
            require(plamatch::extractSiftTensor(roi, s, &mask).keypoints.empty(), "zero mask ignored");
        }
        require(transfers.uploadBytes == 0, "resident input must never be uploaded again");
        const auto reject = [&](const pm::Tensor& x)
        {
            mustThrow([&] { plamatch::extractHctTensor(x, h); });
            mustThrow([&] { plamatch::extractSiftTensor(x, s); });
        };
        reject({});
        reject(input.view({1, 160, 160}));
        reject(input.to(pm::kUInt8));
        reject(input.narrow(0, 0, 15));
        reject(pm::empty({0, 160}, input.options()));
        for (double value : {-0.01, 1.01, std::numeric_limits<double>::infinity(),
                             std::numeric_limits<double>::quiet_NaN()})
        {
            auto bad = input.clone();
            bad.select(0, 159).select(0, 159).fill_(value);
            reject(bad);
            mustThrow([&] { plamatch::extractSiftTensor(input, s, &bad); });
        }
        auto short_mask = mask.narrow(1, 0, 159);
        mustThrow([&] { plamatch::extractHctTensor(input, h, &short_mask); });
        if (device.is_cuda())
        {
            auto cpu = input.cpu();
            mustThrow([&] { plamatch::extractSiftTensor(input, s, &cpu); });
        }
        h.downscale = 3;
        mustThrow([&] { plamatch::extractHctTensor(input, h); });
        h.downscale = 1;
        s.intervals = 0;
        mustThrow([&] { plamatch::extractSiftTensor(input, s); });
        s.intervals = 3;
        h.execution.execution = s.execution.execution =
            device.is_cuda() ? plamatch::Execution::Cpu : plamatch::Execution::PlaMatrixGpu;
        reject(input);
        std::stop_source cancelled;
        cancelled.request_stop();
        h.execution = s.execution = {execution.execution, cancelled.get_token()};
        reject(input);
        std::cout << "Resident images, offset ROI, masks, cancellation and exact features passed\n";
    }

    void hctInputChecks(pm::Device device, const plamatch::ExecutionOptions& execution)
    {
#if defined(PLAMATRIX_TENSOR_RANGE_API)
        if (!device.is_cuda()) return;
        plamatch::HctOptions options;
        options.execution = execution;
        plamatch::GrayImage input{513, 512, std::vector<float>(513 * 512, 0.5f)};
        auto mask = input;
        td::TransferMetrics metrics;
        struct Observe
        {
            td::TransferMetrics* previous = td::transferMetrics;
            ~Observe() { td::transferMetrics = previous; }
        } observe;
        td::transferMetrics = &metrics;
        auto reject = [&]
        {
            try { plamatch::extractHct(input, options, &mask); }
            catch (const std::invalid_argument&) { return; }
            throw std::runtime_error("HCT accepted invalid input");
        };
        mask.gray.pop_back();
        reject();
        require(!metrics.uploadBytes, "malformed mask storage must be rejected before any upload");
        mask.gray.push_back(1);
        input.gray[0] = -0.0f;
        for (float bad : {-0.001f, 1.001f, std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::quiet_NaN()})
        {
            metrics = {};
            input.gray.back() = bad;
            reject();
            require(metrics.uploadBytes == input.gray.size() * sizeof(float),
                    "large CUDA image must be checked once on its destination before processing the mask");
            metrics = {};
            input.gray.back() = 1;
            mask.gray.back() = bad;
            reject();
            require(metrics.uploadBytes == 2 * input.gray.size() * sizeof(float),
                    "large mask should be checked using the uploaded pixels");
            mask.gray.back() = 0;
        }
#endif
    }

    void hctRowOrder(pm::Device device, const plamatch::ExecutionOptions& execution)
    {
        if (!device.is_cuda()) return;
        const auto image = scene();
        plamatch::HctOptions options;
        options.execution = execution;
        for (std::size_t limit : {0U, 1U, 32U})
        {
            options.maxKeypoints = limit;
#ifdef PLAMATCH_TEST_PYRAMID_BATCH
            const auto before = pm::cudaMemoryStats(device);
#endif
            const auto result = plamatch::extractHct(image, options);
#ifdef PLAMATCH_TEST_PYRAMID_BATCH
            const auto after = pm::cudaMemoryStats(device);
            std::cout << "HCT allocation requests=" << after.allocations - before.allocations << '\n';
            require(after.activeBytes == before.activeBytes, "HCT retained device tensors after export");
            require(after.allocations - before.allocations < 256, "HCT per-layer gather/sort allocation regression");
#endif
            require(!limit || result.keypoints.size() <= limit, "HCT row limit exceeded");
            std::size_t first = 0;
            for (std::size_t i = 0; i < result.keypoints.size(); ++i)
            {
                const auto& p = result.keypoints[i];
                if (i)
                {
                    const auto& prev = result.keypoints[i-1];
                    require(prev.polarity < p.polarity ||
                                (prev.polarity == p.polarity && prev.detectorId <= p.detectorId),
                            "HCT stable polarity/detector ordering");
                    if (prev.detectorId != p.detectorId) first = i;
                }
                require(p.sourceId == first, "canonical HCT row must be first surviving orientation");
            }
        }
    }

    void pipeline(plamatch::Execution mode)
    {
        const auto image = scene();
        auto moved = image;
        std::fill(moved.gray.begin(), moved.gray.end(), 0.1F);
        for (std::size_t y = 0; y + 6 < image.height; ++y)
            for (std::size_t x = 0; x + 8 < image.width; ++x)
                moved.at(x + 8, y + 6) = image.at(x, y);
        plamatch::HctOptions h;
        h.maxKeypoints = 400;
        auto hc = plamatch::extractHct(image, h);
        h.execution.execution = mode;
        auto ha = plamatch::extractHct(image, h), hb = plamatch::extractHct(moved, h);
        compare(hc, ha);
        plamatch::SiftOptions s;
        s.maxKeypoints = 400;
        auto sc = plamatch::extractSift(image, s);
        s.execution.execution = mode;
        auto sa = plamatch::extractSift(image, s), sb = plamatch::extractSift(moved, s);
        compare(sc, sa);
        plamatch::MatchOptions match;
        match.execution.execution = mode;
        const auto check = [](const auto& a, const auto& b, const plamatch::MatchResult& result)
        {
            std::size_t correct = 0;
            for (const auto& m : result.matches)
                correct += std::hypot(b.keypoints[m.second].x - a.keypoints[m.first].x - 8,
                                      b.keypoints[m.second].y - a.keypoints[m.first].y - 6) < 1;
            std::cout << result.execution << " translated=" << result.matches.size() << " correct=" << correct << '\n';
            require(correct >= 10 && correct >= 0.85 * result.matches.size(), "Tensor translated matching accuracy");
        };
        plamatch::HctIndex x(ha), y(hb), z(hb);
        require(x.deviceUploadCount() == 0, "HCT device inputs must be lazy");
        const auto cold = plamatch::matchHct(x, y, match);
        check(ha, hb, cold);
        const auto same = [&](const plamatch::MatchResult& result)
        {
            require(cold.directionalCount == result.directionalCount &&
                    cold.beforeLocalFilter == result.beforeLocalFilter &&
                    cold.matches.size() == result.matches.size(), "HCT cached stage counts");
            for (std::size_t i = 0; i < cold.matches.size(); ++i)
            {
                const auto& a = cold.matches[i];
                const auto& b = result.matches[i];
                require(a.first == b.first && a.second == b.second && a.firstDescriptor == b.firstDescriptor &&
                        a.secondDescriptor == b.secondDescriptor && a.distance == b.distance && a.ratio == b.ratio,
                        "cached HCT identity, order and quality");
            }
        };
        same(plamatch::matchHct(x, z, match));
        same(plamatch::matchHct(x, y, match));
        require(x.deviceUploadCount() == 1 && y.deviceUploadCount() == 1 && z.deviceUploadCount() == 1,
                "each HCT index must upload only once across pairs");
        x.clearDeviceCache();
        same(plamatch::matchHct(x, y, match));
        require(x.deviceUploadCount() == 2 && y.deviceUploadCount() == 1, "explicit HCT cache release");
        check(sa, sb, plamatch::matchSift(sa, sb, match));
        s.rootSift = true;
        require(plamatch::extractSift(image, s).rootSift, "Tensor RootSIFT output flag");
        plamatch::GrayImage mask{160, 160, std::vector<float>(160 * 160, 0)};
        require(plamatch::extractHct(image, h, &mask).keypoints.empty(), "Tensor HCT zero mask");
        require(plamatch::extractSift(image, s, &mask).keypoints.empty(), "Tensor SIFT zero mask");
        plamatch::GrayImage flat{33, 35, std::vector<float>(33 * 35, 0.5F)};
        for (const int factor : {0, 1, 2, 4, 8})
        {
            h.downscale = factor;
            require(plamatch::extractHct(flat, h).keypoints.empty(), "Tensor constant HCT/downscale");
        }
        for (const int intervals : {1, 8})
        {
            s.intervals = intervals;
            require(plamatch::extractSift(flat, s).keypoints.empty(), "Tensor constant SIFT/intervals");
        }
        std::stop_source stop;
        stop.request_stop();
        h.execution.cancellation = stop.get_token();
        mustThrow([&] { plamatch::extractHct(image, h); });
        s.execution.cancellation = stop.get_token();
        mustThrow([&] { plamatch::extractSift(image, s); });
        std::cout << ha.execution << '\n' << sa.execution << '\n';
    }

    void matchingEdges(plamatch::Execution mode)
    {
        plamatch::SiftFeatures q{32, 32, false, {{8, 8, 1, 0, 1, 0, 0, 1}}, {{}}};
        q.descriptors[0][0] = 0.5F;
        plamatch::SiftFeatures t{32, 32, false, {}, {}};
        for (std::size_t i = 0; i < 513; ++i)
        {
            t.keypoints.push_back({8, 8, 1, 0, 1, i, i, 1});
            auto d = q.descriptors[0];
            d[1] = 0.1F;
            t.descriptors.push_back(d);
        }
        t.descriptors[512] = q.descriptors[0];
        t.descriptors[512][1] = 1e-7F;
        t.descriptors[256] = q.descriptors[0];
        t.descriptors[256][1] = 1e-6F;
        plamatch::MatchOptions options;
        options.mutual = false;
        options.execution.execution = mode;
        auto result = plamatch::matchSift(q, t, options);
        require(result.matches.size() == 1 && result.matches[0].second == 512 && result.matches[0].distance > 0,
                "SIFT near-identical top-2 across tiles, including final one-row tile");
        t.descriptors[256] = t.descriptors[512];
        require(plamatch::matchSift(q, t, options).matches.empty(), "SIFT repeated minima across tiles are ambiguous");
        t.keypoints.resize(1);
        t.descriptors.resize(1);
        require(plamatch::matchSift(q, t, options).matches.empty(), "SIFT one target cannot pass ratio");
        t.keypoints.clear();
        t.descriptors.clear();
        require(plamatch::matchSift(q, t, options).matches.empty(), "SIFT empty Tensor target");

        // Both directions span multiple tiles, including singleton tails.
        q.keypoints.clear();
        q.descriptors.clear();
        for (std::size_t i = 0; i < 513; ++i)
        {
            t.keypoints.push_back({8, 8, 1, 0, 1, i, i, 1});
            plamatch::SiftDescriptor d{};
            d[0] = static_cast<float>(i) / 1024;
            t.descriptors.push_back(d);
            if (i % 4 == 0)
            {
                const auto row = q.keypoints.size();
                q.keypoints.push_back({8, 8, 1, 0, 1, row, row, 1});
                q.descriptors.push_back(d);
            }
        }
        options.mutual = true;
        const auto mutual = plamatch::matchSift(q, t, options);
        require(mutual.matches.size() == 129, "SIFT mutual cross-tile count");
        for (const auto& pair : mutual.matches)
            require(pair.second == 4 * pair.first && pair.distance == 0, "SIFT reverse tile offsets");
        q.descriptors.back() = q.descriptors.front();
        require(plamatch::matchSift(q, t, options).matches.size() == 127, "reverse tie across query tiles");
    }
} // namespace

int main(int argc, char** argv)
{
    try
    {
        std::cout << std::unitbuf;
        const bool require_gpu = argc == 2 && std::string(argv[1]) == "--require-gpu";
        plamatch::ExecutionOptions options;
        options.execution = require_gpu ? plamatch::Execution::PlaMatrixGpu : plamatch::Execution::PlaMatrixAuto;
        const auto device = td::resolveDevice(options);
        std::cout << "Tensor integration device=" << td::deviceName(device) << '\n';
        images(device);
        std::cout << "Image tensor operations passed\n";
        extrema(device);
        std::cout << "Extrema scalar oracles passed\n";
        matchingEdges(options.execution);
        std::cout << "Matching boundaries passed\n";
        residentInputs(device, options);
        hctInputChecks(device, options);
        hctRowOrder(device, options);
        pipeline(options.execution);
        if (device.is_cpu())
        {
            options.execution = plamatch::Execution::PlaMatrixGpu;
            mustThrow([&] { td::resolveDevice(options); });
            plamatch::SiftFeatures empty{32, 32, false, {}, {}};
            plamatch::MatchOptions match;
            match.execution = options;
            mustThrow([&] { plamatch::matchSift(empty, empty, match); });
            plamatch::HctIndex empty_hct(plamatch::HctFeatures{32, 32, {}, {}});
            mustThrow([&] { plamatch::matchHct(empty_hct, empty_hct, match); });
            plamatch::HctOptions h;
            h.execution = options;
            mustThrow([&] { plamatch::extractHct(scene(), h); });
            plamatch::SiftOptions s;
            s.execution = options;
            mustThrow([&] { plamatch::extractSift(scene(), s); });
        }
        std::cout << "Tensor integration contracts passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
