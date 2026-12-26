#include "plamatch/guided_hct.h"

#include <algorithm>
#include <cmath>
#include <future>
#include <iostream>
#include <random>
#include <stdexcept>

namespace
{
    void check(bool value, const char* message)
    {
        if (!value)
            throw std::runtime_error(message);
    }

    plamatch::GrayImage texture()
    {
        plamatch::GrayImage image{480, 384, {}};
        image.gray.resize(image.width * image.height);
        std::mt19937 rng(27);
        for (std::size_t y = 0; y < image.height; y += 4)
            for (std::size_t x = 0; x < image.width; x += 4)
            {
                const float value = static_cast<float>(rng() & 255U) / 255;
                for (std::size_t i = y; i < y + 4; ++i)
                    for (std::size_t j = x; j < x + 4; ++j)
                        image.at(j, i) = value;
            }
        return image;
    }
}

int main()
try
{
    const auto image = texture();
    plamatch::GuidedHctOptions options;
    options.seedLimit = 320;
    options.detailLimit = 640;
    plamatch::GuidedHctBuilder builder;
    auto a = builder.extract(image, options);
    auto b = builder.extract(image, options);
    const auto& seeds = a.seeds.features();
    seeds.validate();
    a.detail.validate();
    std::cout << "features " << seeds.keypoints.size() << " " << a.detail.keypoints.size() << '\n';
    check(seeds.keypoints.size() == options.seedLimit, "seed quota");
    check(a.detail.keypoints.size() > seeds.keypoints.size() &&
          a.detail.keypoints.size() <= options.detailLimit, "detail quota");
    for (std::size_t i = 0; i < a.detail.keypoints.size(); ++i)
        check(a.detail.keypoints[i].sourceId == i, "distinct detail orientations");

    auto matches = plamatch::matchGuidedHct(a, b);
    std::cout << "matches " << matches.seeds.matches.size() << " " << matches.expanded.matches.size() << '\n';
    const auto canonical = std::count_if(seeds.keypoints.begin(), seeds.keypoints.end(), [&](const auto& p)
        { return &p == &seeds.keypoints[p.sourceId]; });
    check(matches.seeds.matches.size() >= static_cast<std::size_t>(canonical) * 9 / 10, "self seeds");
    check(matches.expanded.matches.size() > 330, "self guided matches");
    for (const auto& m : matches.expanded.matches)
        check(m.first == m.second && m.firstDescriptor == m.first &&
              m.secondDescriptor == m.second && m.distance == 0, "guided descriptor identity");
    check(matches.expanded.beforeLocalFilter >= matches.expanded.matches.size(), "filter count");

    const auto verify = [&]
    {
        const auto again = plamatch::matchGuidedHct(a, b);
        const auto& current = again.expanded.matches;
        check(current.size() == matches.expanded.matches.size(), "concurrent match count");
        for (std::size_t i = 0; i < current.size(); ++i)
        {
            const auto& previous = matches.expanded.matches[i];
            check(current[i].first == previous.first && current[i].second == previous.second &&
                  current[i].ratio == previous.ratio, "concurrent order");
        }
    };
    auto task = std::async(std::launch::async, verify);
    verify();
    task.get();
    // A strict nearest-two ratio alone is not enough for guided expansion
    // when a polarity grid holds too few candidates for a reliable search.
    auto sparse = options;
    sparse.detailLimit = 160;
    auto reduced = builder.extract(image, sparse);
    const auto few = plamatch::matchGuidedHct(reduced, reduced);
    check(few.seeds.matches.size() >= 10 && few.expanded.matches.empty(), "sparse detail gate");
    auto wrongSize = builder.extract(image, options);
    ++wrongSize.detail.width;
    try
    {
        (void)plamatch::matchGuidedHct(a, wrongSize);
        throw std::logic_error("accepted incompatible seed and detail geometries");
    }
    catch (const std::invalid_argument&) {}
    auto invalid = options;
    invalid.detailLimit = 0;
    try
    {
        (void)builder.extract(image, invalid);
        throw std::logic_error("accepted invalid detail limit");
    }
    catch (const std::invalid_argument&) {}

    auto flat = image;
    std::fill(flat.gray.begin(), flat.gray.end(), 0.5F);
    const auto empty = builder.extract(flat, options);
    check(plamatch::matchGuidedHct(a, empty).expanded.matches.empty(), "flat input");
    std::stop_source stop;
    stop.request_stop();
    plamatch::MatchOptions cancelled;
    cancelled.execution.cancellation = stop.get_token();
    options.cancellation = stop.get_token();
    try
    {
        (void)builder.extract(image, options);
        throw std::logic_error("ignored extraction cancellation");
    }
    catch (const std::runtime_error&) {}
    try
    {
        (void)plamatch::matchGuidedHct(a, b, cancelled);
        throw std::logic_error("ignored cancellation");
    }
    catch (const std::runtime_error&) {}
    return 0;
}
catch (const std::exception& e)
{
    std::cerr << e.what() << '\n';
    return 1;
}
