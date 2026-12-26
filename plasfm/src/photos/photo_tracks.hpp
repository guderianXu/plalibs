#pragma once

#include "plasfm/photos.hpp"

#include <plamatch/hct.h>

#include <functional>

namespace plasfm::photos
{
using FeatureViews = std::vector<std::reference_wrapper<const plamatch::HctFeatures>>;

// Components are merged in first-edge order. Use row IDs from the selected
// matcher, without assuming that equal x/y measurements imply a shared ID.
class TrackBuilder
{
public:
    explicit TrackBuilder(const FeatureViews& images);
    void connect(std::size_t first, std::size_t second, std::span<const plamatch::Match> matches);
    void finish(std::span<const Photo> photos, const PhotoOptions& options, PhotoResult& result);

private:
    std::size_t root(std::size_t index);
    const FeatureViews& images_;
    std::vector<std::vector<std::size_t>> sources_;
    std::vector<std::size_t> parents_;
};
} // namespace plasfm::photos
