#pragma once

#include <numbers>

#include "../common.h"
#include "../image_ops.h"
#include "plamatch/sift.h"

namespace plamatch::sift_detail
{
    struct Candidate
    {
        double x = 0, y = 0, scale = 1, response = 0;
        int level = 0;
    };
    std::vector<Candidate> detect(const std::vector<GrayImage>& gaussian, const SiftOptions& options);
    std::vector<double> orientations(const GrayImage& image, const Candidate& point);
    SiftDescriptor describe(const GrayImage& image, const Candidate& point, double angle, bool root);
} // namespace plamatch::sift_detail
