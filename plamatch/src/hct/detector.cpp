// Adapted from PlaScan PlaMatch-HCT CPU source; see docs/ALGORITHM_REVIEW.md.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "internal.h"

namespace plamatch::hct_detail
{
    Image laplacian_response(const Image& image, float sigma, bool)
    {
        Image result;
        result.width = image.width;
        result.height = image.height;
        result.gray.assign(image.width * image.height, 0.0F);
        const float normalization = sigma * sigma;
        for (std::ptrdiff_t row = 1; row < static_cast<std::ptrdiff_t>(image.height) - 1; ++row)
        {
            const std::size_t y = static_cast<std::size_t>(row);
            for (std::size_t x = 1; x + 1 < image.width; ++x)
            {
                const float center = image.at(x, y);
                result.at(x, y) = (4.0F * center - image.at(x - 1, y) - image.at(x + 1, y) - image.at(x, y - 1) -
                                   image.at(x, y + 1)) *
                                  normalization;
            }
        }
        return result;
    }

    bool solve3x3(const float h[3][3], const float gradient[3], float offset[3])
    {
        // Exact scalar cofactor expansion and grouping used by 0x26E5003--
        // 0x26E518B.  A generic inverse is algebraically equivalent, but its
        // rounding changes a small number of refined extrema and descriptor bits.
        const float cofactor_xz = h[0][1] * h[1][2] - h[1][1] * h[0][2];
        const float cofactor_xx = h[1][1] * h[2][2] - h[1][2] * h[1][2];
        const float cofactor_xy = h[0][2] * h[1][2] - h[2][2] * h[0][1];
        const float determinant =
            h[0][0] * cofactor_xx - (h[2][2] * h[0][1] - h[0][2] * h[1][2]) * h[0][1] + cofactor_xz * h[0][2];
        if (determinant == 0.0F)
            return false;
        const float inverse_determinant = 1.0F / determinant;
        offset[0] = -(cofactor_xz * gradient[2] + (cofactor_xy * gradient[1] + cofactor_xx * gradient[0])) *
                    inverse_determinant;
        const float cofactor_yz = h[0][1] * h[0][2] - h[1][2] * h[0][0];
        offset[1] = -((cofactor_xy * gradient[0] + (h[2][2] * h[0][0] - h[0][2] * h[0][2]) * gradient[1]) +
                      cofactor_yz * gradient[2]) *
                    inverse_determinant;
        const float cofactor_zz = h[0][0] * h[1][1] - h[0][1] * h[0][1];
        offset[2] =
            -(cofactor_yz * gradient[1] + cofactor_xz * gradient[0] + cofactor_zz * gradient[2]) * inverse_determinant;
        return true;
    }

    bool refine_extremum(const Octave& octave, int level, int x, int y, Candidate& candidate)
    {
        const auto value = [&](int dl, int dx, int dy)
        {
            return octave.log[static_cast<std::size_t>(level + dl)].at(static_cast<std::size_t>(x + dx),
                                                                       static_cast<std::size_t>(y + dy));
        };
        const float center = value(0, 0, 0);
        const float gradient[3] = {0.5F * (value(0, 1, 0) - value(0, -1, 0)),
                                   0.5F * (value(0, 0, 1) - value(0, 0, -1)),
                                   0.5F * (value(1, 0, 0) - value(-1, 0, 0))};
        float hessian[3][3]{};
        hessian[0][0] = value(0, 1, 0) + value(0, -1, 0) - 2.0F * center;
        hessian[1][1] = value(0, 0, 1) + value(0, 0, -1) - 2.0F * center;
        hessian[2][2] = value(1, 0, 0) + value(-1, 0, 0) - 2.0F * center;
        // 0x26E4E16--0x26E4F2D does not evaluate the algebraically equivalent
        // left-associated `a-b-c+d`.  Its scalar SSE order is
        // up_left + ((down_right - down_left) - up_right), followed by *0.25.
        // South Building has real cases where those associations differ by one
        // ULP and move the refined response/selector rank.
        const float hxy_difference = value(0, -1, -1) + ((value(0, 1, 1) - value(0, -1, 1)) - value(0, 1, -1));
        hessian[0][1] = hessian[1][0] = hxy_difference * 0.25F;
        hessian[0][2] = hessian[2][0] = 0.25F * (value(1, 1, 0) - value(1, -1, 0) - value(-1, 1, 0) + value(-1, -1, 0));
        hessian[1][2] = hessian[2][1] = 0.25F * (value(1, 0, 1) - value(1, 0, -1) - value(-1, 0, 1) + value(-1, 0, -1));
        float offset[3]{};
        if (!solve3x3(hessian, gradient, offset))
            return false;
        if (std::abs(offset[0]) > 1.0F || std::abs(offset[1]) > 1.0F || std::abs(offset[2]) > 1.0F)
            return false;

        const float det = hessian[0][0] * hessian[1][1] - hessian[0][1] * hessian[0][1];
        if (det <= 0.0F)
            return false;
        const float trace = hessian[0][0] + hessian[1][1];
        if (trace * trace / det >= 12.1F)
            return false;

        // 0x26E52C2/0x26E52D9 first adds the sub-pixel offset to the integer
        // coordinate and only then adds the 0.5 pixel-centre shift.  Reassociating
        // these additions is not bit-equivalent for coordinates around 2^11.
        candidate.x = (offset[0] + static_cast<float>(x)) + 0.5F;
        candidate.y = (offset[1] + static_cast<float>(y)) + 0.5F;
        const float scale_exponent = (static_cast<float>(level) + offset[2]) / static_cast<float>(kIntervals);
        candidate.scale =
            static_cast<float>(std::pow(2.0, static_cast<double>(scale_exponent)) * static_cast<double>(kSigma0));
        const float refined_response =
            center + (gradient[2] * offset[2] + (gradient[1] * offset[1] + gradient[0] * offset[0])) * 0.5F;
        candidate.response = std::abs(refined_response) * static_cast<float>(kIntervals);
        candidate.laplacian_sign = refined_response < 0.0F ? -1 : 1;
        candidate.level = level;
        // The recovered refiner performs this check after sub-pixel/scale
        // interpolation.  It is not a scan-loop border based on the discrete
        // level sigma: border = refined_scale * 7 (0x26E4AA0).
        const float border = candidate.scale * 7.0F;
        if (border > candidate.x || border > candidate.y ||
            candidate.x > static_cast<float>(octave.gaussian[0].width) - border ||
            candidate.y > static_cast<float>(octave.gaussian[0].height) - border)
            return false;
        return true;
    }

    std::vector<Candidate> detect_candidates(const std::vector<Octave>& pyramid, const ExecutionOptions& execution)
    {
        std::vector<Candidate> result;
        for (std::size_t octave_index = 0; octave_index < pyramid.size(); ++octave_index)
        {
            const Octave& octave = pyramid[octave_index];
            const int width = static_cast<int>(octave.gaussian[0].width);
            const int height = static_cast<int>(octave.gaussian[0].height);
            // 0x26E5470 evaluates LoG samples in 2x2x2 blocks.  The eight sample
            // order is level, then y, then x.  The max/min index is updated only
            // on a strict comparison, so the first sample wins an exact tie.
            // Neighbours outside that winning sample's source block are then
            // compared strictly.  This is observably different from testing each
            // sample against all 26 neighbours: flat two-pixel LoG plateaus retain
            // the first sample in the block.
            const auto process_block_row = [&](int block_level, int block_y, std::vector<Candidate>& output)
            {
                for (int block_x = 2; block_x + 2 < width; block_x += 2)
                {
                    struct BlockSample
                    {
                        float value;
                        int level;
                        int x;
                        int y;
                    };
                    std::array<BlockSample, 8> samples{};
                    std::size_t sample_index = 0;
                    for (int level_offset = 0; level_offset < 2; ++level_offset)
                    {
                        const int level = block_level + level_offset;
                        const Image& image = octave.log[static_cast<std::size_t>(level)];
                        for (int y_offset = 0; y_offset < 2; ++y_offset)
                        {
                            for (int x_offset = 0; x_offset < 2; ++x_offset)
                            {
                                const int x = block_x + x_offset;
                                const int y = block_y + y_offset;
                                samples[sample_index++] = {
                                    image.at(static_cast<std::size_t>(x), static_cast<std::size_t>(y)), level, x, y};
                            }
                        }
                    }

                    std::size_t maximum_index = 0;
                    std::size_t minimum_index = 0;
                    for (std::size_t index = 1; index < samples.size(); ++index)
                    {
                        if (samples[index].value > samples[maximum_index].value)
                            maximum_index = index;
                        if (samples[index].value < samples[minimum_index].value)
                            minimum_index = index;
                    }

                    const auto emit_if_extremum = [&](std::size_t index, bool maximum)
                    {
                        const BlockSample& sample = samples[index];
                        if (sample.level > kIntervals || sample.x + 2 >= width || sample.y + 2 >= height)
                            return;
                        for (int dl = -1; dl <= 1; ++dl)
                        {
                            const Image& neighbor = octave.log[static_cast<std::size_t>(sample.level + dl)];
                            for (int dy = -1; dy <= 1; ++dy)
                            {
                                for (int dx = -1; dx <= 1; ++dx)
                                {
                                    if (dl == 0 && dx == 0 && dy == 0)
                                        continue;
                                    const int neighbor_level = sample.level + dl;
                                    const int neighbor_x = sample.x + dx;
                                    const int neighbor_y = sample.y + dy;
                                    const bool inside_source_block =
                                        neighbor_level >= block_level && neighbor_level < block_level + 2 &&
                                        neighbor_x >= block_x && neighbor_x < block_x + 2 && neighbor_y >= block_y &&
                                        neighbor_y < block_y + 2;
                                    if (inside_source_block)
                                        continue;
                                    const float other = neighbor.at(static_cast<std::size_t>(neighbor_x),
                                                                    static_cast<std::size_t>(neighbor_y));
                                    if (maximum ? sample.value <= other : sample.value >= other)
                                        return;
                                }
                            }
                        }
                        Candidate candidate;
                        if (!refine_extremum(octave, sample.level, sample.x, sample.y, candidate))
                            return;
                        candidate.octave = static_cast<int>(octave_index);
                        output.push_back(candidate);
                    };

                    // 0x26E5A2A gates the block maximum against the configured
                    // +response threshold and 0x26E620D gates the minimum
                    // against its negation.  The public default captured at
                    // 0x26E4810 is exactly +0.0, so an all-positive block must
                    // not emit its (positive) minimum, and an all-negative
                    // block must not emit its maximum.
                    if (samples[maximum_index].value >= 0.0F)
                        emit_if_extremum(maximum_index, true);
                    if (minimum_index != maximum_index && samples[minimum_index].value <= -0.0F)
                        emit_if_extremum(minimum_index, false);
                }
            };

            detail::checkCancelled(execution);
            for (int block_level = 1; block_level <= kIntervals; block_level += 2)
                for (int block_y = 2; block_y + 2 < height; block_y += 2)
                    process_block_row(block_level, block_y, result);
        }
        return result;
    }
} // namespace plamatch::hct_detail
