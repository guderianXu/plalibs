#include <algorithm>
#include <atomic>
#include <cmath>
#include <thread>

#include "../compute/tensor_timing.h"
#include "../cpu_features.h"
#include "../parallel_rows.h"

#include "internal.h"
#if defined(PLAMATCH_HAS_PLAMATRIX)
#include "../compute/tensor_features.h"
#endif

namespace plamatch
{
    namespace
    {
#if defined(PLAMATCH_X86_SIMD)
        PLAMATCH_AVX512 bool validDescriptor512(const SiftDescriptor& values)
        {
            const auto zero = _mm512_setzero_ps(), limit = _mm512_set1_ps(1.00001F);
            __mmask16 valid = 0xffff;
            for (std::size_t i = 0; i < values.size(); i += 16)
            {
                const auto v = _mm512_loadu_ps(values.data() + i);
                valid &= _mm512_cmp_ps_mask(v, zero, _CMP_GE_OQ) & _mm512_cmp_ps_mask(v, limit, _CMP_LE_OQ);
            }
            return valid == 0xffff;
        }
#endif
        bool validDescriptor(const SiftDescriptor& values)
        {
#if defined(PLAMATCH_X86_SIMD)
            if (detail::cpuFeatures().avx512) return validDescriptor512(values);
#endif
            return std::all_of(values.begin(), values.end(), [](float v) { return v >= 0 && v <= 1.00001F; });
        }
    } // namespace

    void SiftFeatures::validate() const
    {
        if (width == 0 || height == 0 || keypoints.size() != descriptors.size())
        {
            throw std::invalid_argument("invalid SIFT dimensions or descriptor count");
        }
        for (std::size_t i = 0; i < keypoints.size(); ++i)
        {
            const auto& point = keypoints[i];
            if (!std::isfinite(point.x) || !std::isfinite(point.y) || point.x < 0 || point.y < 0 || point.x >= width ||
                point.y >= height || !std::isfinite(point.scale) || point.scale <= 0 ||
                !std::isfinite(point.orientation) || !std::isfinite(point.response) ||
                point.sourceId >= keypoints.size() || keypoints[point.sourceId].detectorId != point.detectorId)
            {
                throw std::invalid_argument("invalid SIFT keypoint geometry or identity");
            }
            if (!validDescriptor(descriptors[i]))
                throw std::invalid_argument("SIFT descriptors must be finite normalized nonnegative values");
        }
    }

    void sift_detail::validateExtraction(std::size_t width, std::size_t height, const SiftOptions& options)
    {
        if (width < 16 || height < 16 || options.intervals < 1 || options.intervals > 8 ||
            options.maxOctaves < 1 || options.maxOctaves > 16 || !std::isfinite(options.sigma) || options.sigma < 0.8 ||
            options.sigma > 4 || !std::isfinite(options.contrastThreshold) || options.contrastThreshold <= 0 ||
            options.contrastThreshold > 1 || !std::isfinite(options.edgeThreshold) || options.edgeThreshold <= 0 ||
            options.edgeThreshold > 1000 || options.maxKeypoints > 10'000'000)
        {
            throw std::invalid_argument("invalid SIFT image or scale-space parameters");
        }
    }

    namespace
    {
        template<class F>
        void processPoints(const detail::CpuExtractionJob& job, std::size_t count, std::size_t grain,
                           const ExecutionOptions& execution, const F& apply)
        {
            const auto team = job.team();
            const auto workers = std::max<std::size_t>(1, std::min<std::size_t>(
                {team.limit, std::thread::hardware_concurrency(), count / grain}));
            // The work per feature grows quadratically with its scale.
            // Claim short spans so a few large regions cannot stall a team.
            std::atomic<std::size_t> next{0};
            detail::parallelCpuRows(team, workers, workers, [&](std::size_t, std::size_t, std::size_t)
            {
                for (;;)
                {
                    const auto first = next.fetch_add(grain, std::memory_order_relaxed);
                    if (first >= count) break;
                    detail::checkCancelled(execution);
                    const auto end = std::min(first + grain, count);
                    for (auto i = first; i < end; ++i) apply(i);
                }
            });
        }

        // Stable descending response order is equivalent to sorting the detectors
        // by response, then discovery ID, and emitting each detector's angles in order.
        std::vector<std::size_t> select(sift_detail::Pyramid& pyramid, const SiftOptions& options,
                                        const detail::CpuExtractionJob& job, std::vector<Keypoint>& points)
        {
            using tensor_detail::Stage;
            tensor_detail::StageTimer timer(Stage::Selection);
            auto& detections = pyramid.points;
            const auto rank = [](const auto& a, const auto& b)
            {
                if (a.point.response != b.point.response) return a.point.response > b.point.response;
                return a.id < b.id;
            };
            const auto limit = options.maxKeypoints ? options.maxKeypoints : points.max_size();
            auto sorted = std::min(limit, detections.size());
            if (sorted < detections.size())
                std::nth_element(detections.begin(), detections.begin() + sorted, detections.end(), rank);
            std::sort(detections.begin(), detections.begin() + sorted, rank);

            std::vector<std::size_t> selected;
            points.reserve(sorted);
            selected.reserve(sorted);
            std::vector<sift_detail::Peaks> peaks;
            for (std::size_t first = 0; first < detections.size() && points.size() < limit;)
            {
                // A flat histogram may emit no orientation. Only sort the tail
                // if the first N detectors did not fill N output rows.
                if (first == sorted)
                {
                    std::sort(detections.begin() + sorted, detections.end(), rank);
                    sorted = detections.size();
                }
                const auto count = std::min<std::size_t>(4096, sorted - first);
                timer.next(Stage::Orient);
                peaks.resize(count);
                processPoints(job, count, 32, options.execution, [&](std::size_t i)
                {
                    const auto& d = detections[first + i];
                    peaks[i] = sift_detail::orientations(pyramid.layers[d.layer], d.point);
                });
                timer.next(Stage::Selection);
                for (std::size_t i = 0; i < count && points.size() < limit; ++i)
                {
                    const auto& d = detections[first + i];
                    const auto& c = d.point;
                    const auto source = points.size();
                    for (std::size_t j = 0; j < peaks[i].count && points.size() < limit; ++j)
                    {
                        points.push_back({c.x * d.factor, c.y * d.factor, c.scale * d.factor,
                                          peaks[i].angles[j], c.response, d.id, source, 1});
                        selected.push_back(first + i);
                    }
                }
                first += count;
            }
            return selected;
        }
    } // namespace

    SiftFeatures extractSift(const GrayImage& image, const SiftOptions& options, const GrayImage* valid_mask)
    {
        using tensor_detail::Stage;
        tensor_detail::StageTimer timer(Stage::InputCheck);
        detail::checkCancelled(options.execution);
        if (options.execution.execution == Execution::Cpu) detail::validateGrayLayout(image);
        else image.validate();
        sift_detail::validateExtraction(image.width, image.height, options);
        if (valid_mask)
        {
            valid_mask->validate();
            if (valid_mask->width != image.width || valid_mask->height != image.height)
            {
                throw std::invalid_argument("SIFT mask dimensions differ from image");
            }
        }
        timer.next(Stage::Count);
        if (options.execution.execution != Execution::Cpu)
        {
#if defined(PLAMATCH_HAS_PLAMATRIX)
            return tensor_detail::extractSift(image, options, valid_mask);
#else
            throw std::runtime_error("PlaMatrix integration was not built: enable PLAMATCH_WITH_PLAMATRIX");
#endif
        }
        const detail::CpuExtractionJob job(image.width, image.height, 1, options.execution.cancellation);
        auto pyramid = sift_detail::buildPyramid(image, options, valid_mask, job);
        SiftFeatures result{image.width, image.height, options.rootSift, {}, {}};
        const auto selected = select(pyramid, options, job, result.keypoints);
        timer.next(Stage::Describe);
        result.descriptors.resize(selected.size());
        processPoints(job, selected.size(), 8, options.execution, [&](std::size_t i)
        {
            if (result.keypoints[i].sourceId != i) return;
            const auto& d = pyramid.points[selected[i]];
            auto end = i + 1;
            while (end < selected.size() && selected[end] == selected[i]) ++end;
            sift_detail::describe(pyramid.layers[d.layer], d.point,
                                  std::span(result.keypoints).subspan(i, end - i), options.rootSift,
                                  std::span(result.descriptors).subspan(i, end - i));
        });
        timer.next(Stage::Export);
        detail::checkCancelled(options.execution);
        result.validate();
        return result;
    }
} // namespace plamatch
