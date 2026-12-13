#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>

#include "synthetic_image.h"
#include "tensor_diagnostics.h"

namespace plamatch::benchmark_detail
{
    namespace
    {
        template <class Features> void saveFeatures(const Features& features, const std::filesystem::path& path)
        {
            std::filesystem::create_directories(path.parent_path());
            std::ofstream out(path);
            out << std::setprecision(17) << features.width << ' ' << features.height << ' ' << features.keypoints.size()
                << '\n';
            for (std::size_t i = 0; i < features.keypoints.size(); ++i)
            {
                const auto& p = features.keypoints[i];
                out << p.x << ' ' << p.y << ' ' << p.scale << ' ' << p.orientation << ' ' << p.response << ' '
                    << p.detectorId << ' ' << p.sourceId << ' ' << p.polarity;
                for (const auto value : features.descriptors[i])
                    out << ' ' << +value;
                out << '\n';
            }
            if (!out)
                throw std::runtime_error("Cannot write diagnostic snapshot: " + path.string());
        }

        void saveMatches(const MatchResult& result, const std::filesystem::path& path)
        {
            std::filesystem::create_directories(path.parent_path());
            std::ofstream out(path);
            out << std::setprecision(17) << result.directionalCount << ' ' << result.beforeLocalFilter << ' '
                << result.matches.size() << '\n';
            for (const auto& p : result.matches)
                out << p.first << ' ' << p.second << ' ' << p.distance << '\n';
            if (!out)
                throw std::runtime_error("Cannot write diagnostic snapshot: " + path.string());
        }

        template <class Features>
        void checkFeatures(const Features& expected,
                           const Features& actual,
                           const std::string& phase,
                           const DiagnosticOptions& options)
        {
            const auto frame = [](const Keypoint& p)
            { return std::tuple{p.x, p.y, p.scale, p.orientation, p.response, p.detectorId, p.sourceId, p.polarity}; };
            std::size_t row = 0;
            const bool same_count = expected.keypoints.size() == actual.keypoints.size();
            if (same_count)
                while (row < expected.keypoints.size() &&
                       frame(expected.keypoints[row]) == frame(actual.keypoints[row]) &&
                       expected.descriptors[row] == actual.descriptors[row])
                    ++row;
            if (!same_count || row != expected.keypoints.size())
            {
                saveFeatures(expected, options.outputDir / (phase + "-expected.txt"));
                saveFeatures(actual, options.outputDir / (phase + "-actual.txt"));
                throw std::runtime_error(phase + " first difference at row " + std::to_string(row) +
                                         "; snapshots: " + options.outputDir.string());
            }
        }

        template <class Features>
        void checkMatches(const MatchResult& expected,
                          const MatchResult& actual,
                          const Features& a,
                          const Features& b,
                          const std::string& phase,
                          const DiagnosticOptions& options)
        {
            bool same = expected.directionalCount == actual.directionalCount &&
                        expected.beforeLocalFilter == actual.beforeLocalFilter &&
                        expected.matches.size() == actual.matches.size();
            for (std::size_t i = 0; same && i < expected.matches.size(); ++i)
            {
                const auto& x = expected.matches[i];
                const auto& y = actual.matches[i];
                same = std::tie(x.first, x.second, x.distance) == std::tie(y.first, y.second, y.distance);
            }
            if (!same)
            {
                saveFeatures(a, options.outputDir / (phase + "-input-a.txt"));
                saveFeatures(b, options.outputDir / (phase + "-input-b.txt"));
                saveMatches(expected, options.outputDir / (phase + "-expected.txt"));
                saveMatches(actual, options.outputDir / (phase + "-actual.txt"));
                throw std::runtime_error(phase + " changed; snapshots: " + options.outputDir.string());
            }
        }

        template <class Features>
        void report(const char* phase, int iteration, const Features& a, const Features& b, const MatchResult& result)
        {
            std::size_t correct = 0;
            for (const auto& pair : result.matches)
            {
                if (pair.first >= a.keypoints.size() || pair.second >= b.keypoints.size())
                    throw std::runtime_error("Match index outside feature arrays");
                const auto& p = a.keypoints[pair.first];
                const auto& q = b.keypoints[pair.second];
                correct += std::hypot(q.x - p.x - 3, q.y - p.y - 2) < 0.75;
            }
            if (correct * 100 < result.matches.size() * 90)
                throw std::runtime_error("Translation accuracy below 90 percent");
            std::cout << phase << ',' << iteration << ',' << a.keypoints.size() << ',' << b.keypoints.size() << ','
                      << result.directionalCount << ',' << result.beforeLocalFilter << ',' << result.matches.size()
                      << ',' << correct << '\n';
        }
    } // namespace

    void runStability(const DiagnosticOptions& options)
    {
        const auto image = scene(options.size), shifted = translated(image);
        HctOptions hct;
        SiftOptions sift;
        MatchOptions match;
        hct.execution = sift.execution = match.execution = options.execution;
        const auto ha = extractHct(image, hct), hb = extractHct(shifted, hct);
        const auto sa = extractSift(image, sift), sb = extractSift(shifted, sift);
        const HctIndex first(ha), second(hb);
        const auto hm = matchHct(first, second, match), sm = matchSift(sa, sb, match);
        if (options.writeSnapshots)
        {
            saveFeatures(ha, options.outputDir / "reference-hct-a.txt");
            saveFeatures(hb, options.outputDir / "reference-hct-b.txt");
            saveFeatures(sa, options.outputDir / "reference-sift-a.txt");
            saveFeatures(sb, options.outputDir / "reference-sift-b.txt");
            saveMatches(hm, options.outputDir / "reference-hct-matches.txt");
            saveMatches(sm, options.outputDir / "reference-sift-matches.txt");
        }
        if (options.size >= 96 && (hm.matches.empty() || sm.matches.empty()))
        {
            saveFeatures(ha, options.outputDir / "reference-hct-a.txt");
            saveFeatures(hb, options.outputDir / "reference-hct-b.txt");
            saveFeatures(sa, options.outputDir / "reference-sift-a.txt");
            saveFeatures(sb, options.outputDir / "reference-sift-b.txt");
            saveMatches(hm, options.outputDir / "reference-hct-matches.txt");
            saveMatches(sm, options.outputDir / "reference-sift-matches.txt");
            throw std::runtime_error("Synthetic reference unexpectedly produced no matches; snapshots: " +
                                     options.outputDir.string());
        }
        std::cout << "phase,iteration,features_a,features_b,directional,before_local,matches,correct\n";
        report("reference-hct", 0, ha, hb, hm);
        report("reference-sift", 0, sa, sb, sm);
        for (int iteration = 1; iteration <= options.iterations; ++iteration)
        {
            // Frozen host features isolate matching from extraction. Alternate
            // HCT/SIFT to exercise reuse of device buffers across different shapes.
            const auto fixed_hct = matchHct(first, second, match), fixed_sift = matchSift(sa, sb, match);
            checkMatches(hm, fixed_hct, ha, hb, "fixed-hct", options);
            checkMatches(sm, fixed_sift, sa, sb, "fixed-sift", options);
            report("fixed-hct", iteration, ha, hb, fixed_hct);
            report("fixed-sift", iteration, sa, sb, fixed_sift);

            const auto a = extractHct(image, hct), b = extractHct(shifted, hct);
            checkFeatures(ha, a, "extract-hct-a", options);
            checkFeatures(hb, b, "extract-hct-b", options);
            const auto c = extractSift(image, sift), d = extractSift(shifted, sift);
            checkFeatures(sa, c, "extract-sift-a", options);
            checkFeatures(sb, d, "extract-sift-b", options);
            const auto full_hct = matchHct(HctIndex(a), HctIndex(b), match), full_sift = matchSift(c, d, match);
            checkMatches(hm, full_hct, a, b, "pipeline-hct", options);
            checkMatches(sm, full_sift, c, d, "pipeline-sift", options);
            report("pipeline-hct", iteration, a, b, full_hct);
            report("pipeline-sift", iteration, c, d, full_sift);
        }
    }
} // namespace plamatch::benchmark_detail
