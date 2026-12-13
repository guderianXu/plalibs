#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stop_token>
#include <string>
#include <vector>

namespace plamatch
{
    enum class Execution
    {
        Cpu,
        PlaMatrixAuto,
        PlaMatrixGpu ///< Require GPU numerical stages; public input/output and validation remain on the host.
    };

    struct ExecutionOptions
    {
        Execution execution = Execution::Cpu;
        std::stop_token cancellation;
    };

    struct Keypoint
    {
        double x = 0.0;
        double y = 0.0;
        double scale = 1.0;       ///< Gaussian sigma in original image pixels.
        double orientation = 0.0; ///< Radians, x right / y down.
        double response = 0.0;
        std::size_t detectorId = 0;
        std::size_t sourceId = 0; ///< Canonical row of this detector's orientation variants.
        int polarity = 1;
    };

    struct Match
    {
        /// Position rows (canonical for HCT, oriented for SIFT). Keypoint carries detectorId and sourceId.
        std::size_t first = 0;
        std::size_t second = 0;
        double distance = 0.0; ///< Distance between the descriptor rows below (Hamming or L2).
        std::size_t firstDescriptor = first;
        std::size_t secondDescriptor = second;
        double ratio = 0.0; ///< Best/second distance in the winning search direction, forward for SIFT.
    };

    /// Keep the lowest-distance orientation per detector pair, breaking ties by input order.
    /// Returns winning matches in input order. Detector IDs must identify physical points within each image.
    std::vector<Match> uniqueDetectorMatches(std::span<const Keypoint> first,
                                             std::span<const Keypoint> second,
                                             std::span<const Match> matches);

    struct MatchOptions
    {
        float ratio = 0.8F;
        bool mutual = true;           ///< SIFT only; HCT uses bidirectional union + target uniqueness.
        bool localConsistency = true; ///< HCT only.
        ExecutionOptions execution;
        /// CPU SIFT only. 0 keeps exact search. >=2 limits candidates per query in each direction.
        std::size_t siftChecks = 0;
    };

    struct MatchResult
    {
        std::vector<Match> matches;
        std::size_t directionalCount = 0;
        std::size_t beforeLocalFilter = 0;
        std::string execution = "cpu";
    };
} // namespace plamatch
