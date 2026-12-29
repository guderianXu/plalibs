#pragma once

#include "plasfm/sfm.hpp"

#include <filesystem>
#include <span>
#include <string>

namespace plasfm
{

enum class PhotoMatcher
{
    GuidedHct, ///< Scale-ranked seed matches guide a second, local Hamming search.
    Hct,       ///< Single-pass PlaMatch HCT with canonical detector identities.
};

/// Execution device for feature extraction and pair matching only.
enum class PhotoExecution { Cpu, PlaMatrixAuto, PlaMatrixGpu };

struct Photo
{
    std::filesystem::path path;
    /** Optional same-size validity raster. Zero suppresses the entire track. */
    std::filesystem::path mask;
};

struct PhotoOptions
{
    /** Positive values supply a shared initial focal in original pixels.
     * Zero requests automatic initialization and focal refinement during growth. */
    double focalLengthPixels = 0;
    PhotoMatcher matcher = PhotoMatcher::GuidedHct;
    std::size_t keypointsPerMegapixel = 8000;
    std::size_t tiePointsPerImage = 4000; ///< Spatial selection quota, 0 keeps all.
    int downscale = 1; ///< HCT scale, 0 (upsample), 1, 2, 4 or 8.
    bool filterStationary = true;
    bool expandMasks = true; ///< Also reject clusters of masked projections.
    /** Poses always start uninitialized. Disable refineSharedIntrinsics for
     * adaptive calibration during final BA as well as during registration. */
    Options solver{.refineSharedIntrinsics = true};
    /** Fail before registration if the matches do not constrain a focal
     * length. Only applies when focalLengthPixels is zero. */
    bool requireGeometricFocal = false;
    /** Optional undirected matching graph. One-based IDs in photo order.
     * Duplicate edges are coalesced. An explicitly empty graph is invalid. */
    std::optional<std::vector<std::array<EntityId, 2>>> candidatePairs;
    PhotoExecution execution = PhotoExecution::Cpu;
    /// Soft CUDA seed/detail payload budget. At least one image pair must fit.
    /// Zero disables reuse across batches. Temporary workspaces are separate.
    std::size_t guidedCacheBytes = 512ULL * 1024 * 1024;
};

/** Initialization evidence, separate from the optimized camera models.
 * A focal estimate from a weak configuration is not a metric calibration. */
struct PhotoCalibration
{
    FocalSource source = FocalSource::Unavailable;
    double initialFocalPixels = 0;
    std::size_t testedPairs = 0;
    std::size_t degeneratePairs = 0;
    std::size_t informativePairs = 0;
    std::size_t consensusPairs = 0;
};

struct PhotoFeatureCounts
{
    std::size_t seeds = 0, detail = 0;
};

struct PhotoPairCounts
{
    EntityId first = 0, second = 0; ///< One-based IDs in supplied photo order.
    std::size_t seeds = 0, candidates = 0, retained = 0;
};

struct PhotoResult
{
    /** The independently constructed problem, retained for measurement audits.
     * Pixels use the top-left image corner as origin and include the half-pixel
     * shift from PlaMatch's integer-centred keypoints. */
    Problem input;
    std::vector<PhotoFeatureCounts> features;
    std::vector<PhotoPairCounts> pairs;
    std::size_t removedStationary = 0;
    std::size_t removedByMask = 0;
    Result reconstruction;
    PhotoCalibration calibration;
    std::string featureExecution; ///< Actual PlaMatch extraction backend, empty before the first image.
    std::string matchExecution;   ///< Actual seed or direct matching backend, empty before the first pair.
    std::string guidedExecution;  ///< First guided expansion backend, empty if all pairs skipped expansion.
};

/** Reconstruct same-size global-shutter frames with one shared calibration.
 * Uses all image pairs in input order unless candidatePairs is supplied. Link the optional plasfm::photos target.
 * Check reconstruction.status before consuming geometry. */
PhotoResult runPhotos(std::span<const Photo> photos, const PhotoOptions& options = {},
                      const Callbacks& callbacks = {});

} // namespace plasfm
