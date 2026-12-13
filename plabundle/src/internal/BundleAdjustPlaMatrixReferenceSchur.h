#pragma once

#include "BundleAdjustPlaMatrixAssembly.h"

#include <plamatrix/backend/v1/schur.h>

#include <array>
#include <exception>
#include <utility>
#include <vector>

namespace plabundle::internal::plamatrix_ba
{

    using ReferenceSchurCrossBlock = std::array<double, kPrimaryBlockSize * kEliminatedBlockSize>;

    struct ReferenceSchurPointWorkspace
    {
        std::array<double, 9> hessian{};
        std::array<double, 3> rhs{};
        std::vector<plamatrix::Index> primaryBlocks;
        std::vector<int> primaryBlockLookup;
        std::vector<ReferenceSchurCrossBlock> crossBlocks;
        std::vector<ReferenceSchurCrossBlock> reducedCrossBlocks;
        std::vector<std::array<char, kPrimaryBlockSize>> activeRows;

        void clear() noexcept;
        ReferenceSchurCrossBlock& crossBlock(plamatrix::Index block);
    };

    struct ReferenceSchurBackSubstitutionData
    {
        bool valid = false;
        std::array<double, 9> inverseHessian{};
        std::array<double, 3> rhs{};
        std::vector<plamatrix::Index> primaryBlocks;
        std::vector<ReferenceSchurCrossBlock> crossBlocks;
    };

    struct ReferenceSchurWorkspace
    {
        explicit ReferenceSchurWorkspace(const ActiveProblem& active);

        plamatrix::backend::v1::BlockNormalEquations<double> reducedEquations;
        std::vector<std::vector<double>> partialDiagonals;
        std::vector<std::vector<double>> partialDirectRhs;
        std::vector<std::vector<double>> partialSchurRhs;
        std::vector<std::vector<double>> sharedOffDiagonalSlots;
        std::vector<std::pair<plamatrix::Index, plamatrix::Index>> offDiagonalBlocks;
        std::vector<int> offDiagonalLookup;
        std::vector<double> directPrimaryRhs;
        std::vector<double> partialCosts;
        std::vector<char> partialPointSystemSingular;
        std::vector<std::exception_ptr> errors;
        std::vector<std::size_t> trackBoundaries;
        std::vector<ReferenceSchurPointWorkspace> pointWorkspaces;
        std::vector<ReferenceSchurBackSubstitutionData> backSubstitutionData;
        EffectiveCameraCache effectiveCameraCache;
        std::vector<double> partialDirectionalDecrease;
        std::vector<char> partialBackSubstitutionSuccess;
        int partitionThreadCount = 0;
    };

    struct ReferenceSchurBuildResult
    {
        double objectiveCost = 0.0;
        bool pointSystemSingular = false;
    };

    struct ReferenceSchurBackSubstitutionResult
    {
        double directionalDecrease = 0.0;
        bool success = true;
    };

    bool canUseReferenceOnlineSchur(const BAOptions& options, const ActiveProblem& active);

    ReferenceSchurBuildResult buildReferenceReducedNormalEquations(const std::vector<CameraState>& input_cameras,
                                                                   const std::vector<BATrack>& tracks,
                                                                   const BAOptions& options,
                                                                   const ActiveProblem& active,
                                                                   const OptimizationState& state,
                                                                   int iteration,
                                                                   double damping,
                                                                   ReferenceSchurWorkspace* workspace);

    ReferenceSchurBackSubstitutionResult recoverReferencePointSteps(const std::vector<CameraState>& input_cameras,
                                                                    const std::vector<BATrack>& tracks,
                                                                    const BAOptions& options,
                                                                    const ActiveProblem& active,
                                                                    const OptimizationState& state,
                                                                    int iteration,
                                                                    double damping,
                                                                    const std::vector<double>& primary_step,
                                                                    const std::vector<double>& direct_primary_rhs,
                                                                    ReferenceSchurWorkspace* workspace,
                                                                    std::vector<double>* eliminated_step);

} // namespace plabundle::internal::plamatrix_ba
