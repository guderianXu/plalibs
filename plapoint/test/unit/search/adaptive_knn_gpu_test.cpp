#ifdef PLAPOINT_WITH_CUDA

#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include <plapoint/filters/statistical_outlier_removal.h>
#include <plapoint/gpu/normal_estimation.h>
#include <plapoint/gpu/spatial_index.h>

namespace
{
using Device = plamatrix::backend::v1::Device;
using CpuCloud = plapoint::internal::DeviceCloud<float, Device::CPU>;
using GpuCloud = plapoint::internal::DeviceCloud<float, Device::GPU>;
using Grid = plapoint::gpu::GpuSpatialIndex<float>;
using Workspace = plapoint::gpu::GpuSpatialQueryWorkspace<float>;

class AdaptiveGridTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        if (!plapoint::gpu::hasUsableCudaDevice())
        {
            GTEST_SKIP() << "No CUDA-capable device detected";
        }
    }
};

GpuCloud makePatch(float translation)
{
    CpuCloud cpu(4100);
    auto& xyz = cpu.points();
    for (int i = 0; i < 4096; ++i)
    {
        xyz(i, 0) = translation + (i / 64) / 128.0f;
        xyz(i, 1) = translation + (i % 64) / 128.0f;
        xyz(i, 2) = translation + (i % 3) / 1024.0f;
    }
    for (int axis = 0; axis < 3; ++axis)
    {
        xyz(4096, axis) = xyz(0, axis);
        xyz(4097, axis) = translation + (axis == 0 ? 16.0f : 0.0f);
        xyz(4098, axis) = translation + (axis == 1 ? 16.0f : 0.0f);
        xyz(4099, axis) = translation + (axis == 2 ? 16.0f : 0.0f);
    }
    return cpu.toGpu();
}

template <typename Matrix>
void expectEqualBytes(const Matrix& a, const Matrix& b)
{
    ASSERT_EQ(a.rows(), b.rows());
    ASSERT_EQ(a.cols(), b.cols());
    EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size() * sizeof(*a.data())), 0);
}

void checkNeighbors(const GpuCloud& cloud, const Grid& actual, const Grid& reference, int k)
{
    Workspace workspace;
    auto a = actual.knnSearchAsync(cloud.points(), k, workspace, nullptr);
    auto b = reference.knnSearchAsync(cloud.points(), k, workspace, nullptr);
    PLAPOINT_CHECK_CUDA(cudaDeviceSynchronize());
    expectEqualBytes(a.indices.toHostMatrix(), b.indices.toHostMatrix());
    expectEqualBytes(a.squaredDistances.toHostMatrix(), b.squaredDistances.toHostMatrix());
}

TEST_F(AdaptiveGridTest, DensePatchWithDistantPointsMatchesExhaustiveCellAfterTranslation)
{
    for (float offset : {0.0f, -1024.0f})
    {
        const auto cloud = makePatch(offset);
        Grid adaptive, exhaustive;
        adaptive.buildAdaptive(cloud);
        exhaustive.build(cloud, 64.0f);
        ASSERT_EQ(exhaustive.cellCount(), 1);
        ASSERT_LT(adaptive.cellSize(), 16.0 / std::cbrt(4100.0));
        EXPECT_TRUE(adaptive.matches(cloud, adaptive.cellSize()));
        for (int k : {1, 30, 31, 32})
        {
            checkNeighbors(cloud, adaptive, exhaustive, k);
        }
    }
}

TEST_F(AdaptiveGridTest, UniformVolumePreservesWidthAndBoundaryTies)
{
    CpuCloud cpu(4096);
    auto& xyz = cpu.points();
    for (int i = 0; i < 4096; ++i)
    {
        xyz(i, 0) = float(i / 256);
        xyz(i, 1) = float((i / 16) % 16);
        xyz(i, 2) = float(i % 16);
    }
    const auto cloud = cpu.toGpu();
    Grid adaptive, exhaustive;
    adaptive.buildAdaptive(cloud);
    EXPECT_FLOAT_EQ(adaptive.cellSize(), 15.0f / 16);
    exhaustive.build(cloud, 16.0f);
    checkNeighbors(cloud, adaptive, exhaustive, 31);
}

TEST_F(AdaptiveGridTest, SharedFilterWorkspaceRestoresRadiusWidthAfterKnn)
{
    const auto cloud = makePatch(0.0f);
    plapoint::gpu::OutlierRemovalGpuWorkspace<float> workspace;
    const auto radiusMask = [&]() {
        auto mask = plapoint::gpu::radiusOutlierRemovalKeepMaskDevice(cloud, 0.1f, 15, workspace);
        return plapoint::gpu::keepMaskToHost(mask);
    };
    const auto first = radiusMask();
    const float width = workspace.indexCellSizeForTesting();
    EXPECT_FLOAT_EQ(width, static_cast<float>(16.0 / std::cbrt(4100.0)));
    EXPECT_EQ(radiusMask(), first);
    EXPECT_EQ(workspace.indexBuildCount(), 1u);
    auto sor = plapoint::gpu::statisticalOutlierRemovalKeepMaskDevice(cloud, 30, 2.0f, workspace);
    EXPECT_LT(workspace.indexCellSizeForTesting(), width);
    EXPECT_EQ(workspace.indexBuildCount(), 2u);
    EXPECT_EQ(radiusMask(), first);
    EXPECT_EQ(workspace.indexCellSizeForTesting(), width);
    EXPECT_EQ(workspace.indexBuildCount(), 3u);
}

TEST_F(AdaptiveGridTest, OutlierOrderAndNormalsMatchDensePatchReference)
{
    const auto cloud = std::make_shared<const GpuCloud>(makePatch(0.0f));
    plapoint::StatisticalOutlierRemoval<float, Device::GPU> filter;
    filter.setInputCloud(cloud);
    filter.setMeanK(30);
    filter.setStddevMulThresh(2.0f);
    GpuCloud kept;
    std::vector<int> removed;
    filter.filter(kept, removed);
    ASSERT_EQ(filter.lastGpuBackend(), plapoint::gpu::GpuOutlierRemovalBackend::UniformGrid);
    EXPECT_EQ(removed, (std::vector<int>{4097, 4098, 4099}));
    ASSERT_EQ(kept.size(), 4097u);
    const auto input = cloud->points().toHostMatrix();
    const auto output = kept.points().toHostMatrix();
    for (int axis = 0; axis < 3; ++axis)
    {
        EXPECT_EQ(std::memcmp(input.data() + axis * input.rows(), output.data() + axis * output.rows(),
                              output.rows() * sizeof(float)), 0);
    }
    const auto normals = [&](const Grid& grid) {
        plapoint::gpu::NormalEstimationGpuWorkspace<float> workspace;
        plamatrix::backend::v1::ResidentMatrix<float> result(cloud->size(), 3, cloud->executionContext());
        plapoint::gpu::estimateNormalsAsync(*cloud, grid, 30, result, workspace, nullptr);
        PLAPOINT_CHECK_CUDA(cudaDeviceSynchronize());
        workspace.checkStatus();
        return result.toHostMatrix();
    };
    Grid adaptive, exhaustive;
    adaptive.buildAdaptive(*cloud);
    exhaustive.build(*cloud, 64.0f);
    expectEqualBytes(normals(adaptive), normals(exhaustive));
}

TEST_F(AdaptiveGridTest, PartialLastTilePreservesStrideAndMissingNeighborSentinels)
{
    CpuCloud cpu(2);
    cpu.points().setZero();
    cpu.points()(1, 0) = 2.0f;
    const auto cloud = cpu.toGpu();
    Grid grid;
    grid.build(cloud, 1.0f);
    constexpr int rows = 262144 + 3;
    plamatrix::MatrixXf queries(rows, 3);
    queries.setZero();
    queries(rows - 3, 0) = 2.0f;
    queries(rows - 2, 0) = 1.0f;
    queries(rows - 1, 1) = std::numeric_limits<float>::quiet_NaN();
    const auto device = plamatrix::backend::v1::ResidentMatrix<float>::copyFrom(
        queries, cloud.executionContext());
    Workspace workspace;
    auto result = grid.knnSearchAsync(device, 3, workspace, nullptr);
    PLAPOINT_CHECK_CUDA(cudaDeviceSynchronize());
    const auto ids = result.indices.toHostMatrix();
    const auto d2 = result.squaredDistances.toHostMatrix();
    for (int row = 0; row < rows; ++row)
    {
        const bool invalid = row == rows - 1;
        const bool reverse = row == rows - 3;
        const bool tie = row == rows - 2;
        const float missing = std::numeric_limits<float>::max();
        ASSERT_EQ(ids(row, 0), invalid ? -1 : (reverse ? 1 : 0));
        ASSERT_EQ(ids(row, 1), invalid ? -1 : (reverse ? 0 : 1));
        ASSERT_EQ(ids(row, 2), -1);
        ASSERT_EQ(d2(row, 0), invalid ? missing : (tie ? 1.0f : 0.0f));
        ASSERT_EQ(d2(row, 1), invalid ? missing : (tie ? 1.0f : 4.0f));
        ASSERT_EQ(d2(row, 2), missing);
    }
}
} // namespace

#endif
