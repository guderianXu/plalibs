#include <plapoint/gpu/spatial_index.h>

#ifdef PLAPOINT_WITH_CUDA

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <plapoint/gpu/detail/distance_key.cuh>
#include <plamatrix/backend/v1/resident_matrix.h>

namespace plapoint
{
namespace gpu
{
namespace
{

constexpr int kWorkspaceRows = 262144;

template <typename Scalar>
struct KnnGridView
{
    const Scalar* points;
    plamatrix::Index point_count;
    const std::uint64_t* keys;
    const plamatrix::Index* sorted_indices;
    const plamatrix::Index* offsets;
    const plamatrix::Index* counts;
    int cell_count;
    double cell_size;
    long long origin_x;
    long long origin_y;
    long long origin_z;
    long long span_x;
    long long span_y;
    long long span_z;
};

__device__ int lowerBoundCell(const std::uint64_t* keys, int count, std::uint64_t key)
{
    int first = 0;
    int last = count;
    while (first < last)
    {
        const int middle = first + (last - first) / 2;
        if (keys[middle] < key)
        {
            first = middle + 1;
        }
        else
        {
            last = middle;
        }
    }
    return first;
}

using detail::DistanceKey;
using detail::distanceLess;
using detail::finiteDistanceKey;

template <typename Scalar>
struct KnnCollector
{
    plamatrix::Index* indices;
    double* distance_keys;
    int* distance_exponents;
    int query_count;
    int key_stride;
    int k;
    int count = 0;
    DistanceKey kth_distance{INT_MAX, DBL_MAX};
    plamatrix::Index kth_index = -1;

    __device__ DistanceKey key(int position) const
    {
        const int offset = position * key_stride;
        return {distance_exponents[offset], distance_keys[offset]};
    }

    __device__ void add(plamatrix::Index index, const DistanceKey& distance)
    {
        int position = count;
        if (position >= k)
        {
            position = k - 1;
            if (distanceLess(kth_distance, distance)
                || (!distanceLess(distance, kth_distance) && index >= kth_index))
            {
                return;
            }
        }
        else
        {
            ++count;
        }

        while (position > 0)
        {
            const std::size_t previous_offset = static_cast<std::size_t>(position - 1) * query_count;
            const DistanceKey previous_key = key(position - 1);
            const auto previous_index = indices[previous_offset];
            if (distanceLess(previous_key, distance)
                || (!distanceLess(distance, previous_key) && previous_index <= index))
            {
                break;
            }
            indices[previous_offset + query_count] = previous_index;
            distance_keys[position * key_stride] = previous_key.mantissa;
            distance_exponents[position * key_stride] = previous_key.exponent;
            --position;
        }
        indices[static_cast<std::size_t>(position) * query_count] = index;
        distance_keys[position * key_stride] = distance.mantissa;
        distance_exponents[position * key_stride] = distance.exponent;
        if (count == k)
        {
            kth_distance = key(k - 1);
            kth_index = indices[static_cast<std::size_t>(k - 1) * query_count];
        }
    }
};

template <typename Scalar>
__device__ void visitKnnCell(
    const KnnGridView<Scalar>& grid,
    int cell,
    double qx,
    double qy,
    double qz,
    KnnCollector<Scalar>& collector)
{
    const auto first = grid.offsets[cell];
    const auto end = first + grid.counts[cell];
    for (plamatrix::Index offset = first; offset < end; ++offset)
    {
        const auto index = grid.sorted_indices[offset];
        const DistanceKey distance = finiteDistanceKey(
            qx, qy, qz,
            static_cast<double>(grid.points[index]),
            static_cast<double>(grid.points[grid.point_count + index]),
            static_cast<double>(grid.points[2 * grid.point_count + index]));
        collector.add(index, distance);
    }
}

template <typename Scalar>
__device__ void scanOccupiedCells(
    const KnnGridView<Scalar>& grid,
    double qx,
    double qy,
    double qz,
    KnnCollector<Scalar>& collector)
{
    for (int cell = 0; cell < grid.cell_count; ++cell)
    {
        visitKnnCell(grid, cell, qx, qy, qz, collector);
    }
}

template <typename Scalar>
__device__ void visitGridCoordinate(
    const KnnGridView<Scalar>& grid,
    long long x,
    long long y,
    long long z,
    double qx,
    double qy,
    double qz,
    KnnCollector<Scalar>& collector)
{
    if (x < 0 || x > grid.span_x
        || y < 0 || y > grid.span_y
        || z < 0 || z > grid.span_z)
    {
        return;
    }
    const std::uint64_t key = (static_cast<std::uint64_t>(x) << 42)
        | (static_cast<std::uint64_t>(y) << 21)
        | static_cast<std::uint64_t>(z);
    const int cell = lowerBoundCell(grid.keys, grid.cell_count, key);
    if (cell < grid.cell_count && grid.keys[cell] == key)
    {
        visitKnnCell(grid, cell, qx, qy, qz, collector);
    }
}

__device__ long long maximumShell(
    long long x, long long y, long long z,
    long long span_x, long long span_y, long long span_z)
{
    const long long x_distance = max(llabs(x), llabs(x - span_x));
    const long long y_distance = max(llabs(y), llabs(y - span_y));
    const long long z_distance = max(llabs(z), llabs(z - span_z));
    return max(x_distance, max(y_distance, z_distance));
}

template <typename Scalar>
__device__ bool finishedShell(const KnnCollector<Scalar>& collector, double next_distance)
{
    if (collector.count != collector.k || !isfinite(next_distance))
    {
        return false;
    }
    int exponent = 0;
    const double mantissa = frexp(next_distance, &exponent);
    // Equality must keep searching: a later cell can contain a lower source index.
    return distanceLess(collector.kth_distance, {mantissa == 0.0 ? INT_MIN : exponent, mantissa});
}

template <typename Scalar>
__device__ void visitOccupiedShells(
    const KnnGridView<Scalar>& grid, double qx, double qy, double qz,
    long long cx, long long cy, long long cz, long long first, long long last,
    double boundary_fraction, KnnCollector<Scalar>& collector)
{
    // Enumerate disjoint bands of occupied cells instead of probing every empty
    // coordinate. Sorted keys restrict each scan to the band's enclosing x slab.
    constexpr long long mask = (1LL << 21) - 1;
    while (first <= last)
    {
        const long long outer = min(last, 2 * first - 1);
        const auto lo = static_cast<std::uint64_t>(max(0LL, cx - outer)) << 42;
        const auto hi = static_cast<std::uint64_t>(max(0LL, cx + outer + 1)) << 42;
        const int begin = lowerBoundCell(grid.keys, grid.cell_count, lo);
        const int end = lowerBoundCell(grid.keys, grid.cell_count, hi);
        for (int cell = begin; cell < end; ++cell)
        {
            const auto key = grid.keys[cell];
            const auto x = static_cast<long long>(key >> 42);
            const auto y = static_cast<long long>((key >> 21) & mask);
            const auto z = static_cast<long long>(key & mask);
            const auto shell = max(llabs(x - cx), max(llabs(y - cy), llabs(z - cz)));
            if (shell >= first && shell <= outer)
            {
                visitKnnCell(grid, cell, qx, qy, qz, collector);
            }
        }
        if (finishedShell(collector, grid.cell_size * (static_cast<double>(outer) + boundary_fraction)))
        {
            return;
        }
        first = outer + 1;
    }
}

template <typename Scalar>
__device__ void visitShells(
    const KnnGridView<Scalar>& grid,
    double qx,
    double qy,
    double qz,
    KnnCollector<Scalar>& collector)
{
    const double cell_x = floor(qx / grid.cell_size);
    const double cell_y = floor(qy / grid.cell_size);
    const double cell_z = floor(qz / grid.cell_size);
    const double normalized_x = cell_x - static_cast<double>(grid.origin_x);
    const double normalized_y = cell_y - static_cast<double>(grid.origin_y);
    const double normalized_z = cell_z - static_cast<double>(grid.origin_z);
    if (fabs(normalized_x) > 9007199254740991.0
        || fabs(normalized_y) > 9007199254740991.0
        || fabs(normalized_z) > 9007199254740991.0)
    {
        scanOccupiedCells(grid, qx, qy, qz, collector);
        return;
    }

    const long long center_x = static_cast<long long>(normalized_x);
    const long long center_y = static_cast<long long>(normalized_y);
    const long long center_z = static_cast<long long>(normalized_z);
    const long long last_shell = maximumShell(
        center_x, center_y, center_z, grid.span_x, grid.span_y, grid.span_z);
    if (last_shell > detail::kMaximumEnumeratedShell)
    {
        scanOccupiedCells(grid, qx, qy, qz, collector);
        return;
    }

    const double fraction_x = qx / grid.cell_size - cell_x;
    const double fraction_y = qy / grid.cell_size - cell_y;
    const double fraction_z = qz / grid.cell_size - cell_z;
    const double boundary_fraction = min(
        min(fraction_x, 1.0 - fraction_x),
        min(min(fraction_y, 1.0 - fraction_y), min(fraction_z, 1.0 - fraction_z)));

    for (long long shell = 0; shell <= last_shell; ++shell)
    {
        if (shell >= 8 && shell * shell * shell * 8 >= grid.cell_count)
        {
            visitOccupiedShells(grid, qx, qy, qz, center_x, center_y, center_z,
                                shell, last_shell, boundary_fraction, collector);
            return;
        }
        const long long first_x = max(0LL, center_x - shell);
        const long long last_x = min(grid.span_x, center_x + shell);
        const long long first_y = max(0LL, center_y - shell);
        const long long last_y = min(grid.span_y, center_y + shell);
        const long long first_z = max(0LL, center_z - shell);
        const long long last_z = min(grid.span_z, center_z + shell);
        const long long negative_z = center_z - shell;
        const long long positive_z = center_z + shell;
        for (long long x = first_x; x <= last_x; ++x)
        {
            for (long long y = first_y; y <= last_y; ++y)
            {
                visitGridCoordinate(
                    grid, x, y, negative_z, qx, qy, qz, collector);
                if (positive_z != negative_z)
                {
                    visitGridCoordinate(
                        grid, x, y, positive_z, qx, qy, qz, collector);
                }
            }
        }

        const long long interior_first_z = max(first_z, center_z - shell + 1);
        const long long interior_last_z = min(last_z, center_z + shell - 1);
        const long long negative_x = center_x - shell;
        const long long positive_x = center_x + shell;
        for (long long y = first_y; y <= last_y; ++y)
        {
            for (long long z = interior_first_z; z <= interior_last_z; ++z)
            {
                visitGridCoordinate(
                    grid, negative_x, y, z, qx, qy, qz, collector);
                if (positive_x != negative_x)
                {
                    visitGridCoordinate(
                        grid, positive_x, y, z, qx, qy, qz, collector);
                }
            }
        }

        const long long interior_first_x = max(first_x, center_x - shell + 1);
        const long long interior_last_x = min(last_x, center_x + shell - 1);
        const long long negative_y = center_y - shell;
        const long long positive_y = center_y + shell;
        for (long long x = interior_first_x; x <= interior_last_x; ++x)
        {
            for (long long z = interior_first_z; z <= interior_last_z; ++z)
            {
                visitGridCoordinate(
                    grid, x, negative_y, z, qx, qy, qz, collector);
                if (positive_y != negative_y)
                {
                    visitGridCoordinate(
                        grid, x, positive_y, z, qx, qy, qz, collector);
                }
            }
        }

        const double next_distance = grid.cell_size * (static_cast<double>(shell) + boundary_fraction);
        if (finishedShell(collector, next_distance))
        {
            return;
        }
    }
}

template <typename Scalar>
__global__ void indexedKnnKernel(
    KnnGridView<Scalar> grid,
    const Scalar* queries,
    int query_count,
    int first_query,
    int tile_rows,
    int k,
    plamatrix::Index* indices,
    Scalar* distances,
    double* distance_keys,
    int* distance_exponents)
{
    const int local = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (local >= tile_rows)
    {
        return;
    }
    const int query = first_query + local;
    KnnCollector<Scalar> collector{
        indices + query, distance_keys + local, distance_exponents + local, query_count, tile_rows, k};
    const std::size_t query_offset = static_cast<std::size_t>(query);
    const std::size_t query_stride = static_cast<std::size_t>(query_count);
    const double qx = static_cast<double>(queries[query_offset]);
    const double qy = static_cast<double>(queries[query_stride + query_offset]);
    const double qz = static_cast<double>(queries[2 * query_stride + query_offset]);
    if (isfinite(qx) && isfinite(qy) && isfinite(qz) && grid.cell_count != 0)
    {
        visitShells(grid, qx, qy, qz, collector);
    }
    // Only final neighbors need a rounded squared distance. Missing entries retain
    // the public sentinel even for non-finite queries and empty indices.
    const Scalar sentinel = sizeof(Scalar) == sizeof(float) ? Scalar(FLT_MAX) : Scalar(DBL_MAX);
    for (int neighbor = 0; neighbor < k; ++neighbor)
    {
        const auto offset = query_offset + static_cast<std::size_t>(neighbor) * query_stride;
        if (neighbor < collector.count)
        {
            distances[offset] = detail::squaredOutputDistance<Scalar>(collector.key(neighbor));
        }
        else
        {
            indices[offset] = -1;
            distances[offset] = sentinel;
        }
    }
}

} // namespace

template <typename Scalar>
GpuKnnSearchResult<Scalar> GpuSpatialIndex<Scalar>::knnSearchAsync(
    const plamatrix::backend::v1::ResidentMatrix<Scalar>& queries,
    int k,
    GpuSpatialQueryWorkspace<Scalar>& workspace,
    cudaStream_t stream) const
{
    if (_cloudRevision == 0)
    {
        throw std::logic_error("GpuSpatialIndex must be built before querying");
    }
    if (queries.cols() != 3 || k <= 0 || k > 32)
    {
        throw std::invalid_argument("GpuSpatialIndex KNN requires Qx3 queries and 1 <= k <= 32");
    }
    if (queries.rows() > std::numeric_limits<int>::max())
    {
        throw std::overflow_error("GpuSpatialIndex query count exceeds int range");
    }
    queries.validateContext(*_context);
    const int query_count = static_cast<int>(queries.rows());
    const int capacity = std::min(query_count, kWorkspaceRows);
    auto& distance_keys = workspace.distanceKeys(capacity, k, _context);
    auto& distance_exponents = workspace.distanceExponents(capacity, k, _context);
    GpuKnnSearchResult<Scalar> result{
        plamatrix::backend::v1::ResidentMatrix<plamatrix::Index>(queries.rows(), k, _context),
        plamatrix::backend::v1::ResidentMatrix<Scalar>(queries.rows(), k, _context)};
    if (queries.rows() != 0)
    {
        const KnnGridView<Scalar> grid{
            _points->data(), _pointCount, uniqueCellKeysData(), sortedPointIndicesData(),
            cellOffsetsData(), cellCountsData(), _cellCount, static_cast<double>(_cellSize),
            _originX, _originY, _originZ,
            static_cast<long long>(_axisSpanX), static_cast<long long>(_axisSpanY),
            static_cast<long long>(_axisSpanZ)};
        // Stream order allows scratch reuse without synchronizing between tiles.
        for (int first = 0; first < query_count; )
        {
            const int rows = std::min(capacity, query_count - first);
            indexedKnnKernel<<<(rows + 255) / 256, 256, 0, stream>>>(
                grid, queries.data(), query_count, first, rows, k,
                result.indices.data(), result.squaredDistances.data(), distance_keys.data(),
                distance_exponents.data());
            PLAPOINT_CHECK_CUDA(cudaGetLastError());
            first += rows;
        }
    }
    return result;
}

template GpuKnnSearchResult<float> GpuSpatialIndex<float>::knnSearchAsync(
    const plamatrix::backend::v1::ResidentMatrix<float>&,
    int, GpuSpatialQueryWorkspace<float>&, cudaStream_t) const;
template GpuKnnSearchResult<double> GpuSpatialIndex<double>::knnSearchAsync(
    const plamatrix::backend::v1::ResidentMatrix<double>&,
    int, GpuSpatialQueryWorkspace<double>&, cudaStream_t) const;

} // namespace gpu
} // namespace plapoint

#endif
