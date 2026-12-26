#include <algorithm>
#include "image_keypoints.h"
#include "plamatrix/internal/cuda/device_guard.h"
#include "plamatrix/internal/cuda/native.h"
#include "plamatrix/internal/tensor/storage.h"

namespace plamatrix::internal::candidates
{
    namespace
    {
        constexpr int COLS = 16, ROWS = 8, TILES = COLS * ROWS;
        constexpr int WIDTH = 2 * COLS + 2, HEIGHT = 2 * ROWS + 2, PLANE = WIDTH * HEIGHT;

        // Cover both depth tiles with one five-plane response patch. Only the
        // winning lane codes survive this kernel, in the original global order.
        __global__ void locateLaplacian(descriptors::Layers layers, TileGrid grid, Index across, Index blocks,
                                        std::uint8_t* codes, bool* flags)
        {
            __shared__ float patch[5 * PLANE];
            constexpr TileGrid local{5, HEIGHT, WIDTH, 1, ROWS, COLS, 2 * TILES};
            const int t = threadIdx.x;
            for (Index block = blockIdx.x; block < blocks; block += gridDim.x)
            {
                const Index row = block / across * ROWS, col = block % across * COLS;
                const Index y0 = 1 + 2 * row, x0 = 1 + 2 * col;
                for (int j = t; j < PLANE; j += TILES)
                {
                    const Index y = y0 + j / WIDTH, x = x0 + j % WIDTH;
                    const bool interior = x + 1 < grid.width && y + 1 < grid.height;
#pragma unroll
                    for (int k = 0; k < 5; ++k)
                        patch[k * PLANE + j] = interior
                            ? descriptors::interiorResponse(layers.data[k], y * grid.width + x,
                                                            grid.width, layers.gain[k]) : 0.f;
                }
                __syncthreads();
                const Index ty = row + t / COLS, tx = col + t % COLS;
                if (ty < grid.rows && tx < grid.cols)
                {
                    for (int z = 0; z < 2; ++z)
                    {
                        const auto code = winnerCode(patch, local, t + z * TILES, grid.height - 2 - y0,
                                                     grid.width - 2 - x0);
                        const Index tile = (z * grid.rows + ty) * grid.cols + tx;
                        codes[tile] = code;
                        flags[tile] = code != 0;
                    }
                }
                __syncthreads();
            }
        }

        // Only isolated extrema need the derivative stencil. Recompute its 19
        // samples instead of writing and rereading five full-resolution planes.
        __global__ void refineLaplacian(descriptors::Layers layers, TileGrid grid, const std::uint8_t* codes,
                                        const Index* selected, Index n, int octave, float* points, bool* keep)
        {
            for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += Index(blockDim.x) * gridDim.x)
            {
                const Index tile = selected[i / 2];
                const int lane = ((codes[tile] >> (4 * (i & 1))) & 15) - 1;
                keep[i] = false;
                if (lane < 0) continue;
                const Index x = 2 + 2 * (tile % grid.cols) + (lane & 1);
                const Index y = 2 + 2 * ((tile / grid.cols) % grid.rows) + ((lane >> 1) & 1);
                const Index z = 1 + 2 * (tile / grid.cols / grid.rows) + (lane >> 2);
                const Index offset = y * grid.width + x;
                float patch[27];
#pragma unroll
                for (int k = 0; k < 3; ++k)
                {
                    const int level = int(z) + k - 1;
                    const float* src = layers.data[level];
                    const float gain = layers.gain[level];
#pragma unroll
                    for (int j = 0; j < 9; ++j)
                    {
                        if (k != 1 && j / 3 != 1 && j % 3 != 1) continue;
                        const Index pos = offset + (j / 3 - 1) * grid.width + j % 3 - 1;
                        patch[9 * k + j] = descriptors::interiorResponse(src, pos, grid.width, gain);
                    }
                }
                const Index address = z * grid.height * grid.width + offset;
                keep[i] = refine(patch + 13, 3, 9, address, grid.height, grid.width, octave, points + 9*i);
            }
        }

        __global__ void peakKernel(const float* input, Index n, bool* mask, float* angles)
        {
            for (Index i = Index(blockIdx.x)*blockDim.x+threadIdx.x; i < n; i += Index(gridDim.x)*blockDim.x)
                peaks(input+36*i, mask+36*i, angles+36*i);
        }

        __global__ void locateKernel(const float* input, TileGrid grid, std::uint8_t* codes, bool* flags)
        {
            for (Index i = Index(blockIdx.x)*blockDim.x+threadIdx.x; i < grid.count; i += Index(gridDim.x)*blockDim.x)
                locate(input, grid, i, codes, flags);
        }

        __global__ void refineKernel(const float* input, TileGrid grid, const std::uint8_t* codes,
                                     const Index* selected, Index n, int octave, float* points, bool* keep)
        {
            for (Index i = Index(blockIdx.x)*blockDim.x+threadIdx.x; i < n; i += Index(gridDim.x)*blockDim.x)
            {
                const Index tile = selected[i / 2];
                keep[i] = refineWinner(input, grid, tile, codes[tile], int(i & 1), octave, points + 9*i);
            }
        }

        unsigned blocks(Index n)
        {
            return unsigned(std::min<Index>((n-1)/128+1, 65535));
        }
    }

    void locateLaplacianCuda(const Tensor& input, descriptors::Layers layers, TileGrid grid,
                             Tensor& codes, Tensor& flags)
    {
        cuda::DeviceGuard guard(input.device().index());
        auto& context = *tensor::Access::storage(input).context;
        auto lock = context.acquire();
        auto& execution = *context.execution;
        const auto stream = cuda::NativeAccess::stream(execution);
        const Index across = (grid.cols - 1) / COLS + 1;
        const Index count = across * ((grid.rows - 1) / ROWS + 1);
        const auto launch = unsigned(std::min<Index>(65535, count));
        locateLaplacian<<<launch, TILES, 0, stream>>>(layers, grid, across, count,
                                                     codes.data_ptr<std::uint8_t>(), flags.data_ptr<bool>());
        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        execution.synchronize();
    }

    void refineLaplacianCuda(const Tensor& input, descriptors::Layers layers, TileGrid grid, const Tensor& codes,
                             const Tensor& selected, int octave, Tensor& points, Tensor& flags)
    {
        cuda::DeviceGuard guard(input.device().index());
        auto& context = *tensor::Access::storage(input).context;
        auto lock = context.acquire();
        auto& execution = *context.execution;
        const auto stream = cuda::NativeAccess::stream(execution);
        refineLaplacian<<<blocks(flags.numel()), 128, 0, stream>>>(layers, grid, codes.data_ptr<std::uint8_t>(),
            selected.data_ptr<Index>(), flags.numel(), octave, points.data_ptr<float>(), flags.data_ptr<bool>());
        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        execution.synchronize();
    }

    void peaksCuda(const Tensor& input, Tensor& mask, Tensor& angles)
    {
        cuda::DeviceGuard guard(input.device().index());
        auto& execution = *tensor::Access::storage(input).context->execution;
        const auto stream = cuda::NativeAccess::stream(execution);
        peakKernel<<<blocks(input.size(0)),128,0,stream>>>(input.data_ptr<float>(), input.size(0),
            mask.data_ptr<bool>(), angles.data_ptr<float>());
        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        execution.synchronize();
    }

    void locateCuda(const Tensor& input, TileGrid grid, Tensor& codes, Tensor& flags)
    {
        cuda::DeviceGuard guard(input.device().index());
        auto& execution = *tensor::Access::storage(input).context->execution;
        const auto stream = cuda::NativeAccess::stream(execution);
        locateKernel<<<blocks(grid.count),128,0,stream>>>(input.data_ptr<float>(), grid,
            codes.data_ptr<std::uint8_t>(), flags.data_ptr<bool>());
        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        execution.synchronize();
    }

    void refineCuda(const Tensor& input, TileGrid grid, const Tensor& codes, const Tensor& selected, int octave,
                    Tensor& points, Tensor& flags)
    {
        cuda::DeviceGuard guard(input.device().index());
        auto& execution = *tensor::Access::storage(input).context->execution;
        const auto stream = cuda::NativeAccess::stream(execution);
        refineKernel<<<blocks(flags.numel()),128,0,stream>>>(input.data_ptr<float>(), grid,
            codes.data_ptr<std::uint8_t>(), selected.data_ptr<Index>(), flags.numel(), octave,
            points.data_ptr<float>(), flags.data_ptr<bool>());
        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        execution.synchronize();
    }
}
