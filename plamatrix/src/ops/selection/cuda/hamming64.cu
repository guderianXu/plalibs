#include <algorithm>
#include <cstdint>

#include "../distance.h"
#include "plamatrix/internal/core/error_check.h"

namespace plamatrix::internal::distance
{
    namespace
    {
        constexpr int TILE = 64;
        constexpr int WORDS = 16;
        constexpr int THREADS = 128;
        constexpr int CHUNK = 4096;
        constexpr unsigned MISSING = 0xffffu;
        constexpr int TILE_BITS = 6;
        constexpr int CHUNK_BITS = 12;
        static_assert(TILE == (1 << TILE_BITS) && CHUNK == (1 << CHUNK_BITS));
        static_assert((512u << TILE_BITS) + TILE - 1 < MISSING);

        // Lexicographic order on (distance, row). Each candidate occurs once.
        __device__ __forceinline__ void insertKey(unsigned key, unsigned& first, unsigned& second)
        {
            second = ::min(second, ::max(key, first));
            first = ::min(key, first);
        }

        struct Result
        {
            Index* distances;
            Index* indices;
        };

        union TileStorage
        {
            struct
            {
                unsigned queries[TILE][WORDS + 1], targets[TILE][WORDS + 1];
            } input;
            // The 66 half-words put adjacent rows 33 memory banks apart.
            std::uint16_t keys[TILE][TILE + 2];
        };

        // A 64-byte row is sixteen 32-bit words. Pad the shared rows so that
        // loading one word across a group of descriptors avoids bank conflicts.
        __device__ __forceinline__ void loadRows(const unsigned* input, int rows, unsigned cache[TILE][WORDS + 1])
        {
#pragma unroll
            for (int pos = threadIdx.x; pos < TILE * WORDS; pos += THREADS)
                cache[pos / WORDS][pos % WORDS] = pos / WORDS < rows ? input[pos] : 0;
        }

        template <bool Nearest>
        __global__ void hammingTiles(const unsigned* q, const unsigned* t, int rows, int cols,
                                     unsigned* forward, unsigned* reverse, Index* matrix, Index stride)
        {
            __shared__ TileStorage tile;
            const int y = blockIdx.y * TILE, x = blockIdx.x * TILE;
            loadRows(q + y * WORDS, rows - y, tile.input.queries);
            loadRows(t + x * WORDS, cols - x, tile.input.targets);
            __syncthreads();

            // Each thread reuses eight query words and four target words for
            // 32 independent xor/popcount accumulators. Both directions read them.
            const int a = threadIdx.x / 16, b = threadIdx.x % 16;
            unsigned d[8][4]{};
#pragma unroll 4
            for (int w = 0; w < WORDS; ++w)
            {
                unsigned target[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) target[j] = tile.input.targets[b + 16 * j][w];
#pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    const auto query = tile.input.queries[a + 8 * i][w];
#pragma unroll
                    for (int j = 0; j < 4; ++j) d[i][j] += __popc(query ^ target[j]);
                }
            }
            // All lanes must finish reading the input before it becomes a key tile.
            if constexpr (Nearest) __syncthreads();
#pragma unroll
            for (int i = 0; i < 8; ++i)
            {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    const int r = a + 8 * i, c = b + 16 * j;
                    const bool valid = y + r < rows && x + c < cols;
                    if constexpr (Nearest)
                        tile.keys[r][c] = static_cast<std::uint16_t>(valid ? d[i][j] << TILE_BITS : MISSING);
                    else if (valid)
                        matrix[Index(y + r) * stride + x + c] = d[i][j];
                }
            }
            if constexpr (Nearest)
            {
                __syncthreads();
                const int line = threadIdx.x % TILE;
                const bool backward = threadIdx.x >= TILE;
                if (backward ? (!reverse || x + line >= cols) : y + line >= rows) return;
                unsigned first = MISSING, second = MISSING;
#pragma unroll 8
                for (unsigned j = 0; j < TILE; ++j)
                {
                    const unsigned key = backward ? tile.keys[j][line] : tile.keys[line][j];
                    insertKey(key | j, first, second);
                }
                // Each 16-bit half stores 10 distance bits and a 6-bit tile index.
                const unsigned pair = first | (second << 16);
                if (backward) reverse[blockIdx.y * cols + x + line] = pair;
                else forward[blockIdx.x * rows + y + line] = pair;
            }
        }

        __device__ __forceinline__ unsigned chunkKey(unsigned local, unsigned tile)
        {
            const unsigned row = tile * TILE + (local & (TILE - 1));
            return ((local >> TILE_BITS) << CHUNK_BITS) | row;
        }

        __global__ void mergeHamming(const unsigned* forward, const unsigned* reverse, int rows, int cols,
                                     Index qb, Index tb, Result f, Result r)
        {
            const int thread = blockIdx.x * blockDim.x + threadIdx.x;
            const bool backward = thread >= rows;
            const int line = backward ? thread - rows : thread;
            if (backward && (!reverse || line >= cols)) return;
            const auto* partial = backward ? reverse : forward;
            const int step = backward ? cols : rows;
            const int count = ((backward ? rows : cols) + TILE - 1) / TILE;
            unsigned first = ~0u, second = ~0u;
            for (int j = 0; j < count; ++j)
            {
                const unsigned pair = partial[j * step + line];
                insertKey(chunkKey(pair & MISSING, j), first, second);
                insertKey(chunkKey(pair >> 16, j), first, second);
            }
            // Only two chunk winners need full-width absolute row numbers. A
            // missing half has distance 1023, outside the valid range [0,512].
            const auto result = backward ? r : f;
            const Index base = backward ? qb : tb;
            const Index pos = 2 * ((backward ? tb : qb) + line);
            auto best = Best<Index>::empty();
            if (base)
                best = {{result.distances[pos], result.indices[pos]},
                        {result.distances[pos + 1], result.indices[pos + 1]}};
            if ((first >> CHUNK_BITS) <= 512)
                best.insert({Index(first >> CHUNK_BITS), base + (first & (CHUNK - 1))});
            if ((second >> CHUNK_BITS) <= 512)
                best.insert({Index(second >> CHUNK_BITS), base + (second & (CHUNK - 1))});
            result.distances[pos] = best.a.value;
            result.distances[pos + 1] = best.b.value;
            result.indices[pos] = best.a.id;
            result.indices[pos + 1] = best.b.id;
        }
    }

    bool launchHamming64(batch::Work& work, cudaStream_t stream, bool nearest)
    {
        const auto& a = work.values[0];
        const auto& b = work.values[1];
        const auto m = a.size(0), n = b.size(0);
        if (!m || !n || a.size(1) != 64) return false;
        const auto* bytes_a = a.data_ptr<std::uint8_t>();
        const auto* bytes_b = b.data_ptr<std::uint8_t>();
        if ((reinterpret_cast<std::uintptr_t>(bytes_a) | reinterpret_cast<std::uintptr_t>(bytes_b)) % alignof(unsigned))
            return false;
        const auto* q = reinterpret_cast<const unsigned*>(bytes_a);
        const auto* t = reinterpret_cast<const unsigned*>(bytes_b);
        const bool reverse = work.outputs.size() == 4;
        const auto output = [&](int slot)
        {
            return Result{work.outputs[slot].data_ptr<Index>(), work.outputs[slot + 1].data_ptr<Index>()};
        };
        const auto f = nearest ? output(0) : Result{};
        const auto r = reverse ? output(2) : Result{};
        auto* matrix = nearest ? nullptr : work.outputs[0].data_ptr<Index>();
        unsigned* front = nullptr;
        unsigned* back = nullptr;
        if (nearest)
        {
            const auto h = std::min<Index>(CHUNK, m), w = std::min<Index>(CHUNK, n);
            const auto size_f = h * ((w + TILE - 1) / TILE);
            const auto size_r = reverse ? w * ((h + TILE - 1) / TILE) : 0;
            // empty() makes a pooled allocation visible to the independent job
            // stream. Work retains it until the fence drains, even on cancellation.
            auto scratch = plamatrix::empty({size_f + size_r}, a.options().dtype(kInt32));
            front = reinterpret_cast<unsigned*>(scratch.data_ptr<int>());
            if (reverse) back = front + size_f;
            work.values.push_back(std::move(scratch));
        }
        for (Index qb = 0; qb < m; qb += CHUNK)
        {
            const int rows = static_cast<int>(std::min<Index>(m - qb, CHUNK));
            for (Index tb = 0; tb < n; tb += CHUNK)
            {
                const int cols = static_cast<int>(std::min<Index>(n - tb, CHUNK));
                const dim3 grid((cols + TILE - 1) / TILE, (rows + TILE - 1) / TILE);
                const auto* query = q + qb * WORDS;
                const auto* target = t + tb * WORDS;
                if (!nearest)
                {
                    hammingTiles<false><<<grid, THREADS, 0, stream>>>(query, target, rows, cols, nullptr, nullptr,
                                                                     matrix + qb * n + tb, n);
                    PLAMATRIX_CHECK_CUDA(cudaGetLastError());
                    continue;
                }
                hammingTiles<true><<<grid, THREADS, 0, stream>>>(query, target, rows, cols, front, back, nullptr, 0);
                PLAMATRIX_CHECK_CUDA(cudaGetLastError());
                const unsigned blocks = (rows + (reverse ? cols : 0) + THREADS - 1) / THREADS;
                mergeHamming<<<blocks, THREADS, 0, stream>>>(front, back, rows, cols, qb, tb, f, r);
                PLAMATRIX_CHECK_CUDA(cudaGetLastError());
            }
        }
        return true;
    }
}
