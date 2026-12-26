#pragma once

#include "plamatrix/tensor/ops/hct_matching.h"

#ifdef __CUDACC__
#define PM_MATCH_HD __host__ __device__
#else
#define PM_MATCH_HD
#endif

namespace plamatrix::internal::matching
{
    struct Features
    {
        const Index* detectors;
        const Index* sources;
        Index size;

        PM_MATCH_HD bool valid(Index row) const
        {
            return row >= 0 && row < size && sources[row] >= 0 && sources[row] < size;
        }
    };

    struct Candidate
    {
        Index first, second, detector_a, detector_b, source_a, source_b;
        float best, ratio;
    };

    struct Direction
    {
        const Index *query, *target, *distances, *indices;
        Features a, b;
        int queries, targets, offset, count_offset;
        bool reverse;
        float ratio;

        // A filtered row is -1, malformed input is -2. Each map is also a
        // query map once, so even unused target rows are checked.
        PM_MATCH_HD int choice(Index i) const
        {
            const auto j = indices[2*i], next = indices[2*i+1];
            const auto d = distances[2*i], second = distances[2*i+1];
            if (j < 0 || j >= targets || next < 0 || next >= targets || d < 0 || second < d ||
                !a.valid(query[i]) || !b.valid(target[j])) return -2;
            return float(d) < float(second) * ratio ? int(j) : -1;
        }

        PM_MATCH_HD Candidate make(Index i, int j) const
        {
            const auto q = query[i], t = target[j];
            const float best = float(distances[2*i]);
            if (reverse)
                return {t, q, b.detectors[t], a.detectors[q], b.sources[t], a.sources[q],
                        best, best / float(distances[2*i+1])};
            return {q, t, a.detectors[q], b.detectors[t], a.sources[q], b.sources[t],
                    best, best / float(distances[2*i+1])};
        }
    };

    PM_MATCH_HD inline bool sameDetector(const Candidate& x, const Candidate& y)
    {
        return x.detector_a == y.detector_a && x.detector_b == y.detector_b;
    }

    struct Less
    {
        const Candidate* items;
        bool by_source;

        PM_MATCH_HD bool operator()(int i, int j) const
        {
            if (i < 0 || j < 0) return i > j; // discarded rows sort last
            const auto& x = items[i];
            const auto& y = items[j];
            if (by_source)
            {
                if (x.source_a != y.source_a) return x.source_a < y.source_a;
                if (x.source_b != y.source_b) return x.source_b < y.source_b;
            }
            if (x.detector_a != y.detector_a) return x.detector_a < y.detector_a;
            if (x.detector_b != y.detector_b) return x.detector_b < y.detector_b;
            if (x.best != y.best) return x.best < y.best;
            return i < j;
        }
    };

    PM_MATCH_HD inline void write(const Candidate& item, Index* pairs, float* quality)
    {
        pairs[0] = item.source_a;
        pairs[1] = item.source_b;
        pairs[2] = item.first;
        pairs[3] = item.second;
        quality[0] = item.best;
        quality[1] = item.ratio;
    }

    struct Neighborhood
    {
        const float* distances;
        const Index* indices;
        const float* fifth_median;
        float radius_squared;

        PM_MATCH_HD bool accepted(Index start, int rank) const
        {
            return distances[start + rank] <= (rank < 5 ? 4.f * *fifth_median : radius_squared);
        }
    };

    PM_MATCH_HD inline bool common(Neighborhood a, Neighborhood b, Index start, int k)
    {
        int shared = 0;
        for (int i = 0; i < k; ++i)
        {
            if (!a.accepted(start, i)) continue;
            for (int j = 0; j < k; ++j)
            {
                if (a.indices[start + i] != b.indices[start + j] || !b.accepted(start, j)) continue;
                if (++shared == 3) return true;
                break;
            }
        }
        return false;
    }

#ifdef PLAMATRIX_WITH_CUDA
    Index candidatesCuda(const std::vector<Direction>& directions, HctMatches& out);
    void localCuda(Neighborhood a, Neighborhood b, int k, Tensor& keep);
#endif
}
#undef PM_MATCH_HD
