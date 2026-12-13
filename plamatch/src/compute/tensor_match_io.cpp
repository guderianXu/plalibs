#include <bit>

#include "tensor_features.h"
#include "tensor_transfer.h"

namespace plamatch::tensor_detail
{
    namespace
    {
        MatchInput pack(const HctFeatures& features, pm::Device device)
        {
            const auto count = static_cast<pm::Index>(features.keypoints.size());
            // Nonnegative 16-bit lanes stored in Int64 need no UInt16 API.
            // Explicit byte packing keeps Hamming independent of host endianness.
            std::vector<pm::Index> words(static_cast<std::size_t>(count) * 32);
            for (std::size_t row = 0; row < features.descriptors.size(); ++row)
                for (std::size_t lane = 0; lane < 32; ++lane)
                    words[row * 32 + lane] =
                        features.descriptors[row][lane * 2] | (pm::Index(features.descriptors[row][lane * 2 + 1]) << 8);
            std::vector<float> xy;
            std::vector<pm::Index> detectors, sources, polarities;
            for (const auto& p : features.keypoints)
            {
                xy.push_back(static_cast<float>(p.x));
                xy.push_back(static_cast<float>(p.y));
                detectors.push_back(std::bit_cast<pm::Index>(static_cast<std::uint64_t>(p.detectorId)));
                sources.push_back(static_cast<pm::Index>(p.sourceId));
                polarities.push_back(p.polarity);
            }
            const auto integers = pm::TensorOptions().device(pm::kCPU).dtype(pm::kInt64);
            const auto copy = [&](std::vector<pm::Index>& data)
            { return transfer(pm::from_blob(data.data(), {count}, integers), device, true); };
            return {
                transfer(pm::from_blob(words.data(), {count, 32}, integers), device, true),
                transfer(pm::from_blob(xy.data(), {count, 2}, pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32)),
                         device,
                         true),
                copy(detectors),
                copy(sources),
                copy(polarities)};
        }
    } // namespace

    MatchInput uploadMatch(const HctFeatures& features, pm::Device device)
    {
        return pack(features, device);
    }

    MatchInput uploadMatch(const SiftFeatures& features, pm::Device device)
    {
        // SIFT matching reads only descriptors. Geometry and detector identities
        // are used by HCT's canonicalization/local filter, not by the SIFT path.
        const auto count = static_cast<pm::Index>(features.descriptors.size());
        return {transfer(pm::from_blob(const_cast<SiftDescriptor*>(features.descriptors.data()),
                                       {count, 128},
                                       pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32)),
                         device),
                {},
                {},
                {},
                {}};
    }

    std::vector<Match> exportMatches(const pm::Tensor& pairs, const pm::Tensor& distances)
    {
        const auto ids = transfer(pairs.contiguous(), pm::Device(pm::kCPU)),
                   values = transfer(distances.contiguous(), pm::Device(pm::kCPU));
        std::vector<Match> result;
        result.reserve(static_cast<std::size_t>(pairs.size(0)));
        for (pm::Index i = 0; i < pairs.size(0); ++i)
        {
            // HCT has two extra columns for the winning orientation. SIFT rows already identify it.
            const auto* row = ids.data_ptr<pm::Index>() + i * ids.size(1);
            const auto* descriptor = row + ids.size(1) - 2;
            const auto* quality = values.data_ptr<float>() + i * 2;
            result.push_back({static_cast<std::size_t>(row[0]), static_cast<std::size_t>(row[1]), quality[0],
                              static_cast<std::size_t>(descriptor[0]), static_cast<std::size_t>(descriptor[1]),
                              quality[1]});
        }
        return result;
    }
} // namespace plamatch::tensor_detail
