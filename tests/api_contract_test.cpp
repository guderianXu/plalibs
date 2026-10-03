#include <plasfm/sfm.hpp>

#include <cassert>
#include <type_traits>
#include <vector>

int main()
{
    const plasfm::Result result = plasfm::run(plasfm::Problem{});
    assert(result.status == plasfm::Status::InvalidInput);
    assert(!result.diagnostics.empty());
    static_assert(std::is_same_v<decltype(result.cameras),
                                 std::vector<plasfm::CameraResult>>);
    static_assert(std::is_same_v<decltype(result.points),
                                 std::vector<plasfm::PointResult>>);
    static_assert(std::is_same_v<decltype(result.tracks),
                                 std::vector<plasfm::TrackResult>>);
    static_assert(std::is_same_v<decltype(result.components),
                                 std::vector<plasfm::ComponentResult>>);

    plasfm::Problem invalidPairProblem;
    plasfm::ImageInput image{1, placamera::ImageId{"image-1"}, nullptr};
    invalidPairProblem.images.push_back(image);
    plasfm::VerifiedPair pair;
    pair.firstImageId = 1;
    pair.secondImageId = 2;
    invalidPairProblem.verifiedPairs.push_back(pair);
    std::vector<plasfm::Diagnostic> diagnostics;
    assert(!plasfm::validate(invalidPairProblem, &diagnostics));
    bool sawInvalidPair = false;
    for (const auto& diagnostic : diagnostics)
    {
        sawInvalidPair = sawInvalidPair || diagnostic.code == "invalid_verified_pair";
    }
    assert(sawInvalidPair);
    return 0;
}
