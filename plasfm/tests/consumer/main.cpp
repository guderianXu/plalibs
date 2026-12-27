#include <plasfm/plasfm.hpp>
#ifdef TEST_PLASFM_PHOTOS
#include <plasfm/photos.hpp>
#endif

int main()
{
#ifdef TEST_PLASFM_PHOTOS
    if (plasfm::runPhotos({}, {}).reconstruction.status != plasfm::Status::InvalidInput)
        return 1;
#endif
    const plasfm::Result result = plasfm::run(plasfm::Problem{});
    const auto world = plasfm::alignFreeNetwork({}, result, {}, placamera::FrameId{"survey"});
    if (world.status != plasfm::Status::InvalidInput || world.aligned)
        return 1;
    const auto structure = plasfm::bundle::refineFrameStructure({}, {}, {});
    const auto pose = placamera::Pose::create(
        placamera::FrameId{"input"}, {1, 2, 3}, {1, 0, 0, 0, 1, 0, 0, 0, 1});
    const auto aligned = plasfm::components::SimilarityTransform{}.applyPose(pose, placamera::FrameId{"output"});
    return result.status == plasfm::Status::InvalidInput &&
           structure.status == plasfm::Status::InvalidInput && aligned.center == pose.center ? 0 : 1;
}
