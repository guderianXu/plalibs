#include <plamatch/hct.h>
#include <plamatch/geometry.h>
#include <plamatch/sift.h>

int main()
{
    plamatch::GrayImage image{64, 64, std::vector<float>(64 * 64, 0.5F)};
    const auto hct = plamatch::extractHct(image);
    const auto sift = plamatch::extractSift(image);
    const auto matches = plamatch::matchSift(sift, sift);
    if (plamatch::verifyGeometry(sift.keypoints, sift.keypoints, matches.matches).success)
        return 1;
    const std::vector<std::uint8_t> encoded{
        'P', '5', '\n', '2', ' ', '1', '\n', '6', '5', '5', '3', '5', '\n', 1, 247, 1, 248};
    const auto gray = plamatch::decodeGrayImage(encoded);
    if (!plamatch::loadImages({}).empty() || !plamatch::loadGrayImages({}).empty())
        return 1;
    plamatch::forEachGrayImage({}, [](std::size_t, const plamatch::GrayImage&) {});
    plamatch::HctIndex index(hct);
#if defined(PLAMATCH_CONSUMER_TEST_TENSOR)
    plamatch::HctOptions hct_options;
    hct_options.execution.execution = plamatch::Execution::PlaMatrixAuto;
    plamatch::SiftOptions sift_options;
    sift_options.execution = hct_options.execution;
    const auto tensor_hct = plamatch::extractHct(image, hct_options);
    const auto tensor_sift = plamatch::extractSift(image, sift_options);
    plamatch::MatchOptions match_options;
    match_options.execution = hct_options.execution;
    if (!tensor_hct.execution.starts_with("plamatrix:") || !tensor_sift.execution.starts_with("plamatrix:") ||
        !plamatch::matchSift(tensor_sift, tensor_sift, match_options).execution.starts_with("plamatrix:"))
    {
        return 1;
    }
#endif
    return hct.keypoints.empty() && sift.keypoints.empty() && matches.matches.empty() &&
                   plamatch::matchHct(index, index).matches.empty() && gray.gray[0] < gray.gray[1]
               ? 0
               : 1;
}
