#include "../src/initialization/five_point_essential.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>

namespace
{

plamatrix::Matrix3d normalize(plamatrix::Matrix3d matrix)
{
    const double scale = 1.0 / matrix.norm();
    matrix *= scale;
    return matrix;
}

plamatrix::Matrix3d makeMatrix(const std::array<double, 9>& values)
{
    plamatrix::Matrix3d matrix;
    for (int row = 0; row < 3; ++row)
    {
        for (int column = 0; column < 3; ++column)
        {
            matrix(row, column) = values[static_cast<std::size_t>(row * 3 + column)];
        }
    }
    return matrix;
}

double signedDistance(const plamatrix::Matrix3d& left, const plamatrix::Matrix3d& right)
{
    double same = 0.0;
    double opposite = 0.0;
    for (int row = 0; row < 3; ++row)
    {
        for (int column = 0; column < 3; ++column)
        {
            same = std::max(same, std::abs(left(row, column) - right(row, column)));
            opposite = std::max(opposite, std::abs(left(row, column) + right(row, column)));
        }
    }
    return std::min(same, opposite);
}

} // namespace

int main()
{
    const std::array<placamera::Vector3, 5> first{{
        {{-0.10232180616998221, -0.15086705301277581, 1.0}},
        {{0.46906270380113274, 0.034642503424236762, 1.0}},
        {{0.11958378714739354, 0.25524288301919712, 1.0}},
        {{0.030991148179587119, -0.26955064312491878, 1.0}},
        {{0.46405431017156001, 0.042446781336886161, 1.0}},
    }};
    const std::array<placamera::Vector3, 5> second{{
        {{-0.11359654941331769, -0.19142127445215962, 1.0}},
        {{0.42085365539155462, 0.21008612852558797, 1.0}},
        {{-0.078521511928432611, 0.31081480618144547, 1.0}},
        {{0.12937421381167791, -0.28760702072504107, 1.0}},
        {{0.4106629278858317, 0.2171405704209329, 1.0}},
    }};
    const std::array<plamatrix::Matrix3d, 2> target{{
        normalize(makeMatrix({{-0.26437594812847126, -1.1511634955865218,
                               1.34192044988406, 1.0740762975056795, -0.7601675229997964,
                               1.4380425286203147, -2.0957003176031193, -0.82032838645310246,
                               0.11323019102731678}})),
        normalize(makeMatrix({{-0.15488532426711021, -0.8414153520564096,
                               -0.34786077023060835, 1.9157004946128704, -0.70673231988197949,
                               -4.5204108221485821, 1.7727389159008173, 4.571598226447291,
                               -0.034616897321629009}})),
    }};
    const auto candidates = plasfm::initialization::fivePointEssentialCandidates(first, second);
    std::cout << "candidate_count=" << candidates.size() << '\n';
    double worst = 0.0;
    for (const auto& expected : target)
    {
        double best = std::numeric_limits<double>::infinity();
        for (const auto& candidate : candidates)
        {
            best = std::min(best, signedDistance(expected, normalize(candidate)));
        }
        worst = std::max(worst, best);
    }
    std::cout << "worst_best_max_abs=" << std::setprecision(17) << worst << '\n';
    if (candidates.size() == target.size())
    {
        std::cout << "ordered_distance_0=" << signedDistance(target[0], normalize(candidates[0])) << '\n';
        std::cout << "ordered_distance_1=" << signedDistance(target[1], normalize(candidates[1])) << '\n';
    }

    const std::array<placamera::Vector3, 5> selectedFirst{{
        {{0.32289180579036908, -0.0089713918160070089, 1.0}},
        {{0.60280091160742211, 0.07857019269378944, 1.0}},
        {{0.60524189954264929, -0.0017597550631196634, 1.0}},
        {{-0.45841399321466675, 0.33192167409338186, 1.0}},
        {{-0.21125545970377829, -0.011066749626566192, 1.0}},
    }};
    const std::array<placamera::Vector3, 5> selectedSecond{{
        {{0.28419711678157661, 0.1024631491671535, 1.0}},
        {{0.54976197673913096, 0.31768008474927201, 1.0}},
        {{0.60502771741254091, 0.22421910449654958, 1.0}},
        {{-0.61846503167815536, 0.17611370541198679, 1.0}},
        {{-0.24500251503214499, -0.085020410650395492, 1.0}},
    }};
    const auto selectedCandidates = plasfm::initialization::fivePointEssentialCandidates(
        selectedFirst, selectedSecond);
    const auto selectedTarget = makeMatrix({{
        -0.17468009141254126, -1.0106828067466589, -0.76967177300226175,
        1.5350218893277512, -0.7056186454248945, -3.7904342906821822,
        2.0361352588949724, 3.5801943215858794, -0.056195187826347914,
    }});
    double selectedBest = std::numeric_limits<double>::infinity();
    for (const auto& candidate : selectedCandidates)
    {
        const double distance = signedDistance(normalize(selectedTarget), normalize(candidate));
        std::cout << "selected_distance=" << std::setprecision(17) << distance << '\n';
        selectedBest = std::min(selectedBest, distance);
    }
    std::cout << "selected_candidate_count=" << selectedCandidates.size()
              << " selected_best_normalized_max_abs=" << std::setprecision(17)
              << selectedBest << '\n';

    assert(candidates.size() == 2);
    assert(worst < 1.0e-7);
    assert(selectedCandidates.size() >= 1);
    // This fixture comes from the target's later RANSAC-selected model rather
    // than a direct candidate dump. Its closest normalized candidate differs
    // at about 1e-6 while the direct candidate fixture agrees at 1e-13.
    assert(selectedBest < 2.0e-6);
    return 0;
}
