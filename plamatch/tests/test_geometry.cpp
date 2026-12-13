#include <plamatch/geometry.h>

#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

namespace
{
    using namespace plamatch;

    void require(bool condition, const char* message)
    {
        if (!condition)
            throw std::runtime_error(message);
    }

    struct Fixture
    {
        std::vector<Keypoint> a, b;
        std::vector<Match> pairs;

        void add(double x, double y, double u, double v)
        {
            const auto i = a.size();
            a.push_back({x, y, 1, 0, 1, i, i});
            b.push_back({u, v, 1, 0, 1, i, i});
            pairs.push_back({i, i, 1});
        }
    };

    void modelTest(GeometryModel model, bool local)
    {
        GeometryOptions options;
        options.model = model;
        options.localOptimization = local;
        options.threshold = 1.0;
        options.firstCamera = CameraIntrinsics{830, 810, 640, 480};
        options.secondCamera = CameraIntrinsics{960, 920, 600, 450};
        Fixture f;
        std::mt19937 rng(23);
        std::uniform_real_distribution<double> unit(-1, 1);
        for (int i = 0; i < 100; ++i)
        {
            const double x = 0.4 * unit(rng), y = 0.32 * unit(rng), z = 5 + 2 * unit(rng);
            const double px = 830 * x + 640, py = 810 * y + 480;
            const double w = std::cos(0.1) - std::sin(0.1) * x + 0.05 / z;
            double u = 960 * (std::cos(0.1) * x + std::sin(0.1) + 0.6 / z) / w + 600;
            double v = 920 * (y - 0.15 / z) / w + 450;
            if (model == GeometryModel::Homography)
            {
                const double scale = 1 + 0.0002 * px - 0.0001 * py;
                u = (1.1 * px + 0.05 * py + 40) / scale;
                v = (0.1 * px + 0.9 * py + 20) / scale;
            }
            if (i >= 75)
            {
                u += 30 + 10 * unit(rng);
                v += 100 + 20 * unit(rng);
            }
            f.add(px, py, u + 0.05 * unit(rng), v + 0.05 * unit(rng));
        }
        f.pairs.push_back({0, 0, 0.5});
        const auto result = verifyGeometry(f.a, f.b, f.pairs, options);
        const auto repeat = verifyGeometry(f.a, f.b, f.pairs, options);
        require(result.success && result.candidateCount == 100, "independent detector support");
        require(result.matrix == repeat.matrix && result.inputIndices == repeat.inputIndices, "repeatability");
        require(result.inputIndices.size() == result.inliers.size(), "inlier mapping");
        std::size_t correct = 0;
        for (std::size_t i = 0; i < result.inliers.size(); ++i)
        {
            const auto& m = result.inliers[i];
            require(m.distance == f.pairs.at(result.inputIndices[i]).distance, "input identity");
            require(m.first != 0 || result.inputIndices[i] == 100, "winning orientation index");
            correct += m.first < 75;
        }
        std::cout << "model=" << static_cast<int>(model) << " LO=" << local << " true=" << correct
                  << " false=" << result.inliers.size() - correct << " iterations=" << result.iterations << '\n';
        require(correct >= 70 && correct == result.inliers.size(), "geometry precision/recall");
        const auto& m = result.matrix;
        const double det = m[0] * (m[4]*m[8] - m[5]*m[7]) - m[1] * (m[3]*m[8] - m[5]*m[6])
                         + m[2] * (m[3]*m[7] - m[4]*m[6]);
        if (model != GeometryModel::Homography)
            require(std::abs(det) < 1e-10, "rank two");
        if (model == GeometryModel::Essential)
        {
            double trace = 0, squared = 0;
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                {
                    double dot = 0;
                    for (int k = 0; k < 3; ++k)
                        dot += m[3*i+k] * m[3*j+k];
                    if (i == j)
                        trace += dot;
                    squared += dot * dot;
                }
            require(std::abs(trace * trace - 2 * squared) < 1e-9, "essential singular values");
        }
    }

    void boundaries()
    {
        Fixture f;
        GeometryOptions options;
        options.model = GeometryModel::Homography;
        options.maxIterations = 40;
        require(!verifyGeometry(f.a, f.b, f.pairs, options).success, "empty input");
        for (int i = 0; i < 12; ++i)
            f.add(i, 2*i, i+1, 3*i);
        for (auto model : {GeometryModel::Homography, GeometryModel::Fundamental})
        {
            options.model = model;
            require(!verifyGeometry(f.a, f.b, f.pairs, options).success, "collinear input");
        }
        auto invalid = [&] {
            try { verifyGeometry(f.a, f.b, f.pairs, options); }
            catch (const std::invalid_argument&) { return true; }
            return false;
        };
        options.model = GeometryModel::Essential;
        require(invalid(), "missing intrinsics");
        options.model = GeometryModel::Homography;
        options.threshold = 0;
        require(invalid(), "invalid threshold");
        options.threshold = 1;
        f.pairs[0].first = 100;
        require(invalid(), "invalid index");
        f.pairs[0].first = 0;
        std::stop_source stop;
        stop.request_stop();
        options.cancellation = stop.get_token();
        try { verifyGeometry(f.a, f.b, f.pairs, options); }
        catch (const std::runtime_error&) { return; }
        throw std::runtime_error("cancelled geometry");
    }
}

int main()
{
    try
    {
        boundaries();
        for (auto model : {GeometryModel::Homography, GeometryModel::Fundamental, GeometryModel::Essential})
            for (bool local : {false, true})
                modelTest(model, local);
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
