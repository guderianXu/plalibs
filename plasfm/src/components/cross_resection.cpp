#include "cross_resection.hpp"
#include "plasfm/geometry/camera_geometry.hpp"
#include "plasfm/registration/resection.hpp"

#include <placamera/frame_numeric_state.h>
#include <plamatrix/plamatrix.h>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>
#include <set>
#include <tuple>

namespace plasfm::components::detail
{
namespace
{
using Numeric = placamera::FramePinholeNumericState;
using Rotation = placamera::RotationMatrix;
using Matrix = plamatrix::Matrix<double, 7, 7>;
using Step = plamatrix::Matrix<double, 7, 1>;

Vec offset(const Vec& a, const Vec& b)
{
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
Vec add(const Vec& a, double scale, const Vec& b)
{
    return {a[0] + scale * b[0], a[1] + scale * b[1], a[2] + scale * b[2]};
}
Vec rotate(const Rotation& r, const Vec& v, bool transpose = false)
{
    Vec out{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            out[i] += r[transpose ? 3*j + i : 3*i + j] * v[j];
    return out;
}
double dot(const Vec& a, const Vec& b)
{
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
}

struct Link
{
    const PointResult* point;
    const Observation* obs;
};
using Links = std::vector<Link>;
using Groups = std::map<EntityId, Links>;
using Pixel = std::tuple<EntityId, double, double>;
Pixel key(const Observation& o) { return {o.imageId, o.pixel.sample, o.pixel.line}; }

struct View
{
    EntityId id;
    Numeric camera;
    const Links& links;
};

// Bidirectional image residuals determine the relative scale. Express the
// mapping about a resected center to keep scale and translation well scaled.
struct State
{
    Vec origin;
    Numeric mapping;
    double scale;

    Vec map(const Vec& x, bool reverse) const
    {
        const auto& pose = mapping.pose();
        const auto& r = pose.cameraToWorldRotation;
        return reverse ? add(origin, 1 / scale, rotate(r, offset(x, pose.center), true))
                       : add(pose.center, scale, rotate(r, offset(x, origin)));
    }

    SimilarityTransform transform(bool reverse) const
    {
        SimilarityTransform t;
        t.scale = reverse ? 1 / scale : scale;
        const auto& r = mapping.pose().cameraToWorldRotation;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                t.rotation[i*3+j] = r[reverse ? j*3+i : i*3+j];
        t.translation = map({}, reverse);
        return t;
    }
};

std::optional<State> initialize(const View& first, const View& other, const placamera::Pose& resected)
{
    const auto& a = resected.cameraToWorldRotation;
    auto pose = first.camera.pose();
    const auto b = pose.cameraToWorldRotation;
    Rotation r{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
                r[3*i+j] += b[3*i+k] * a[3*j+k];
    pose.cameraToWorldRotation = r;
    State state{resected.center, first.camera, 1};
    state.mapping.setPose(pose);

    // For each reverse bearing, solve ||P_ray (C + R^T(X - C')/s)||.
    // A ray passing through the resected center gives no scale evidence.
    std::vector<double> estimates;
    const auto delta = offset(resected.center, other.camera.pose().center);
    for (const auto& link : other.links)
    {
        const auto locus = other.camera.imageToImagingLocus(link.obs->pixel);
        if (!locus) continue;
        const auto& ray = locus.value().direction;
        const auto v = rotate(r, offset(link.point->position.position, pose.center), true);
        const auto u = add(delta, -dot(delta, ray), ray);
        const auto w = add(v, -dot(v, ray), ray);
        if (dot(w,w) <= 1e-6 * dot(v,v) || dot(u,u) <= 1e-6 * dot(delta,delta) || !(dot(u,w) < 0))
            continue;
        const double scale = -dot(w,w) / dot(u,w);
        if (scale > 0 && std::isfinite(scale)) estimates.push_back(scale);
    }
    if (estimates.size() < 3)
        return std::nullopt;
    std::sort(estimates.begin(), estimates.end());
    state.scale = 0.5 * (estimates[(estimates.size() - 1)/2] + estimates[estimates.size()/2]);
    return state;
}

struct Equation
{
    Matrix normal = Matrix::Zero();
    Step rhs = Step::Zero();
};

double residuals(const State& state, const View& view, bool reverse, double tolerance,
                 Equation* eq = nullptr, std::vector<const Observation*>* inliers = nullptr)
{
    double cost = 0;
    for (const auto& link : view.links)
    {
        const auto& x = link.point->position.position;
        const placamera::GroundCoordinate p{view.camera.groundFrame(), state.map(x, reverse)};
        const auto projection = view.camera.groundToImage(p);
        if (!projection || !projection.value().positiveDepth)
        {
            cost += 50;
            continue;
        }
        const auto& m = projection.value().image;
        const double dx = link.obs->pixel.sample - m.sample, dy = link.obs->pixel.line - m.line;
        const double squared = (dx*dx + dy*dy) / (tolerance*tolerance);
        if (inliers && squared <= 1)
            inliers->push_back(link.obs);
        cost += std::log1p(squared);
        if (!eq) continue;
        const auto derivative = geometry::projectPointJacobian(view.camera, p);
        if (!derivative.succeeded()) continue;
        const auto& pose = state.mapping.pose();
        const auto v = offset(reverse ? x : p.position, pose.center);
        const double weight = 1.0 / (1 + squared);
        for (int row = 0; row < 2; ++row)
        {
            auto g = (*derivative.value)[row];
            // Under an inverse map the perturbation acts in the opposite
            // direction, with the gradient transported into the target frame.
            if (reverse)
                g = add({}, -1 / state.scale, rotate(pose.cameraToWorldRotation, g));
            const double j[7] = {v[1]*g[2] - v[2]*g[1], v[2]*g[0] - v[0]*g[2],
                                 v[0]*g[1] - v[1]*g[0], g[0], g[1], g[2], dot(v,g)};
            for (int i = 0; i < 7; ++i)
            {
                eq->rhs(i) += weight * j[i] * (row ? dy : dx);
                for (int k = 0; k < 7; ++k)
                    eq->normal(i,k) += weight * j[i] * j[k];
            }
        }
    }
    return cost;
}

bool refine(State& state, const View& first, const View& other, double gate, const Callbacks& callbacks)
{
    const auto initial = state.mapping.pose().cameraToWorldRotation;
    for (const double factor : {4.0, 2.0, 1.0, 2.0/3, 0.5})
    {
        const auto evaluate = [&](const State& s, Equation* eq = nullptr) {
            const auto forward = residuals(s, first, false, gate * factor, eq);
            return forward + residuals(s, other, true, gate * factor, eq);
        };
        for (int i = 0; i < 20; ++i)
        {
            if (callbacks.cancelled()) return false;
            Equation eq;
            const auto cost = evaluate(state, &eq);
            if (!eq.normal.allFinite() || !eq.rhs.allFinite()) return false;
            for (int k = 0; k < 7; ++k)
            {
                if (!(eq.normal(k,k) > 0)) return false;
                eq.normal(k,k) *= 1.0000001;
            }
            const Step delta = eq.normal.ldlt().solve(eq.rhs);
            if (!delta.allFinite()) return false;
            bool accepted = false;
            for (double alpha : {1.0, 0.5, 0.25, 0.125, 0.0625})
            {
                auto trial = state;
                trial.scale *= std::exp(alpha * delta(6));
                if (!(trial.scale > 0) || !std::isfinite(trial.scale)) continue;
                trial.mapping.applyPoseDelta({alpha*delta(0), alpha*delta(1), alpha*delta(2),
                                              alpha*delta(3), alpha*delta(4), alpha*delta(5)});
                if (evaluate(trial) + 1e-10 < cost)
                {
                    state = std::move(trial);
                    accepted = true;
                    break;
                }
            }
            if (!accepted) break;
        }
    }
    const auto& final = state.mapping.pose().cameraToWorldRotation;
    const auto trace = std::inner_product(initial.begin(), initial.end(), final.begin(), 0.0);
    return trace >= 1 + 2 * std::cos(10 * std::numbers::pi / 180.0);
}

// Select independent camera-landmark links only. A repeated feature orientation
// or a second copy of the same local 3D point cannot vote for a bridge.
std::vector<View> candidates(Groups& groups, const Model& model)
{
    std::vector<std::pair<std::size_t, EntityId>> order;
    for (auto& [id, links] : groups)
    {
        std::set<Pixel> used;
        std::set<Vec> positions;
        std::erase_if(links, [&](const Link& link) {
            const auto uv = key(*link.obs);
            const auto& x = link.point->position.position;
            if (used.contains(uv) || positions.contains(x)) return true;
            used.insert(uv);
            positions.insert(x);
            return false;
        });
        if (links.size() >= 4)
            order.emplace_back(links.size(), id);
    }
    std::sort(order.rbegin(), order.rend());
    std::vector<View> views;
    for (const auto& [count, id] : order)
    {
        const auto& frame = dynamic_cast<const Frame&>(*model.cameras.at(id).model);
        views.push_back({id, Numeric::fromModel(frame), groups.at(id)});
        if (views.size() == 4) break;
    }
    return views;
}

void tryDirection(const std::vector<View>& anchors, const Model& cameras, const std::vector<View>& opposite,
                  bool reverse, double gate, const Callbacks& callbacks, CrossResection& best)
{
    for (const auto& anchor : anchors)
    {
        if (anchor.links.size() < 6 || callbacks.cancelled()) return;
        const auto& c = cameras.cameras.at(anchor.id);
        const ImageInput image{anchor.id, c.model->imageId(), c.model};
        std::vector<registration::ResectionObservation> matches;
        for (const auto& link : anchor.links)
            matches.push_back({link.point->id, link.point->position, link.obs->pixel});
        const auto pose = registration::estimateFramePose(image, matches, {6, gate, callbacks});
        if (!pose.succeeded() || pose.geometricInliers * 2 <= matches.size()) continue;
        for (const auto& second : opposite)
        {
            if (callbacks.cancelled()) return;
            auto state = initialize(anchor, second, *pose.pose);
            if (!state || !refine(*state, anchor, second, gate, callbacks)) continue;
            CrossResection trial;
            auto& a = reverse ? trial.reverse : trial.forward;
            auto& b = reverse ? trial.forward : trial.reverse;
            residuals(*state, anchor, false, gate, nullptr, &a);
            residuals(*state, second, true, gate, nullptr, &b);
            // At least a full PnP consensus, three independent reverse depth
            // checks, and a strict majority over both sets of measurements.
            trial.reverseAnchor = reverse;
            trial.forwardTotal = reverse ? second.links.size() : anchor.links.size();
            trial.reverseTotal = reverse ? anchor.links.size() : second.links.size();
            if (!trial.supported(trial.forward.size(), trial.reverse.size()))
                continue;
            if (a.size()+b.size() <= best.forward.size()+best.reverse.size()) continue;
            trial.transform = state->transform(reverse);
            best = std::move(trial);
        }
    }
}
} // namespace

std::optional<CrossResection> crossResection(const Model& target, const Model& source,
    const std::vector<TrackInput>& tracks, const Observations& observations, const QualityPolicy& policy,
    const Callbacks& callbacks, ComponentMerge& report)
{
    const double maxCosine = std::cos(std::max(1.0, policy.minimumMedianParallaxDegrees) *
                                      std::numbers::pi / 180.0);
    Groups left, right;
    std::vector<std::array<const Observation*, 2>> checks;
    for (const auto& t : tracks)
    {
        if (callbacks.cancelled()) return std::nullopt;
        const auto a = source.points.find(t.id), b = target.points.find(t.id);
        if (a != source.points.end() && b != target.points.end()) continue;
        if (a == source.points.end() && b == target.points.end())
        {
            if (t.observations.size() != 2) continue;
            auto* u = &t.observations[0];
            auto* v = &t.observations[1];
            if (!target.cameras.contains(u->imageId)) std::swap(u,v);
            if (target.cameras.contains(u->imageId) && source.cameras.contains(v->imageId))
                checks.push_back({u,v});
            continue;
        }
        const bool forward = a != source.points.end();
        const auto& owner = forward ? source : target;
        const auto& other = forward ? target : source;
        const auto& p = forward ? a->second : b->second;
        auto& groups = forward ? left : right;
        for (const auto& o : t.observations)
            if (other.cameras.contains(o.imageId) && reliableDepth(owner, p, observations, maxCosine))
                groups[o.imageId].push_back({&p, &o});
    }
    const auto forward = candidates(left, target);
    const auto reverse = candidates(right, source);
    if (forward.empty() || reverse.empty()) return std::nullopt;
    CrossResection solution;
    tryDirection(forward, target, reverse, false, policy.inlierThresholdPixels, callbacks, solution);
    tryDirection(reverse, source, forward, true, policy.inlierThresholdPixels, callbacks, solution);
    if (solution.forward.empty())
    {
        report.reason = "cross_resection_inconsistent";
        return std::nullopt;
    }
    report.forwardImageId = solution.forward.front()->imageId;
    report.reverseImageId = solution.reverse.front()->imageId;
    report.forwardCorrespondences = solution.forwardTotal;
    report.reverseCorrespondences = solution.reverseTotal;
    report.forwardInliers = solution.forward.size();
    report.reverseInliers = solution.reverse.size();
    report.inliers = report.forwardInliers + report.reverseInliers;

    // Choose the transform without looking at the holdout set. Do not search
    // for a different candidate if this independent verification fails.
    std::set<Pixel> used;
    // Different track IDs can refer to the same image feature. Exclude
    // every pixel already used in a local model or a tested resection,
    // including links which the robust fit classified as outliers.
    for (const auto* model : {&source, &target})
        for (const auto& [id, point] : model->points)
            for (auto oid : point.observationIds)
                used.insert(key(*observations.at(oid)));
    for (const auto* views : {&forward, &reverse})
        for (const auto& view : *views)
            for (const auto& link : view.links)
                used.insert(key(*link.obs));
    for (const auto& pair : checks)
    {
        const auto& a = *pair[0];
        const auto& b = *pair[1];
        // Separate checks near both resection cameras. A match directly
        // between these two cameras cannot count on both sides.
        if ((a.imageId == report.forwardImageId) == (b.imageId == report.reverseImageId)) continue;
        if (used.contains(key(a)) || used.contains(key(b))) continue;
        used.insert(key(a));
        used.insert(key(b));
        solution.checks.push_back(pair);
    }
    report.holdoutTracks = solution.checks.size();
    return solution;
}

bool verifyCrossResection(const Model& joined, const CrossResection& fit,
                          const QualityPolicy& policy, ComponentMerge& report, const Callbacks& callbacks)
{
    const double angle = std::max(1.0, policy.minimumMedianParallaxDegrees);
    std::array<std::size_t,2> tested{}, passed{};
    std::array<std::set<EntityId>,2> partners;
    for (const auto& pair : fit.checks)
    {
        if (callbacks.cancelled()) return false;
        const auto& a = *pair[0];
        const auto& b = *pair[1];
        const int side = a.imageId == report.forwardImageId ? 0 : 1;
        ++tested[side];
        const auto& x = *joined.cameras.at(a.imageId).model;
        const auto& y = *joined.cameras.at(b.imageId).model;
        const auto hit = geometry::triangulatePair(x, a.pixel, y, b.pixel);
        if (hit.succeeded() && hit.value->triangulationAngleDegrees >= angle &&
            hit.value->triangulationAngleDegrees <= 180 - angle &&
            std::max(hit.value->firstReprojectionPixels, hit.value->secondReprojectionPixels) <= policy.inlierThresholdPixels)
        {
            ++passed[side];
            partners[side].insert(side ? a.imageId : b.imageId);
        }
    }
    report.holdoutTestedBySide = tested;
    report.holdoutPassedBySide = passed;
    report.holdoutInliers = passed[0] + passed[1];
    for (int i = 0; i < 2; ++i)
        if (passed[i] < 6 || 2*passed[i] <= tested[i] || partners[i].size() < 2)
            return false;
    return true;
}
} // namespace plasfm::components::detail
