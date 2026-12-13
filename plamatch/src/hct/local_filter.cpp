// Spatial AABB filter adapted from the existing PlaMatch-HCT CPU implementation.
#include <algorithm>
#include <cmath>
#include <iterator>
#include <numeric>
#include <queue>

#include "../common.h"
#include "index.h"
namespace plamatch::hct_detail
{
    namespace
    {
        struct Vec2
        {
            double x = 0, y = 0;
        };
        struct Neighbor
        {
            float squared_distance = 0.0F;
            std::size_t match = 0;
        };

        class SpatialNeighborIndex
        {
        public:
            explicit SpatialNeighborIndex(const std::vector<Vec2>& points) : _points(points)
            {
                _indices.resize(points.size());
                std::iota(_indices.begin(), _indices.end(), std::size_t{0});
                if (!_indices.empty())
                {
                    _root = makeNode(0, _indices.size());
                    build();
                }
            }

            std::vector<Neighbor> nearest(std::size_t query, std::size_t count) const
            {
                std::vector<Neighbor> result;
                result.reserve(std::min(count, _points.size()));
                if (_root == _invalidNode || count == 0)
                    return result;
                struct Branch
                {
                    float squared_distance = 0.0F;
                    std::size_t node = 0;
                };
                struct BranchCompare
                {
                    bool operator()(const Branch& left, const Branch& right) const
                    {
                        if (left.squared_distance != right.squared_distance)
                            return left.squared_distance > right.squared_distance;
                        // sub_13A1680's float/index heap comparison gives the larger
                        // node id priority when two queued boxes have equal distance.
                        return left.node < right.node;
                    }
                };
                std::priority_queue<Branch, std::vector<Branch>, BranchCompare> pending;
                pending.push({0.0F, _root});
                const float query_x = static_cast<float>(_points[query].x);
                const float query_y = static_cast<float>(_points[query].y);
                while (!pending.empty())
                {
                    Branch branch = pending.top();
                    pending.pop();
                    if (result.size() == count && branch.squared_distance >= result.back().squared_distance)
                        break;
                    std::size_t node_index = branch.node;
                    while (_nodes[node_index].left != _invalidNode)
                    {
                        const Node& node = _nodes[node_index];
                        const float left_distance = boxDistance(_nodes[node.left], query_x, query_y);
                        const float right_distance = boxDistance(_nodes[node.right], query_x, query_y);
                        std::size_t near_node = node.right;
                        std::size_t far_node = node.left;
                        float far_distance = left_distance;
                        if (left_distance < right_distance)
                        {
                            near_node = node.left;
                            far_node = node.right;
                            far_distance = right_distance;
                        }
                        if (result.size() != count || far_distance < result.back().squared_distance)
                            pending.push({far_distance, far_node});
                        node_index = near_node;
                    }
                    const Node& leaf = _nodes[node_index];
                    const float leaf_distance = boxDistance(leaf, query_x, query_y);
                    if (result.size() == count && leaf_distance >= result.back().squared_distance)
                        continue;
                    for (std::size_t offset = leaf.begin; offset < leaf.end; ++offset)
                        insertCandidate(_indices[offset], count, query_x, query_y, result);
                }
                return result;
            }

        private:
            struct Node
            {
                float minimum_x = 0.0F;
                float minimum_y = 0.0F;
                float maximum_x = 0.0F;
                float maximum_y = 0.0F;
                std::size_t begin = 0;
                std::size_t end = 0;
                std::size_t left = _invalidNode;
                std::size_t right = _invalidNode;
            };

            static constexpr std::size_t _invalidNode = std::numeric_limits<std::size_t>::max();
            // 0x1394282/0x1394287 pass {64, 16} to 0x13A0E50. In the System V ABI
            // these arrive as _maxDepth=64 and _leafSize=16. The builder partitions
            // at the midpoint of the widest bounding-box axis; it is not a median
            // nth_element tree.
            static constexpr std::size_t _leafSize = 16;
            static constexpr std::size_t _maxDepth = 64;

            static bool neighborLess(const Neighbor& left, const Neighbor& right)
            {
                if (left.squared_distance != right.squared_distance)
                    return left.squared_distance < right.squared_distance;
                return left.match < right.match;
            }

            float coordinate(std::size_t index, std::size_t axis) const
            {
                return axis == 0 ? static_cast<float>(_points[index].x) : static_cast<float>(_points[index].y);
            }

            std::size_t makeNode(std::size_t begin, std::size_t end)
            {
                Node node;
                node.begin = begin;
                node.end = end;
                node.minimum_x = node.minimum_y = std::numeric_limits<float>::max();
                node.maximum_x = node.maximum_y = std::numeric_limits<float>::lowest();
                for (std::size_t offset = begin; offset < end; ++offset)
                {
                    const std::size_t index = _indices[offset];
                    const float x = static_cast<float>(_points[index].x);
                    const float y = static_cast<float>(_points[index].y);
                    node.minimum_x = std::min(node.minimum_x, x);
                    node.minimum_y = std::min(node.minimum_y, y);
                    node.maximum_x = std::max(node.maximum_x, x);
                    node.maximum_y = std::max(node.maximum_y, y);
                }
                const std::size_t node_index = _nodes.size();
                _nodes.push_back(node);
                return node_index;
            }

            void build()
            {
                struct PendingNode
                {
                    std::size_t node = 0;
                    std::size_t depth = 0;
                };
                std::vector<PendingNode> pending{{_root, 0}};
                while (!pending.empty())
                {
                    const PendingNode work = pending.back();
                    pending.pop_back();
                    const Node snapshot = _nodes[work.node];
                    if (work.depth >= _maxDepth || snapshot.end - snapshot.begin <= _leafSize)
                        continue;
                    const float width = snapshot.maximum_x - snapshot.minimum_x;
                    const float height = snapshot.maximum_y - snapshot.minimum_y;
                    const std::size_t axis = height > width ? 1 : 0;
                    const float split = (axis == 0 ? snapshot.maximum_x + snapshot.minimum_x
                                                   : snapshot.maximum_y + snapshot.minimum_y) *
                                        0.5F;

                    std::size_t left_cursor = snapshot.begin;
                    std::size_t right_cursor = snapshot.end - 1;
                    while (left_cursor < right_cursor)
                    {
                        while (left_cursor < snapshot.end && coordinate(_indices[left_cursor], axis) < split)
                            ++left_cursor;
                        while (right_cursor >= snapshot.begin && coordinate(_indices[right_cursor], axis) >= split)
                        {
                            if (right_cursor == 0)
                                break;
                            --right_cursor;
                        }
                        if (right_cursor < left_cursor)
                            break;
                        std::swap(_indices[left_cursor], _indices[right_cursor]);
                        ++left_cursor;
                        if (right_cursor == 0)
                            break;
                        --right_cursor;
                    }
                    if (left_cursor < snapshot.end && coordinate(_indices[left_cursor], axis) < split)
                        ++left_cursor;
                    if (left_cursor <= snapshot.begin || left_cursor >= snapshot.end)
                        continue;

                    const std::size_t left = makeNode(snapshot.begin, left_cursor);
                    const std::size_t right = makeNode(left_cursor, snapshot.end);
                    _nodes[work.node].left = left;
                    _nodes[work.node].right = right;
                    if (work.depth + 1 < _maxDepth)
                    {
                        if (_nodes[left].end - _nodes[left].begin > _leafSize)
                            pending.push_back({left, work.depth + 1});
                        if (_nodes[right].end - _nodes[right].begin > _leafSize)
                            pending.push_back({right, work.depth + 1});
                    }
                }
            }

            float boxDistance(const Node& node, float x, float y) const
            {
                float dx = 0.0F;
                float dy = 0.0F;
                if (x < node.minimum_x)
                    dx = node.minimum_x - x;
                else if (x > node.maximum_x)
                    dx = x - node.maximum_x;
                if (y < node.minimum_y)
                    dy = node.minimum_y - y;
                else if (y > node.maximum_y)
                    dy = y - node.maximum_y;
                return dx * dx + dy * dy;
            }

            void insertCandidate(
                std::size_t index, std::size_t count, float query_x, float query_y, std::vector<Neighbor>& result) const
            {
                const float dx = static_cast<float>(_points[index].x) - query_x;
                const float dy = static_cast<float>(_points[index].y) - query_y;
                const Neighbor candidate{dx * dx + dy * dy, index};
                // sub_13A22F0 admits a candidate only when its distance is strictly
                // smaller than the current max-heap root. Equal-distance candidates
                // encountered after the heap reaches k entries never replace an
                // earlier point merely because their integer index is smaller.
                if (result.size() == count && candidate.squared_distance >= result.back().squared_distance)
                    return;
                const auto position = std::lower_bound(result.begin(), result.end(), candidate, neighborLess);
                result.insert(position, candidate);
                if (result.size() > count)
                    result.pop_back();
            }

            const std::vector<Vec2>& _points;
            std::vector<std::size_t> _indices;
            std::vector<Node> _nodes;
            std::size_t _root = _invalidNode;
        };

        float median_fifth_neighbor_distance(const SpatialNeighborIndex& index, const std::vector<Vec2>& points)
        {
            std::vector<float> distances;
            distances.reserve(points.size());
            for (std::size_t query = 0; query < points.size(); ++query)
            {
                const std::vector<Neighbor> nearest = index.nearest(query, 5);
                distances.push_back(nearest.front().squared_distance);
                for (const Neighbor& neighbor : nearest)
                    distances.back() = std::max(distances.back(), neighbor.squared_distance);
            }
            const auto middle = distances.begin() + static_cast<std::ptrdiff_t>(distances.size() / 2);
            std::nth_element(distances.begin(), middle, distances.end());
            return *middle;
        }

        std::vector<std::size_t> accepted_neighbors(const SpatialNeighborIndex& index,
                                                    std::size_t query,
                                                    float local_threshold,
                                                    float global_threshold)
        {
            const std::vector<Neighbor> nearest = index.nearest(query, 10);
            std::vector<std::size_t> accepted;
            accepted.reserve(nearest.size());
            for (std::size_t rank = 0; rank < nearest.size(); ++rank)
            {
                const float threshold = rank < 5 ? local_threshold : global_threshold;
                if (nearest[rank].squared_distance <= threshold)
                    accepted.push_back(nearest[rank].match);
            }
            std::sort(accepted.begin(), accepted.end());
            accepted.erase(std::unique(accepted.begin(), accepted.end()), accepted.end());
            return accepted;
        }

    } // namespace
    std::vector<Match> filterLocal(const HctFeatures& first,
                                   const HctFeatures& second,
                                   const std::vector<Match>& matches,
                                   const ExecutionOptions& execution)
    {
        if (matches.size() <= 7)
            return {};
        std::vector<Vec2> first_points, second_points;
        for (const auto& match : matches)
        {
            first_points.push_back({first.keypoints[match.first].x, first.keypoints[match.first].y});
            second_points.push_back({second.keypoints[match.second].x, second.keypoints[match.second].y});
        }
        const SpatialNeighborIndex first_index(first_points), second_index(second_points);
        const float first_local = median_fifth_neighbor_distance(first_index, first_points) * 4.0F;
        const float second_local = median_fifth_neighbor_distance(second_index, second_points) * 4.0F;
        const float first_radius = static_cast<float>(std::max(first.width, first.height)) * 0.050000001F;
        const float second_radius = static_cast<float>(std::max(second.width, second.height)) * 0.050000001F;
        std::vector<Match> output;
        for (std::size_t query = 0; query < matches.size(); ++query)
        {
            detail::checkCancelled(execution);
            const auto a = accepted_neighbors(first_index, query, first_local, first_radius * first_radius);
            const auto b = accepted_neighbors(second_index, query, second_local, second_radius * second_radius);
            std::vector<std::size_t> common;
            std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(common));
            if (common.size() >= 3)
                output.push_back(matches[query]);
        }
        return output;
    }
} // namespace plamatch::hct_detail
