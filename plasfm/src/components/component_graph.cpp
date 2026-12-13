#include "plasfm/components/component_graph.hpp"

#include <algorithm>
#include <numeric>
#include <unordered_map>

namespace plasfm::components
{

namespace
{

struct DisjointSet
{
    explicit DisjointSet(std::size_t count)
        : parent(count)
    {
        std::iota(parent.begin(), parent.end(), 0);
    }

    std::size_t find(std::size_t value)
    {
        if (parent[value] != value)
        {
            parent[value] = find(parent[value]);
        }
        return parent[value];
    }

    void unite(std::size_t first, std::size_t second)
    {
        first = find(first);
        second = find(second);
        if (first != second)
        {
            if (first > second)
            {
                std::swap(first, second);
            }
            parent[second] = first;
        }
    }

    std::vector<std::size_t> parent;
};

} // namespace

GraphResult buildImageComponents(const std::vector<ImageInput>& images,
                                 const std::vector<TrackInput>& tracks)
{
    GraphResult result;
    std::vector<EntityId> imageIds;
    imageIds.reserve(images.size());
    for (const ImageInput& image : images)
    {
        imageIds.push_back(image.id);
    }
    std::sort(imageIds.begin(), imageIds.end());

    std::unordered_map<EntityId, std::size_t> imageIndices;
    imageIndices.reserve(imageIds.size());
    for (std::size_t index = 0; index < imageIds.size(); ++index)
    {
        imageIndices.emplace(imageIds[index], index);
    }

    DisjointSet sets(imageIds.size());
    for (const TrackInput& track : tracks)
    {
        std::optional<std::size_t> firstImage;
        for (const Observation& observation : track.observations)
        {
            const auto image = imageIndices.find(observation.imageId);
            if (image == imageIndices.end())
            {
                continue;
            }
            if (!firstImage)
            {
                firstImage = image->second;
            }
            else
            {
                sets.unite(*firstImage, image->second);
            }
        }
    }

    std::unordered_map<std::size_t, EntityId> rootIds;
    for (std::size_t index = 0; index < imageIds.size(); ++index)
    {
        const std::size_t root = sets.find(index);
        auto found = rootIds.find(root);
        if (found == rootIds.end() || imageIds[index] < found->second)
        {
            rootIds[root] = imageIds[index];
        }
    }
    std::vector<std::size_t> roots;
    roots.reserve(rootIds.size());
    for (const auto& [root, componentId] : rootIds)
    {
        static_cast<void>(componentId);
        roots.push_back(root);
    }
    std::sort(roots.begin(), roots.end(), [&rootIds](std::size_t first, std::size_t second) {
        return rootIds.at(first) < rootIds.at(second);
    });

    std::unordered_map<std::size_t, EntityId> componentIds;
    componentIds.reserve(roots.size());
    for (const std::size_t root : roots)
    {
        const EntityId componentId = rootIds.at(root);
        componentIds.emplace(root, componentId);
        result.components.push_back({componentId, {}, {}});
    }
    for (std::size_t index = 0; index < imageIds.size(); ++index)
    {
        const EntityId componentId = componentIds.at(sets.find(index));
        const auto component = std::find_if(result.components.begin(), result.components.end(),
                                            [componentId](const ComponentResult& value) {
                                                return value.id == componentId;
                                            });
        component->imageIds.push_back(imageIds[index]);
        result.imageToComponent.emplace(imageIds[index], componentId);
    }
    for (const TrackInput& track : tracks)
    {
        for (const Observation& observation : track.observations)
        {
            const auto image = result.imageToComponent.find(observation.imageId);
            if (image != result.imageToComponent.end())
            {
                result.trackToComponent.emplace(track.id, image->second);
                break;
            }
        }
    }
    return result;
}

} // namespace plasfm::components
