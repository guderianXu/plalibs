#include "plasfm/components/component_graph.hpp"

#include <vector>

int main()
{
    const std::vector<plasfm::ImageInput> images{
        {4, placamera::ImageId{"component-4"}, {}},
        {1, placamera::ImageId{"component-1"}, {}},
        {3, placamera::ImageId{"component-3"}, {}},
        {2, placamera::ImageId{"component-2"}, {}}};
    const std::vector<plasfm::TrackInput> tracks{
        {10, {{101, 1, 10, {0.0, 0.0}, 1.0, std::nullopt},
              {103, 3, 10, {1.0, 0.0}, 1.0, std::nullopt}}},
        {20, {{202, 2, 20, {0.0, 1.0}, 1.0, std::nullopt},
              {204, 4, 20, {1.0, 1.0}, 1.0, std::nullopt}}}};

    const auto result = plasfm::components::buildImageComponents(images, tracks);
    if (result.components.size() != 2 || result.components[0].id != 1 ||
        result.components[1].id != 2 ||
        result.components[0].imageIds != std::vector<plasfm::EntityId>{1, 3} ||
        result.components[1].imageIds != std::vector<plasfm::EntityId>{2, 4} ||
        result.imageToComponent.at(1) != 1 || result.imageToComponent.at(3) != 1 ||
        result.imageToComponent.at(2) != 2 || result.imageToComponent.at(4) != 2 ||
        result.trackToComponent.at(10) != 1 || result.trackToComponent.at(20) != 2)
    {
        return 1;
    }
    return 0;
}
