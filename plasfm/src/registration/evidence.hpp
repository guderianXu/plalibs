#pragma once

#include "plasfm/registration/resection.hpp"
#include "plasfm/initialization/two_view_initialize.hpp"

namespace plasfm::registration::detail
{
RegistrationFailure seedFailure(const initialization::TwoViewResult& seed);
RegistrationFailure evidence(const ImageInput& image,
                             const std::vector<ResectionObservation>& matches,
                             std::size_t minimum, const ResectionResult* estimate = nullptr);

// Add publication-time support and up to three rematching neighbors on each
// side of the registration frontier. Never infer a PnP result from final points.
void completeFailures(const Problem& input, Result& result);
} // namespace plasfm::registration::detail
