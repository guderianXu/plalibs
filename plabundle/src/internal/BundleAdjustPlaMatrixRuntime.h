#pragma once

#include "BundleAdjustTypes.h"

#include <plamatrix/backend/v1/schur.h>

namespace plabundle::internal
{

    plamatrix::backend::v1::SchurComplementLinearBackend plaMatrixLinearBackend(BABackend backend);

    const char* plaMatrixLinearBackendName(plamatrix::backend::v1::SchurComplementLinearBackend backend);

} // namespace plabundle::internal
