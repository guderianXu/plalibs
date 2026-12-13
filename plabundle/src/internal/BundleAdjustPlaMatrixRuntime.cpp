#include "BundleAdjustPlaMatrixRuntime.h"

#include "BundleAdjustPlaMatrix.h"

#include <plamatrix/backend/v1/opencl_runtime.h>
#include <plamatrix/backend/v1/vulkan_capabilities.h>

#ifdef PLAMATRIX_WITH_CUDA
#include <cuda_runtime_api.h>
#endif

#include <stdexcept>
#include <string>

namespace plabundle::internal
{

    plamatrix::backend::v1::SchurComplementLinearBackend plaMatrixLinearBackend(BABackend backend)
    {
        switch (backend)
        {
        case BABackend::PlaMatrixCpu:
            return plamatrix::backend::v1::hasSparseDirectSchurSolver()
                       ? plamatrix::backend::v1::SchurComplementLinearBackend::SparseCpu
                       : plamatrix::backend::v1::SchurComplementLinearBackend::DenseCpu;
        case BABackend::PlaMatrixCuda:
            return plamatrix::backend::v1::SchurComplementLinearBackend::Cuda;
        case BABackend::PlaMatrixVulkan:
            return plamatrix::backend::v1::SchurComplementLinearBackend::Vulkan;
        case BABackend::PlaMatrixOpenCl:
            return plamatrix::backend::v1::SchurComplementLinearBackend::OpenCl;
        case BABackend::Auto:
            break;
        }
        throw std::invalid_argument("PlaMatrix solve requires a concrete backend");
    }

    const char* plaMatrixLinearBackendName(plamatrix::backend::v1::SchurComplementLinearBackend backend)
    {
        switch (backend)
        {
        case plamatrix::backend::v1::SchurComplementLinearBackend::Cpu:
            return "block_jacobi_pcg_cpu";
        case plamatrix::backend::v1::SchurComplementLinearBackend::DenseCpu:
            return "dense_cholesky_cpu";
        case plamatrix::backend::v1::SchurComplementLinearBackend::SparseCpu:
            return "sparse_cholesky_native_cpu";
        case plamatrix::backend::v1::SchurComplementLinearBackend::Cuda:
            return "block_jacobi_pcg_cuda";
        case plamatrix::backend::v1::SchurComplementLinearBackend::OpenCl:
            return "block_jacobi_pcg_opencl";
        case plamatrix::backend::v1::SchurComplementLinearBackend::Vulkan:
            return "block_jacobi_pcg_vulkan";
        }
        return "unknown";
    }

    bool isPlaMatrixBackendAvailable(BABackend backend, int deviceIndex, std::string* message)
    {
        if (backend == BABackend::PlaMatrixCpu)
        {
            return true;
        }
        if (deviceIndex < 0)
        {
            if (message)
            {
                *message = "PlaMatrix device index must be non-negative";
            }
            return false;
        }
        if (backend == BABackend::PlaMatrixCuda)
        {
#ifdef PLAMATRIX_WITH_CUDA
            int device_count = 0;
            const cudaError_t error = cudaGetDeviceCount(&device_count);
            if (error == cudaSuccess && deviceIndex < device_count)
            {
                return true;
            }
            if (message)
            {
                *message = error == cudaSuccess
                               ? "PlaMatrix CUDA device index is out of range"
                               : std::string("PlaMatrix CUDA runtime is unavailable: ") + cudaGetErrorString(error);
            }
#else
            if (message)
            {
                *message = "PlaMatrix was built without CUDA support";
            }
#endif
            return false;
        }
        if (backend == BABackend::PlaMatrixOpenCl)
        {
            if (!plamatrix::backend::v1::opencl::hasUsableOpenClDevice())
            {
                if (message)
                {
                    *message = "PlaMatrix has no usable OpenCL GPU with an online compiler";
                }
                return false;
            }
            const int selected_index = plamatrix::backend::v1::opencl::selectedOpenClDeviceIndex();
            if (deviceIndex != selected_index)
            {
                if (message)
                {
                    *message = "PlaMatrix OpenCL selected device " + std::to_string(selected_index) +
                               ", which does not match requested device " + std::to_string(deviceIndex);
                }
                return false;
            }
#ifdef PLAMATRIX_WITH_OPENCL
            if (!plamatrix::backend::v1::opencl::OpenClRuntime::instance().supportsFp64())
            {
                if (message)
                {
                    *message = "PlaMatrix OpenCL device " + plamatrix::backend::v1::opencl::selectedOpenClDeviceName() +
                               " does not support the FP64 arithmetic required by PlaBundle";
                }
                return false;
            }
#endif
            return true;
        }
        if (backend == BABackend::PlaMatrixVulkan)
        {
            if (deviceIndex != 0)
            {
                if (message)
                {
                    *message = "PlaMatrix Vulkan automatic runtime currently selects device index 0";
                }
                return false;
            }
            if (!plamatrix::backend::v1::vulkan::hasUsableVulkanDevice())
            {
                if (message)
                {
                    *message = "PlaMatrix has no usable Vulkan compute device";
                }
                return false;
            }
            return true;
        }
        if (message)
        {
            *message = "backend is not a concrete PlaMatrix backend";
        }
        return false;
    }

} // namespace plabundle::internal
