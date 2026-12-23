#include "placamera/frame_kernel_io.h"

#include "placamera/frame_kernel_adapter.h"
#include "placamera/tsai.h"

#include <fstream>
#include <sstream>

namespace placamera
{
    namespace
    {
        Result<kernel::Frame> readKernel(std::istream& input, TsaiValidation validation, TsaiRecord* record)
        {
            TsaiRecord parsed;
            auto geometry = readTsaiFramePinhole(input, CameraDefinitionId("tsai"), FrameId("world"),
                                                  validation, record ? &parsed : nullptr);
            if (!geometry)
                return Result<kernel::Frame>::failure(geometry.error());
            auto result = makeFrameKernel(geometry.value());
            if (result && record) *record = parsed;
            return result;
        }
    }

    Result<kernel::Frame> decodeTsai(const std::string& text, TsaiValidation validation, TsaiRecord* record)
    {
        std::istringstream input(text);
        return readKernel(input, validation, record);
    }

    Result<kernel::Frame> loadTsaiFrameKernel(const std::filesystem::path& path, TsaiValidation validation,
                                              TsaiRecord* record)
    {
        std::ifstream input(path);
        if (!input)
            return Result<kernel::Frame>::failure(CameraErrorCode::IoFailure, "cannot open Tsai camera file");
        return readKernel(input, validation, record);
    }

    Result<kernel::Frame> loadTsaiFrameKernel(const std::filesystem::path& path)
    {
        const auto geometry = loadTsaiFramePinhole(path, CameraDefinitionId("tsai"), FrameId("world"));
        if (!geometry)
            return Result<kernel::Frame>::failure(geometry.error());
        return makeFrameKernel(geometry.value());
    }

    Result<TsaiRecord> regridTsai(TsaiRecord r, int left, int top, int binning)
    {
        const bool fixed = r.model == TsaiModel::BrownConrady;
        if (!fixed && r.model != TsaiModel::BrownConradyAffine)
            return Result<TsaiRecord>::failure(CameraErrorCode::UnsupportedModel, "expected a physical camera");
        // Keep millimetre offsets separate from the sampled image centre.
        if (!(r.pitch > 0) || !std::isfinite(r.pitch))
            return Result<TsaiRecord>::failure(CameraErrorCode::InvalidArgument, "invalid pixel pitch");
        kernel::Frame frame;
        frame.firstPixelCenter = fixed ? 0 : 0.5;
        frame.lens.cx = r.cu / r.pitch;
        frame.lens.cy = r.cv / r.pitch;
        const double pitch = r.pitch * binning;
        if (!(pitch > 0) || !std::isfinite(pitch) ||
            kernel::regrid(frame, {left, top, binning, frame.firstPixelCenter}) != kernel::Status::Ok)
            return Result<TsaiRecord>::failure(CameraErrorCode::InvalidArgument, "invalid camera grid");
        if (left || top || binning != 1)
        {
            r.cu = frame.lens.cx * pitch;
            r.cv = frame.lens.cy * pitch;
            r.pitch = pitch;
        }
        return Result<TsaiRecord>::success(r);
    }
}
