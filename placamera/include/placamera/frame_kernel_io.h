#pragma once

#include "placamera/frame_kernel.h"
#include "placamera/result.h"

#include <array>
#include <filesystem>
#include <string>

namespace placamera
{
    enum class TsaiValidation { Compatible, Strict };
    enum class TsaiModel { Ideal, Normalized, BrownConradyAffine, BrownConrady };
    enum class TsaiAffineFormat { BrownConradyAffine, LegacyExtensions };

    /** Editable calibration in file units. Physical models use millimetres
     * for fu/fv, cu/cv, pitch and xp/yp, even when imported from legacy
     * pixel fields. Coefficients and phi (radians) retain their file signs.
     * Rotation stores the original row-major TSAI R, including measured axes.
     */
    struct TsaiRecord
    {
        TsaiModel model = TsaiModel::Ideal;
        kernel::Projection projection = kernel::Projection::Pinhole;
        double fu = 1, fv = 1, cu = 0, cv = 0, pitch = 1;
        double xp = 0, yp = 0, k1 = 0, k2 = 0, k3 = 0, p1 = 0, p2 = 0;
        double ap1 = 0, ap2 = 0, phi = 0;
        std::array<double, 3> center{};
        std::array<double, 9> rotation{1,0,0, 0,1,0, 0,0,1};
        bool standardAxes = true;
    };

    /** Return a copy without lens correction, retaining the native model and principal point. */
    inline TsaiRecord withoutDistortion(TsaiRecord record) noexcept
    {
        record.k1 = record.k2 = record.k3 = record.p1 = record.p2 = record.ap1 = record.ap2 = 0;
        return record;
    }

    /** Crop and bin a physical record without changing its native pixel convention. */
    Result<TsaiRecord> regridTsai(TsaiRecord record, int left, int top, int binning);

    Result<std::string> encodeTsai(const TsaiRecord& record,
                                  TsaiAffineFormat format = TsaiAffineFormat::BrownConradyAffine);
    Result<kernel::Frame> decodeTsai(const std::string& text,
                                    TsaiValidation validation = TsaiValidation::Compatible,
                                    TsaiRecord* record = nullptr);
    Result<kernel::Frame> loadTsaiFrameKernel(const std::filesystem::path& path,
                                              TsaiValidation validation, TsaiRecord* record = nullptr);

    /** C++17 host entry point. The file defines the world axes, length units
     * and raster coordinates. No frame identity or image size is inferred.
     */
    Result<kernel::Frame> loadTsaiFrameKernel(const std::filesystem::path& path);
}
