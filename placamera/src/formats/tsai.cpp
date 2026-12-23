#include <array>
#include <cctype>
#include <cmath>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <initializer_list>
#include <limits>
#include <locale>
#include <map>
#include <optional>
#include <regex>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "placamera/tsai.h"

namespace placamera
{
    namespace
    {

        std::string trimAsciiWhitespace(std::string_view text)
        {
            const auto first = text.find_first_not_of(" \t\r\n\f\v");
            if (first == std::string_view::npos)
            {
                return {};
            }
            const auto last = text.find_last_not_of(" \t\r\n\f\v");
            return std::string(text.substr(first, last - first + 1));
        }

        std::string asciiLowerCopy(std::string text)
        {
            for (char& value : text)
            {
                if (value >= 'A' && value <= 'Z')
                {
                    value = static_cast<char>(value + ('a' - 'A'));
                }
            }
            return text;
        }

        std::string pathText(const std::filesystem::path& path)
        {
            const auto utf8 = path.u8string();
            return std::string(reinterpret_cast<const char*>(utf8.data()), utf8.size());
        }

        bool extractDoublesFromText(const std::string& text, std::vector<double>& values)
        {
            values.clear();
            static const std::regex number_pattern(R"([+-]?(?:(?:\d+\.?\d*)|(?:\.\d+))(?:[eE][+-]?\d+)?)");
            for (auto it = std::sregex_iterator(text.begin(), text.end(), number_pattern); it != std::sregex_iterator();
                 ++it)
            {
                try
                {
                    values.push_back(std::stod(it->str()));
                }
                catch (const std::exception&)
                {
                }
            }
            return !values.empty();
        }

        struct TsaiParameters
        {
            double focalXMillimeters = 0.0;
            double focalYMillimeters = 0.0;
            double principalXMillimeters = 0.0;
            double principalYMillimeters = 0.0;
            double pixelPitchMillimeters = 1.0;
            std::array<double, 3> center{{0.0, 0.0, 0.0}};
            std::array<double, 9> rotation{{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}};
            double radialK1 = 0.0;
            double radialK2 = 0.0;
            double radialK3 = 0.0;
            double tangentialP1 = 0.0;
            double tangentialP2 = 0.0;
            int uAxisSign = 1;
            int vAxisSign = 1;
            bool depthAxisFlipped = false;
            std::optional<FrameCalibration> physical;
            FrameProjectionModel projection = FrameProjectionModel::Perspective;
        };

        bool startsWithKey(const std::string& textLower, const std::string& keyLower)
        {
            if (textLower.rfind(keyLower, 0) != 0)
            {
                return false;
            }
            if (textLower.size() == keyLower.size())
            {
                return true;
            }
            const char next = textLower[keyLower.size()];
            return std::isspace(static_cast<unsigned char>(next)) || next == '=' || next == ':';
        }

        bool firstNumberAfterSeparator(const std::string& line, double* value)
        {
            if (!value)
            {
                return false;
            }
            const std::size_t separator = line.find_first_of("=:");
            if (separator == std::string::npos)
            {
                return false;
            }
            std::vector<double> values;
            if (!extractDoublesFromText(line.substr(separator + 1), values) || values.empty())
            {
                return false;
            }
            *value = values.front();
            return true;
        }

        void setError(std::string* error, const std::string& message)
        {
            if (error)
            {
                *error = message;
            }
        }

        using Scalars = std::map<std::string, double>;

        // Both serializations describe the same Y-up millimetre plane. In the
        // Y-down normalized plane the second decentering term and shear flip sign.
        bool readBrownAffine(TsaiParameters& camera, const Scalars& fields, TsaiAffineFormat format, std::string* error)
        {
            const auto require = [&](std::initializer_list<const char*> keys)
            {
                for (const char* key : keys)
                {
                    if (!fields.contains(key))
                    {
                        setError(error, std::string("missing seven-parameter calibration field ") + key);
                        return false;
                    }
                }
                return true;
            };
            if (!require({"k1", "k2", "k3", "p1", "p2"}))
                return false;

            const double pitch = camera.pixelPitchMillimeters;
            double pixel = pitch;
            double f = camera.focalXMillimeters;
            double xp, yp, ap1, ap2;
            if (format == TsaiAffineFormat::LegacyExtensions)
            {
                if (!require({"sat_sim_ap1", "sat_sim_ap2", "sat_sim_distortion_model", "sat_sim_focal_length_mm",
                              "sat_sim_pixel_size_mm", "sat_sim_principal_x_mm", "sat_sim_principal_y_mm"}))
                    return false;
                const double model = fields.at("sat_sim_distortion_model");
                f = fields.at("sat_sim_focal_length_mm");
                pixel = fields.at("sat_sim_pixel_size_mm");
                if ((model != 1 && model != 2) || f <= 0 || pixel <= 0 ||
                    camera.uAxisSign != 1 || camera.vAxisSign != 1 || camera.depthAxisFlipped)
                {
                    setError(error, "invalid physical TSAI model, axes or millimetre scale");
                    return false;
                }
                if (model == 2)
                    camera.projection = FrameProjectionModel::EquidistantFisheye;
                xp = fields.at("sat_sim_principal_x_mm");
                yp = fields.at("sat_sim_principal_y_mm");
                ap1 = fields.at("sat_sim_ap1");
                ap2 = fields.at("sat_sim_ap2");
            }
            else
            {
                if (!require({"pitch", "xp", "yp", "ap1", "ap2"}))
                    return false;
                if (f != camera.focalYMillimeters)
                {
                    setError(error, "BrownConradyAffine requires equal millimetre focal lengths");
                    return false;
                }
                xp = fields.at("xp");
                yp = fields.at("yp");
                ap1 = fields.at("ap1");
                ap2 = fields.at("ap2");
            }

            const PrincipalPointDecomposition principal{camera.principalXMillimeters / pitch,
                                                        camera.principalYMillimeters / pitch,
                                                        xp / pixel, -yp / pixel};
            auto& c = camera.physical.emplace();
            c.f = f / pixel;
            c.cx = principal.imageCenterX + principal.cxOffset;
            c.cy = principal.imageCenterY + principal.cyOffset;
            c.principalPointDecomposition = principal;
            c.direction = DistortionDirection::ObservedToIdeal;
            const double f2 = f * f;
            c.k1 = fields.at("k1") * f2;
            c.k2 = fields.at("k2") * f2 * f2;
            c.k3 = fields.at("k3") * f2 * f2 * f2;
            c.p1 = fields.at("p1") * f;
            c.p2 = -fields.at("p2") * f;
            c.affineX = ap1;
            c.affineY = -ap2;
            camera.pixelPitchMillimeters = pixel;
            return true;
        }

        bool readFixedDirection(TsaiParameters& camera, const Scalars& fields, std::string* error)
        {
            for (const char* key : {"pitch", "xp", "yp", "k1", "k2", "k3", "p1", "p2", "phi"})
            {
                if (!fields.contains(key))
                {
                    setError(error, std::string("missing BrownConrady field ") + key);
                    return false;
                }
            }
            const double pitch = camera.pixelPitchMillimeters;
            const double f = camera.focalYMillimeters;
            const double f2 = f * f;
            auto& c = camera.physical.emplace();
            c.f = f / pitch;
            c.b1 = camera.focalXMillimeters / pitch - c.f;
            c.principalPointDecomposition = PrincipalPointDecomposition{
                camera.principalXMillimeters / pitch, camera.principalYMillimeters / pitch,
                fields.at("xp") / pitch, fields.at("yp") / pitch};
            c.cx = (camera.principalXMillimeters + fields.at("xp")) / pitch;
            c.cy = (camera.principalYMillimeters + fields.at("yp")) / pitch;
            c.direction = DistortionDirection::ObservedToIdeal;
            c.fixedDirection = FixedDirectionDecentering{fields.at("phi"), camera.focalXMillimeters / f};
            // Normalize the entire millimetre plane by fv. The two amplitudes
            // multiply r^2 and r^4, so their scale factors differ by fv^2.
            c.k1 = fields.at("k1") * f2;
            c.k2 = fields.at("k2") * f2 * f2;
            c.k3 = fields.at("k3") * f2 * f2 * f2;
            c.p1 = fields.at("p1") * f;
            c.p2 = fields.at("p2") * f * f2;
            return true;
        }

        std::string formatInterchangeNumber(double value)
        {
            if (std::abs(value) < 1e-14)
            {
                value = 0.0;
            }
            std::ostringstream output;
            output << std::setprecision(12) << value;
            return output.str();
        }

        std::optional<RotationMatrix> normalizedTsaiRotation(const std::array<double, 9>& input)
        {
            constexpr double maximum_correction = 1.0e-4;
            for (const double value : input)
            {
                if (!std::isfinite(value))
                {
                    return std::nullopt;
                }
            }

            std::array<double, 3> first{input[0], input[3], input[6]};
            std::array<double, 3> second{input[1], input[4], input[7]};
            const auto length = [](const std::array<double, 3>& vector)
            { return std::hypot(vector[0], vector[1], vector[2]); };
            const double first_length = length(first);
            if (!(first_length > 0.0) || !std::isfinite(first_length))
            {
                return std::nullopt;
            }
            for (double& value : first)
            {
                value /= first_length;
            }
            const double projection = first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
            for (std::size_t index = 0; index < second.size(); ++index)
            {
                second[index] -= projection * first[index];
            }
            const double second_length = length(second);
            if (!(second_length > 0.0) || !std::isfinite(second_length))
            {
                return std::nullopt;
            }
            for (double& value : second)
            {
                value /= second_length;
            }
            const std::array<double, 3> third{first[1] * second[2] - first[2] * second[1],
                                              first[2] * second[0] - first[0] * second[2],
                                              first[0] * second[1] - first[1] * second[0]};
            const RotationMatrix normalized{
                first[0], second[0], third[0], first[1], second[1], third[1], first[2], second[2], third[2]};
            for (std::size_t index = 0; index < input.size(); ++index)
            {
                if (std::abs(normalized[index] - input[index]) > maximum_correction)
                {
                    return std::nullopt;
                }
            }
            return normalized;
        }

        std::optional<TsaiParameters> parseTsaiParameters(std::istream& input, std::string* error,
                                                         TsaiValidation validation, TsaiRecord* record)
        {

            const bool strict = validation == TsaiValidation::Strict;
            TsaiParameters parameters;
            double focal_x_mm = 0.0;
            double focal_y_mm = 0.0;
            double principal_x_mm = 0.0;
            double principal_y_mm = 0.0;
            double pixel_pitch_mm = 1.0;
            std::array<double, 3> center{{0.0, 0.0, 0.0}};
            std::array<double, 9> rotation{{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}};
            double radial_k1 = 0.0;
            double radial_k2 = 0.0;
            double radial_k3 = 0.0;
            double tangential_p1 = 0.0;
            double tangential_p2 = 0.0;
            int u_axis_sign = 1;
            int v_axis_sign = 1;
            bool depth_axis_flipped = false;
            bool has_focal_x = false;
            bool has_focal_y = false;
            bool has_principal_x = false;
            bool has_principal_y = false;
            bool has_center = false;
            bool has_rotation = false;

            Scalars fields;
            bool legacy_physical = false;
            bool invalid_scalar = false;
            int lenses = 0;
            bool tsai = false;
            bool brown = false;
            bool brown_fields = false;
            bool unsupported_brown_terms = false;
            bool standard_axes = true;
            bool affine = false;
            bool affine_fields = false;
            bool version4 = false;
            int versions = 0;
            bool seenAxis[3]{};
            int projections = 0;
            bool equidistant = false;
            std::string line;
            while (std::getline(input, line))
            {
                const std::string trimmed = trimAsciiWhitespace(line.substr(0, line.find('#')));
                if (trimmed.empty())
                {
                    continue;
                }
                const std::string lower = asciiLowerCopy(trimmed);
                if (lower.starts_with("version_"))
                {
                    ++versions;
                    version4 = lower == "version_4";
                    continue;
                }
                if (lower == "pinhole" || lower == "equidistant_fisheye")
                {
                    ++projections;
                    equidistant |= lower == "equidistant_fisheye";
                    continue;
                }
                if (lower == "tsai" || lower == "null" || lower == "brownconrady" || lower == "brownconradyaffine")
                {
                    ++lenses;
                    tsai = lower == "tsai";
                    brown |= lower == "brownconrady";
                    affine |= lower == "brownconradyaffine";
                    continue;
                }
                const auto separator = lower.find_first_of("=:");
                if (strict && separator == std::string::npos)
                {
                    setError(error, "Unsupported camera model " + trimmed);
                    return std::nullopt;
                }
                const auto key = trimAsciiWhitespace(lower.substr(0, separator));
                if (strict && (key == "c" || key == "r" || key == "u_direction" ||
                               key == "v_direction" || key == "w_direction"))
                {
                    const bool axis = key != "c" && key != "r";
                    const int index = key == "u_direction" ? 0 : key == "v_direction" ? 1 : 2;
                    const bool duplicate = axis ? seenAxis[index] : key == "c" ? has_center : has_rotation;
                    if (axis) seenAxis[index] = true;
                    std::istringstream vector(trimmed.substr(separator + 1));
                    vector.imbue(std::locale::classic());
                    double value;
                    std::string extra;
                    bool valid = !duplicate;
                    for (int i = 0; valid && i < (key == "r" ? 9 : 3); ++i)
                        valid = (vector >> value) && std::isfinite(value);
                    if (!valid || vector >> extra)
                    {
                        setError(error, "Invalid or duplicate camera field " + key);
                        return std::nullopt;
                    }
                }
                const bool extension = key.starts_with("sat_sim_");
                const bool brown_field = key == "xp" || key == "yp" || key == "phi";
                const bool affine_field = key == "ap1" || key == "ap2";
                affine_fields |= affine_field;
                brown_fields |= brown_field;
                unsupported_brown_terms |= key == "k4" || key == "p3" || key == "p4";
                if (extension || brown_field || affine_field || key == "k1" || key == "k2" || key == "k3" ||
                    key == "p1" || key == "p2" ||
                    key == "fu" || key == "fv" || key == "cu" || key == "cv" || key == "pitch")
                {
                    std::istringstream scalar(trimmed.substr(separator + 1));
                    scalar.imbue(std::locale::classic());
                    double value = 0.0;
                    std::string extra;
                    if (separator == std::string::npos || !(scalar >> value) || !std::isfinite(value) ||
                        scalar >> extra || !fields.emplace(key, value).second)
                        invalid_scalar = true;
                    if (extension)
                    {
                        legacy_physical |= key != "sat_sim_distortion_model" || value != 0.0 || invalid_scalar;
                        continue;
                    }
                }
                std::vector<double> values;
                if (key == "u_direction" || key == "v_direction" || key == "w_direction")
                {
                    const std::size_t axis = key == "u_direction" ? 0 : key == "v_direction" ? 1 : 2;
                    standard_axes &= extractDoublesFromText(trimmed, values) && values.size() == 3 &&
                                     values[axis] == 1 && values[(axis+1)%3] == 0 && values[(axis+2)%3] == 0;
                }
                if (startsWithKey(lower, "fu"))
                {
                    if (extractDoublesFromText(trimmed, values) && !values.empty())
                    {
                        focal_x_mm = values.front();
                        has_focal_x = true;
                    }
                }
                else if (startsWithKey(lower, "fv"))
                {
                    if (extractDoublesFromText(trimmed, values) && !values.empty())
                    {
                        focal_y_mm = values.front();
                        has_focal_y = true;
                    }
                }
                else if (startsWithKey(lower, "cu"))
                {
                    if (extractDoublesFromText(trimmed, values) && !values.empty())
                    {
                        principal_x_mm = values.front();
                        has_principal_x = true;
                    }
                }
                else if (startsWithKey(lower, "cv"))
                {
                    if (extractDoublesFromText(trimmed, values) && !values.empty())
                    {
                        principal_y_mm = values.front();
                        has_principal_y = true;
                    }
                }
                else if (startsWithKey(lower, "c"))
                {
                    if (extractDoublesFromText(trimmed, values) && values.size() >= 3)
                    {
                        center = {values[0], values[1], values[2]};
                        has_center = true;
                    }
                }
                else if (startsWithKey(lower, "r"))
                {
                    if (extractDoublesFromText(trimmed, values) && values.size() >= 9)
                    {
                        for (std::size_t index = 0; index < rotation.size(); ++index)
                        {
                            rotation[index] = values[index];
                        }
                        has_rotation = true;
                    }
                }
                else if (startsWithKey(lower, "k1"))
                {
                    firstNumberAfterSeparator(trimmed, &radial_k1);
                }
                else if (startsWithKey(lower, "k2"))
                {
                    firstNumberAfterSeparator(trimmed, &radial_k2);
                }
                else if (startsWithKey(lower, "k3"))
                {
                    firstNumberAfterSeparator(trimmed, &radial_k3);
                }
                else if (startsWithKey(lower, "p1"))
                {
                    firstNumberAfterSeparator(trimmed, &tangential_p1);
                }
                else if (startsWithKey(lower, "p2"))
                {
                    firstNumberAfterSeparator(trimmed, &tangential_p2);
                }
                else if (startsWithKey(lower, "pitch"))
                {
                    if (extractDoublesFromText(trimmed, values) && !values.empty())
                    {
                        pixel_pitch_mm = values.front();
                    }
                }
                else if (startsWithKey(lower, "u_direction"))
                {
                    if (extractDoublesFromText(trimmed, values) && !values.empty())
                    {
                        const double dominant =
                            values.size() >= 3 ? (values[0] == 0.0 ? values[1] : values[0]) : values.front();
                        u_axis_sign = dominant < 0.0 ? -1 : 1;
                    }
                }
                else if (startsWithKey(lower, "v_direction"))
                {
                    if (extractDoublesFromText(trimmed, values) && !values.empty())
                    {
                        const double dominant =
                            values.size() >= 3 ? (values[1] == 0.0 ? values[0] : values[1]) : values.front();
                        v_axis_sign = dominant < 0.0 ? -1 : 1;
                    }
                }
                else if (startsWithKey(lower, "w_direction"))
                {
                    if (extractDoublesFromText(trimmed, values) && !values.empty())
                    {
                        const double depth = values.size() >= 3 ? values[2] : values.front();
                        depth_axis_flipped = depth < 0.0;
                    }
                }
            }

            if (!(has_focal_x && has_focal_y && has_principal_x && has_principal_y && has_center && has_rotation))
            {
                setError(error, "Tsai camera is missing fu/fv/cu/cv/c/r fields: ");
                return std::nullopt;
            }
            if (!std::isfinite(pixel_pitch_mm) || pixel_pitch_mm <= 0.0)
            {
                setError(error, "Tsai camera pixel pitch must be positive: ");
                return std::nullopt;
            }
            if (!std::isfinite(focal_x_mm) || !std::isfinite(focal_y_mm) || focal_x_mm <= 0.0 || focal_y_mm <= 0.0)
            {
                setError(error, "Tsai camera focal lengths must be positive: ");
                return std::nullopt;
            }

            parameters.focalXMillimeters = focal_x_mm;
            parameters.focalYMillimeters = focal_y_mm;
            parameters.principalXMillimeters = principal_x_mm;
            parameters.principalYMillimeters = principal_y_mm;
            parameters.pixelPitchMillimeters = pixel_pitch_mm;
            parameters.center = center;
            parameters.rotation = rotation;
            parameters.radialK1 = radial_k1;
            parameters.radialK2 = radial_k2;
            parameters.radialK3 = radial_k3;
            parameters.tangentialP1 = tangential_p1;
            parameters.tangentialP2 = tangential_p2;
            parameters.uAxisSign = u_axis_sign;
            parameters.vAxisSign = v_axis_sign;
            parameters.depthAxisFlipped = depth_axis_flipped;
            if (strict && (versions > 1 || lenses > 1 || invalid_scalar || unsupported_brown_terms || projections > 1))
            {
                setError(error, "Invalid or duplicate camera field or lens block");
                return std::nullopt;
            }
            if (affine || affine_fields || equidistant)
            {
                if (!affine || versions != 1 || !version4 || projections != 1 || lenses != 1 || !standard_axes ||
                    invalid_scalar || unsupported_brown_terms || fields.contains("phi") || legacy_physical ||
                    fields.contains("sat_sim_distortion_model"))
                {
                    setError(error, "expected VERSION_4, one projection and one unmixed BrownConradyAffine block");
                    return std::nullopt;
                }
                if (equidistant)
                    parameters.projection = FrameProjectionModel::EquidistantFisheye;
                if (!readBrownAffine(parameters, fields, TsaiAffineFormat::BrownConradyAffine, error))
                    return std::nullopt;
            }
            else if (brown || brown_fields)
            {
                if (!brown || projections != 1 || !standard_axes || unsupported_brown_terms || invalid_scalar ||
                    lenses != 1 || legacy_physical || fields.contains("sat_sim_distortion_model"))
                {
                    setError(error, "expected one BrownConrady block with standard pinhole axes and unique fields");
                    return std::nullopt;
                }
                if (!readFixedDirection(parameters, fields, error))
                    return std::nullopt;
            }
            else if (legacy_physical)
            {
                if (invalid_scalar || lenses != 1 || !tsai)
                {
                    setError(error, "invalid or duplicate physical TSAI scalar or lens block");
                    return std::nullopt;
                }
                if (strict)
                {
                    const auto model = fields.find("sat_sim_distortion_model");
                    if (model == fields.end() || (model->second != 1 && model->second != 2))
                    {
                        setError(error, model == fields.end() ? "Physical calibration requires sat_sim_distortion_model"
                                                              : "Unsupported sat_sim_distortion_model");
                        return std::nullopt;
                    }
                }
                if (!readBrownAffine(parameters, fields, TsaiAffineFormat::LegacyExtensions, error))
                    return std::nullopt;
            }
            else if (strict)
            {
                for (const auto* key : {"k1", "k2", "p1", "p2", "k3"})
                {
                    const bool present = fields.contains(key);
                    if ((!tsai && present) || (tsai && !present && std::string_view(key) != "k3"))
                    {
                        setError(error, tsai ? std::string("Missing camera field ") + key
                                             : "Calibration fields require a TSAI lens block");
                        return std::nullopt;
                    }
                }
            }
            if (record)
            {
                const auto scalar = [&](const char* key) {
                    const auto it = fields.find(key);
                    return it == fields.end() ? 0.0 : it->second;
                };
                record->model = brown ? TsaiModel::BrownConrady :
                    parameters.physical ? TsaiModel::BrownConradyAffine :
                    (tsai || fields.contains("k1") || fields.contains("k2") || fields.contains("k3") ||
                     fields.contains("p1") || fields.contains("p2")) ? TsaiModel::Normalized : TsaiModel::Ideal;
                record->projection = equidistant || parameters.projection == FrameProjectionModel::EquidistantFisheye
                                         ? kernel::Projection::Equidistant : kernel::Projection::Pinhole;
                record->pitch = parameters.pixelPitchMillimeters;
                record->fu = legacy_physical ? scalar("sat_sim_focal_length_mm") : focal_x_mm;
                record->fv = legacy_physical ? record->fu : focal_y_mm;
                record->cu = legacy_physical ? principal_x_mm / pixel_pitch_mm * record->pitch : principal_x_mm;
                record->cv = legacy_physical ? principal_y_mm / pixel_pitch_mm * record->pitch : principal_y_mm;
                record->xp = scalar(legacy_physical ? "sat_sim_principal_x_mm" : "xp");
                record->yp = scalar(legacy_physical ? "sat_sim_principal_y_mm" : "yp");
                record->ap1 = scalar(legacy_physical ? "sat_sim_ap1" : "ap1");
                record->ap2 = scalar(legacy_physical ? "sat_sim_ap2" : "ap2");
                record->phi = scalar("phi");
                record->k1 = radial_k1;
                record->k2 = radial_k2;
                record->k3 = radial_k3;
                record->p1 = tangential_p1;
                record->p2 = tangential_p2;
                record->center = center;
                record->rotation = rotation;
                record->standardAxes = standard_axes;
            }
            return parameters;
        }

    } // namespace

    Result<TsaiFramePinhole>
    readTsaiFramePinhole(std::istream& input, CameraDefinitionId definition_id, FrameId world_frame)
    {
        return readTsaiFramePinhole(input, std::move(definition_id), std::move(world_frame),
                                     TsaiValidation::Compatible, nullptr);
    }

    Result<TsaiFramePinhole> readTsaiFramePinhole(std::istream& input, CameraDefinitionId definition_id,
                                                  FrameId world_frame, TsaiValidation validation, TsaiRecord* record)
    {
        std::string parse_error;
        TsaiRecord parsed;
        const auto parameters = parseTsaiParameters(input, &parse_error, validation, record ? &parsed : nullptr);
        if (!parameters)
        {
            return Result<TsaiFramePinhole>::failure(
                CameraErrorCode::ParseFailure, std::move(parse_error), "Tsai stream");
        }

        try
        {
            const auto rotation = normalizedTsaiRotation(parameters->rotation);
            if (!rotation)
            {
                return Result<TsaiFramePinhole>::failure(CameraErrorCode::InvalidPose,
                                                         "Tsai camera rotation is not a proper near-orthonormal matrix",
                                                         "Tsai stream");
            }
            if (parameters->physical)
            {
                auto calibration = *parameters->physical;
                if (!calibration.fixedDirection)
                {
                    // Seven-term TSAI stores measured axes. With Q the orthonormal
                    // pose, R^T = L Q^T. Keeping L preserves the oblique rays.
                    std::size_t index = 0;
                    for (int row = 0; row < 3; ++row)
                        for (int column = 0; column <= row; ++column)
                        {
                            double dot = 0;
                            for (int k = 0; k < 3; ++k)
                                dot += parameters->rotation[3*k + row] * (*rotation)[3*k + column];
                            calibration.axes.lower[index++] = dot;
                        }
                }
                const auto convention = calibration.fixedDirection ? PixelConvention::PixelCenter
                                                                   : PixelConvention::PixelCorner;
                auto definition = FramePinholeDefinition::create(std::move(definition_id),
                                                                 calibration,
                                                                 convention,
                                                                 world_frame,
                                                                 false,
                                                                 parameters->pixelPitchMillimeters,
                                                                 1, 1, parameters->projection);
                auto pose = Pose::create(world_frame, parameters->center, *rotation);
                if (record) *record = parsed;
                return Result<TsaiFramePinhole>::success({std::move(definition), std::move(pose)});
            }
            const double inverse_pitch = 1.0 / parameters->pixelPitchMillimeters;
            const FrameIntrinsics intrinsics{parameters->focalXMillimeters * inverse_pitch,
                                             parameters->focalYMillimeters * inverse_pitch,
                                             parameters->principalXMillimeters * inverse_pitch,
                                             parameters->principalYMillimeters * inverse_pitch,
                                             parameters->pixelPitchMillimeters,
                                             parameters->uAxisSign,
                                             parameters->vAxisSign};
            const BrownConradyDistortion distortion{parameters->radialK1,
                                                    parameters->radialK2,
                                                    parameters->radialK3,
                                                    parameters->tangentialP1,
                                                    parameters->tangentialP2};
            auto definition = FramePinholeDefinition::create(std::move(definition_id),
                                                             intrinsics,
                                                             distortion,
                                                             PixelConvention::PixelCenter,
                                                             world_frame,
                                                             parameters->depthAxisFlipped);
            auto pose = Pose::create(world_frame, parameters->center, *rotation);
            if (record) *record = parsed;
            return Result<TsaiFramePinhole>::success({std::move(definition), std::move(pose)});
        }
        catch (const CameraValidationError& error)
        {
            return Result<TsaiFramePinhole>::failure(
                error.code(), "invalid Tsai camera: " + std::string(error.what()), "Tsai stream");
        }
        catch (const std::exception& exception)
        {
            return Result<TsaiFramePinhole>::failure(CameraErrorCode::InvalidModelState,
                                                     "invalid Tsai camera: " + std::string(exception.what()),
                                                     "Tsai stream");
        }
    }

    Result<TsaiFramePinhole>
    loadTsaiFramePinhole(const std::filesystem::path& path, CameraDefinitionId definitionId, FrameId worldFrame)
    {
        if (path.empty())
        {
            return Result<TsaiFramePinhole>::failure(CameraErrorCode::InvalidArgument, "Tsai camera path is empty");
        }
        std::ifstream input(path);
        if (!input)
        {
            return Result<TsaiFramePinhole>::failure(
                CameraErrorCode::IoFailure, "cannot open Tsai camera file", pathText(path));
        }
        auto parsed = readTsaiFramePinhole(input, std::move(definitionId), std::move(worldFrame));
        if (!parsed)
        {
            CameraError error = parsed.error();
            error.source = pathText(path);
            return Result<TsaiFramePinhole>::failure(std::move(error));
        }
        return parsed;
    }

    namespace
    {
        void writeRecord(std::ostream& out, const TsaiRecord& r, TsaiAffineFormat format)
        {
            const bool affine = r.model == TsaiModel::BrownConradyAffine;
            const bool fixed = r.model == TsaiModel::BrownConrady;
            const bool legacy = affine && format == TsaiAffineFormat::LegacyExtensions;
            const double scale = legacy ? r.pitch : 1.0;
            out << std::setprecision(std::numeric_limits<double>::max_digits10);
            if (fixed || (affine && !legacy))
                out << "VERSION_4\n" << (r.projection == kernel::Projection::Pinhole
                                             ? "PINHOLE\n" : "EQUIDISTANT_FISHEYE\n");
            else
                out << "VERSION_3\n";
            out << "fu = " << r.fu / scale << "\nfv = " << r.fv / scale
                << "\ncu = " << r.cu / scale << "\ncv = " << r.cv / scale
                << "\nu_direction = 1 0 0\nv_direction = 0 1 0\nw_direction = 0 0 1\nC =";
            for (double v : r.center) out << ' ' << v;
            out << "\nR =";
            for (double v : r.rotation) out << ' ' << v;
            out << "\npitch = " << r.pitch / scale;
            if (r.model == TsaiModel::Ideal)
            {
                out << "\nNULL\n";
                return;
            }
            if (legacy || r.model == TsaiModel::Normalized)
                out << "\nTSAI";
            else
                out << (affine ? "\nBrownConradyAffine" : "\nBrownConrady")
                    << "\nxp = " << r.xp << "\nyp = " << r.yp;
            out << "\nk1 = " << r.k1 << "\nk2 = " << r.k2 << "\nk3 = " << r.k3
                << "\np1 = " << r.p1 << "\np2 = " << r.p2;
            if (fixed)
                out << "\nphi = " << r.phi;
            else if (legacy)
                out << "\nsat_sim_ap1 = " << r.ap1 << "\nsat_sim_ap2 = " << r.ap2
                    << "\nsat_sim_distortion_model = " << (r.projection == kernel::Projection::Pinhole ? 1 : 2)
                    << "\nsat_sim_focal_length_mm = " << r.fu << "\nsat_sim_pixel_size_mm = " << r.pitch
                    << "\nsat_sim_principal_x_mm = " << r.xp << "\nsat_sim_principal_y_mm = " << r.yp;
            else if (affine)
                out << "\nap1 = " << r.ap1 << "\nap2 = " << r.ap2;
            out << '\n';
        }
    }

    Result<std::string> encodeTsai(const TsaiRecord& r, TsaiAffineFormat format)
    {
        using Output = Result<std::string>;
        const bool affine = r.model == TsaiModel::BrownConradyAffine;
        const bool fixed = r.model == TsaiModel::BrownConrady;
        if (!r.standardAxes || (!affine && r.projection != kernel::Projection::Pinhole) ||
            (affine && r.fu != r.fv) || (!affine && !fixed && r.model != TsaiModel::Normalized &&
                                         r.model != TsaiModel::Ideal) ||
            (format != TsaiAffineFormat::BrownConradyAffine && format != TsaiAffineFormat::LegacyExtensions) ||
            (r.projection != kernel::Projection::Equidistant && r.projection != kernel::Projection::Pinhole))
            return Output::failure(CameraErrorCode::UnsupportedModel, "unsupported TSAI model, axes or focal lengths");
        if (!(r.pitch > 0 && r.fu > 0 && r.fv > 0))
            return Output::failure(CameraErrorCode::InvalidArgument, "invalid TSAI focal lengths or pitch");
        for (const double v : r.center)
            if (!std::isfinite(v)) return Output::failure(CameraErrorCode::InvalidPose, "invalid TSAI centre");
        if (!normalizedTsaiRotation(r.rotation))
            return Output::failure(CameraErrorCode::InvalidPose, "invalid TSAI rotation");
        for (const auto value : {r.fu, r.fv, r.cu, r.cv, r.pitch, r.xp, r.yp, r.k1, r.k2, r.k3,
                                 r.p1, r.p2, r.ap1, r.ap2, r.phi, r.fu / r.pitch, r.fv / r.pitch,
                                 r.cu / r.pitch, r.cv / r.pitch})
            if (!std::isfinite(value))
                return Output::failure(CameraErrorCode::InvalidArgument, "non-finite TSAI calibration");
        std::ostringstream out;
        out.imbue(std::locale::classic());
        writeRecord(out, r, format);
        return Output::success(out.str());
    }

    Result<void> writeTsaiFramePinhole(std::ostream& output, const TsaiFramePinhole& camera)
    {
        return writeTsaiFramePinhole(output, camera, TsaiAffineFormat::BrownConradyAffine);
    }

    Result<void> writeTsaiFramePinhole(std::ostream& output, const TsaiFramePinhole& camera, TsaiAffineFormat format)
    {
        const auto fail = [](CameraErrorCode code, std::string message)
        { return Result<void>::failure(code, std::move(message), "Tsai stream"); };
        if (!camera.definition || camera.definition->groundFrame() != camera.pose.frame)
        {
            return fail(CameraErrorCode::FrameMismatch, "Tsai camera definition and pose must share a world frame");
        }
        const auto& intrinsics = camera.definition->intrinsics();
        const auto& distortion = camera.definition->distortion();
        const bool affine = !distortion.fixedDirection && distortion.direction == DistortionDirection::ObservedToIdeal;
        const auto projection = camera.definition->projectionModel();
        if (affine && (intrinsics.focalX != intrinsics.focalY || intrinsics.skew != 0 ||
                         intrinsics.uAxisSign != 1 || intrinsics.vAxisSign != 1 || camera.definition->depthAxisFlipped() ||
                         distortion.radialK4 != 0 || distortion.tangentialP3 != 0 || distortion.tangentialP4 != 0))
        {
            return fail(CameraErrorCode::UnsupportedModel, "calibration cannot be represented by seven physical terms");
        }
        if (!affine && (distortion.affineX != 0 || distortion.affineY != 0))
            return fail(CameraErrorCode::UnsupportedModel, "standard TSAI cannot store input affine terms");
        if (!affine && projection != FrameProjectionModel::Perspective)
        {
            return fail(CameraErrorCode::UnsupportedModel, "Tsai export requires a perspective camera");
        }
        try
        {
            Pose::create(camera.pose.frame, camera.pose.center, camera.pose.cameraToWorldRotation);
        }
        catch (const std::exception& exception)
        {
            return fail(CameraErrorCode::InvalidPose, "invalid Tsai camera pose: " + std::string(exception.what()));
        }

        if (format != TsaiAffineFormat::BrownConradyAffine && format != TsaiAffineFormat::LegacyExtensions)
            return fail(CameraErrorCode::InvalidArgument, "unknown seven-parameter TSAI format");

        output << std::setprecision(std::numeric_limits<double>::max_digits10);
        if (affine || distortion.fixedDirection)
        {
            if (distortion.fixedDirection)
            {
                const double aspect = intrinsics.focalX / intrinsics.focalY;
                const double calibrated = distortion.fixedDirection->aspect;
                if (intrinsics.skew != 0 || intrinsics.axes != FrameAxisCorrection{} ||
                    camera.definition->pixelConvention() != PixelConvention::PixelCenter ||
                    std::abs(aspect - calibrated) > 8 * std::numeric_limits<double>::epsilon() * calibrated)
                    return fail(CameraErrorCode::UnsupportedModel, "BrownConrady requires a single pixel pitch and standard axes");
            }
            const auto c = camera.definition->calibration();
            const double pixel = intrinsics.pixelPitch;
            const double pitch = pixel;
            const double f = c.f * pixel;
            const double f2 = f * f;
            const auto& principal = c.principalPointDecomposition;
            const double cu = principal ? principal->imageCenterX : c.cx;
            const double cv = principal ? principal->imageCenterY : c.cy;
            const double dx = principal && cu + principal->cxOffset == c.cx ? principal->cxOffset : c.cx - cu;
            const double dy = principal && cv + principal->cyOffset == c.cy ? principal->cyOffset : c.cy - cv;
            const double xp = dx * pixel;
            const double yp = (affine ? -dy : dy) * pixel;

            TsaiRecord record;
            record.model = affine ? TsaiModel::BrownConradyAffine : TsaiModel::BrownConrady;
            record.projection = projection == FrameProjectionModel::Perspective
                                  ? kernel::Projection::Pinhole : kernel::Projection::Equidistant;
            record.fu = intrinsics.focalX * pitch;
            record.fv = intrinsics.focalY * pitch;
            record.cu = cu * pitch;
            record.cv = cv * pitch;
            record.pitch = pitch;
            record.xp = xp;
            record.yp = yp;
            record.k1 = c.k1 / f2;
            record.k2 = c.k2 / f2 / f2;
            record.k3 = c.k3 / f2 / f2 / f2;
            record.p1 = c.p1 / f;
            record.p2 = distortion.fixedDirection ? c.p2 / f / f2 : -c.p2 / f;
            if (distortion.fixedDirection) record.phi = distortion.fixedDirection->phiRadians;
            record.ap1 = c.affineX;
            record.ap2 = -c.affineY;
            record.center = camera.pose.center;
            const auto& q = camera.pose.cameraToWorldRotation;
            int index = 0;
            for (int i = 0; i < 9; i += 3)
                for (double v : intrinsics.axes.apply({q[i], q[i+1], q[i+2]}))
                    record.rotation[index++] = v;
            writeRecord(output, record, format);
            if (!output.good())
                return fail(CameraErrorCode::IoFailure, "cannot write physical TSAI output");
            return Result<void>::success();
        }
        output << "fu = " << intrinsics.focalX * intrinsics.pixelPitch << "\n";
        output << "fv = " << intrinsics.focalY * intrinsics.pixelPitch << "\n";
        output << "cu = " << intrinsics.principalX * intrinsics.pixelPitch << "\n";
        output << "cv = " << intrinsics.principalY * intrinsics.pixelPitch << "\n";
        output << "c = " << camera.pose.center[0] << " " << camera.pose.center[1] << " " << camera.pose.center[2]
               << "\n";
        output << "r = ";
        for (std::size_t index = 0; index < camera.pose.cameraToWorldRotation.size(); ++index)
        {
            if (index != 0)
            {
                output << ' ';
            }
            output << camera.pose.cameraToWorldRotation[index];
        }
        output << "\n";
        output << "k1 = " << distortion.radialK1 << "\n";
        output << "k2 = " << distortion.radialK2 << "\n";
        output << "k3 = " << distortion.radialK3 << "\n";
        output << "p1 = " << distortion.tangentialP1 << "\n";
        output << "p2 = " << distortion.tangentialP2 << "\n";
        output << "pitch = " << intrinsics.pixelPitch << "\n";
        output << "u_direction = " << intrinsics.uAxisSign << "\n";
        output << "v_direction = " << intrinsics.vAxisSign << "\n";
        output << "w_direction = " << (camera.definition->depthAxisFlipped() ? -1 : 1) << "\n";
        if (!output.good())
        {
            return fail(CameraErrorCode::IoFailure, "cannot write Tsai output");
        }
        return Result<void>::success();
    }

    Result<void> saveTsaiFramePinhole(const TsaiFramePinhole& camera, const std::filesystem::path& path)
    {
        return saveTsaiFramePinhole(camera, path, TsaiAffineFormat::BrownConradyAffine);
    }

    Result<void> saveTsaiFramePinhole(const TsaiFramePinhole& camera, const std::filesystem::path& path,
                                      TsaiAffineFormat format)
    {
        if (path.empty())
        {
            return Result<void>::failure(CameraErrorCode::InvalidArgument, "Tsai output path is empty");
        }
        std::ostringstream serialized;
        const auto serialized_result = writeTsaiFramePinhole(serialized, camera, format);
        if (!serialized_result)
        {
            return serialized_result;
        }
        std::ofstream output(path);
        if (!output)
        {
            return Result<void>::failure(CameraErrorCode::IoFailure, "cannot open Tsai output file", pathText(path));
        }
        output << serialized.str();
        if (!output.good())
        {
            return Result<void>::failure(CameraErrorCode::IoFailure, "cannot write Tsai output file", pathText(path));
        }
        return Result<void>::success();
    }

    Result<void> writeTsaiPixelCamera(std::ostream& output, const TsaiPixelCamera& camera)
    {
        output << "VERSION_3\nPINHOLE\nTSAI\n";
        output << "fu = " << formatInterchangeNumber(camera.focalX) << "\n";
        output << "fv = " << formatInterchangeNumber(camera.focalY) << "\n";
        output << "cu = " << formatInterchangeNumber(camera.principalX) << "\n";
        output << "cv = " << formatInterchangeNumber(camera.principalY) << "\n";
        output << "u_direction = 1 0 0\nv_direction = 0 1 0\nw_direction = 0 0 1\npitch = 1\n";
        for (std::size_t index = 0; index < camera.distortion.size(); ++index)
        {
            constexpr std::array<const char*, 5> keys{"k1", "k2", "k3", "p1", "p2"};
            output << keys[index] << " = " << formatInterchangeNumber(camera.distortion[index]) << "\n";
        }
        output << "C = " << formatInterchangeNumber(camera.center[0]) << " "
               << formatInterchangeNumber(camera.center[1]) << " " << formatInterchangeNumber(camera.center[2])
               << "\nR = ";
        for (std::size_t index = 0; index < camera.cameraToWorldRotation.size(); ++index)
        {
            if (index != 0)
            {
                output << " ";
            }
            output << formatInterchangeNumber(camera.cameraToWorldRotation[index]);
        }
        output << "\n";
        if (!output.good())
        {
            return Result<void>::failure(CameraErrorCode::IoFailure, "cannot write Tsai output", "Tsai stream");
        }
        return Result<void>::success();
    }

} // namespace placamera
