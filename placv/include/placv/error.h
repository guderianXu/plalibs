#pragma once

#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>

namespace placv
{
    enum class ErrorCategory
    {
        Argument,
        Range,
        Resource,
        State,
        Computation,
        Device,
        Io
    };

    /// Base for errors diagnosed by PlaCV. Standard allocation failures may propagate
    /// as std::bad_alloc/std::length_error; exceptions while constructing errors may too.
    class Error : public std::runtime_error
    {
    public:
        Error(ErrorCategory category, const std::string& detail) : std::runtime_error(detail), _category(category)
        {
        }
        ErrorCategory category() const noexcept
        {
            return _category;
        }

    private:
        ErrorCategory _category;
    };

    class ArgumentError : public Error
    {
    public:
        explicit ArgumentError(const std::string& detail) : Error(ErrorCategory::Argument, detail)
        {
        }
    };
    class RangeError : public Error
    {
    public:
        explicit RangeError(const std::string& detail) : Error(ErrorCategory::Range, detail)
        {
        }
    };
    class ResourceError : public Error
    {
    public:
        explicit ResourceError(const std::string& detail) : Error(ErrorCategory::Resource, detail)
        {
        }
    };
    class StateError : public Error
    {
    public:
        explicit StateError(const std::string& detail) : Error(ErrorCategory::State, detail)
        {
        }
    };
    class ComputationError : public Error
    {
    public:
        explicit ComputationError(const std::string& detail) : Error(ErrorCategory::Computation, detail)
        {
        }
    };
    class DeviceError : public Error
    {
    public:
        explicit DeviceError(const std::string& detail) : Error(ErrorCategory::Device, detail)
        {
        }
    };

    /// Shared by reader and writer; codes have identical meanings in both directions.
    enum class IoErrorCode
    {
        OpenFailed,
        InvalidData,
        UnsupportedFormat,
        TruncatedData,
        ResourceLimit,
        IoError
    };

    class IoError : public Error
    {
    public:
        IoError(IoErrorCode code, std::filesystem::path path, const std::string& detail)
            : Error(ErrorCategory::Io, message(path, detail)), _code(code), _path(std::move(path))
        {
        }
        IoErrorCode code() const noexcept
        {
            return _code;
        }
        const std::filesystem::path& path() const noexcept
        {
            return _path;
        }

    private:
        static std::string message(const std::filesystem::path& path, const std::string& detail)
        {
            const std::u8string text = path.generic_u8string();
            return detail + " [" + std::string(reinterpret_cast<const char*>(text.data()), text.size()) + "]";
        }
        IoErrorCode _code;
        std::filesystem::path _path;
    };
} // namespace placv
