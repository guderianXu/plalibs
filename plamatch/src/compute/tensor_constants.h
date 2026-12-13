#pragma once

#include <map>
#include <string>
#include <utility>

#include "tensor_backend.h"

namespace plamatch::tensor_detail
{
    // One extraction owns its immutable constants. Reuse across pyramid levels
    // and feature batches, without retaining GPU memory between API requests.
    class TensorConstants
    {
    public:
        explicit TensorConstants(pm::Device device) : _device(device), _previous(_active)
        {
            _active = this;
        }
        ~TensorConstants()
        {
            _active = _previous;
        }
        TensorConstants(const TensorConstants&) = delete;
        TensorConstants& operator=(const TensorConstants&) = delete;

        template <class Factory>
        static std::vector<pm::Tensor> get(const std::string& key, pm::Device device, Factory create)
        {
            if (!_active || _active->_device != device)
                return create();
            auto& values = _active->_values;
            const auto found = values.find(key);
            if (found != values.end())
                return found->second;
            return values.emplace(key, create()).first->second;
        }

    private:
        inline static thread_local TensorConstants* _active = nullptr;
        pm::Device _device;
        TensorConstants* _previous;
        std::map<std::string, std::vector<pm::Tensor>> _values;
    };
} // namespace plamatch::tensor_detail
