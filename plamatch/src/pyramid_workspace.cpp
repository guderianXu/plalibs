#include <algorithm>
#include <array>
#include <mutex>
#include <new>
#include <utility>

#include "pyramid_workspace.h"
#include "common.h"
#include "plamatch/sift.h"
#include "plamatch/hct.h"

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace plamatch::detail
{
    namespace
    {
        constexpr auto alignment = std::align_val_t{64};
        constexpr std::size_t MiB = 1024 * 1024;

        std::size_t defaultLimit()
        {
#ifdef _WIN32
            MEMORYSTATUSEX status{};
            status.dwLength = sizeof(status);
            if (GlobalMemoryStatusEx(&status))
            {
                // Bound idle storage even on large hosts.
                return static_cast<std::size_t>(std::min<ULONGLONG>(2176 * MiB, status.ullTotalPhys / 32));
            }
#endif
            return 256 * MiB;
        }

        bool underPressure()
        {
#ifdef _WIN32
            MEMORYSTATUSEX status{};
            status.dwLength = sizeof(status);
            if (GlobalMemoryStatusEx(&status))
                return status.ullAvailPhys < status.ullTotalPhys / 12 || status.ullAvailPageFile < 512 * MiB;
#endif
            return false;
        }

        using Buffer = std::unique_ptr<PyramidWorkspace>;
        using Slots = std::array<Buffer, 8>;

        struct Cache
        {
            std::mutex mutex;
            std::size_t limit = defaultLimit();
            Slots idle;

            // Newest first. Destruction of evicted, potentially GiB-sized buffers
            // happens after unlocking, including when another caller clears the cache.
            std::size_t trim(std::size_t budget, Slots& discarded)
            {
                std::size_t freed = 0;
                for (std::size_t i = 0; i < idle.size(); ++i)
                {
                    if (!idle[i]) continue;
                    const auto bytes = idle[i]->bytes();
                    if (bytes <= budget) budget -= bytes;
                    else
                    {
                        freed += bytes;
                        discarded[i] = std::move(idle[i]);
                    }
                }
                return freed;
            }

            Buffer take(std::size_t elements)
            {
                const auto request = detail::checkedProduct(elements, sizeof(float));
                const bool pressure = underPressure();
                // Variable-resolution flights can cross many size classes. Grow a
                // large slot on demand rather than retaining a copy of each size.
                constexpr auto large = 16 * MiB / sizeof(float);
                const bool grow = !pressure && elements >= large;
                Slots discarded;
                std::lock_guard lock(mutex);
                Buffer* best = nullptr;
                for (auto& item : idle)
                {
                    if (item && item->capacity >= elements && (grow || item->capacity - elements <= elements / 4) &&
                        (!best || item->capacity < (*best)->capacity))
                        best = &item;
                }
                Buffer hit;
                if (best) hit = std::move(*best);
                if (pressure) idle.swap(discarded);
                if (hit) return hit;
                if (grow)
                {
                    // Only undersized buffers remain. Retire one before allocating
                    // its replacement, without disturbing the small-image slots.
                    for (std::size_t i = 0; i < idle.size(); ++i)
                    {
                        if (idle[i] && idle[i]->capacity >= large)
                        {
                            discarded[i] = std::move(idle[i]);
                            break;
                        }
                    }
                }
                // Do not carry a full set of stale buffers into a resolution change.
                if (!pressure) trim(limit - std::min(limit, request), discarded);
                return {};
            }

            void giveBack(Buffer buffer)
            {
                const bool pressure = underPressure();
                Slots discarded;
                std::lock_guard lock(mutex);
                if (pressure)
                {
                    idle.swap(discarded);
                    return;
                }
                if (buffer->bytes() > limit) return;
                for (auto& slot : idle)
                {
                    slot.swap(buffer);
                    if (!buffer) break;
                }
                trim(limit, discarded);
            }
        };

        const std::shared_ptr<Cache>& cache(PyramidKind kind)
        {
            static const auto hct = std::make_shared<Cache>();
            static const auto sift = std::make_shared<Cache>();
            return kind == PyramidKind::Hct ? hct : sift;
        }

        std::size_t setLimit(PyramidKind kind, std::size_t bytes)
        {
            const auto& owner = cache(kind);
            Slots discarded;
            std::lock_guard lock(owner->mutex);
            owner->trim(bytes, discarded);
            return std::exchange(owner->limit, bytes);
        }

        std::size_t clear(PyramidKind kind)
        {
            const auto& owner = cache(kind);
            Slots discarded;
            std::lock_guard lock(owner->mutex);
            return owner->trim(0, discarded);
        }
    } // namespace

    PyramidWorkspace::PyramidWorkspace(std::size_t elements)
        : pixels(static_cast<float*>(::operator new[](detail::checkedProduct(elements, sizeof(float)), alignment))),
          capacity(elements)
    {
    }

    void PyramidWorkspace::AlignedDelete::operator()(float* p) const noexcept
    {
        ::operator delete[](p, alignment);
    }

    std::size_t PyramidWorkspace::bytes() const
    {
        return (capacity + scratch.capacity()) * sizeof(float);
    }

    std::shared_ptr<PyramidWorkspace> acquirePyramidWorkspace(PyramidKind kind, std::size_t elements)
    {
        if (elements < MiB / sizeof(float)) return std::make_shared<PyramidWorkspace>(elements);
        const auto& owner = cache(kind);
        auto buffer = owner->take(elements);
        if (!buffer) buffer = std::make_unique<PyramidWorkspace>(elements);
        return {buffer.release(), [owner](PyramidWorkspace* p) { owner->giveBack(Buffer(p)); }};
    }
} // namespace plamatch::detail

namespace plamatch
{
    std::size_t setHctWorkspaceCacheLimit(std::size_t bytes)
    {
        return detail::setLimit(detail::PyramidKind::Hct, bytes);
    }

    std::size_t clearHctWorkspaceCache()
    {
        return detail::clear(detail::PyramidKind::Hct);
    }

    std::size_t setSiftWorkspaceCacheLimit(std::size_t bytes)
    {
        return detail::setLimit(detail::PyramidKind::Sift, bytes);
    }

    std::size_t clearSiftWorkspaceCache()
    {
        return detail::clear(detail::PyramidKind::Sift);
    }
} // namespace plamatch
