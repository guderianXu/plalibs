#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

#include "codecs/decoder.h"
#include "parallel_rows.h"
#include "plamatch/image.h"

namespace plamatch
{
    namespace
    {
        using Paths = std::span<const std::filesystem::path>;

        struct FileScope
        {
            std::size_t previous;
            explicit FileScope(std::size_t count) : previous(std::exchange(detail::concurrentFiles, count)) {}
            ~FileScope() { detail::concurrentFiles = previous; }
        };

        void checkCancelled(const ImageBatchOptions& options)
        {
            if (options.cancellation.stop_requested()) throw std::runtime_error("PlaMatch operation cancelled");
        }

        template<class T, class Load, class Consume>
        void readBatch(Paths paths, const ImageBatchOptions& options, Load load, const Consume& consume)
        {
            checkCancelled(options);
            if (paths.empty()) return;
            const std::size_t hardware = std::max(1U, std::thread::hardware_concurrency());
            const auto workers = std::min({paths.size(), hardware, options.workers ? options.workers : 8});
            std::atomic<std::size_t> next{0};
            std::atomic<bool> failed{false};
            std::mutex errorMutex;
            std::exception_ptr error;
            auto errorIndex = paths.size();

            // Files have unequal costs. Claim one index at a time and keep both
            // the decoded image and its callback within this worker's budget.
            detail::parallelRows(workers, workers, [&](std::size_t, std::size_t, std::size_t)
            {
                T image;
                while (!failed.load() && !options.cancellation.stop_requested())
                {
                    const auto index = next.fetch_add(1);
                    if (index >= paths.size()) return;
                    try
                    {
                        {
                            const FileScope scope(workers);
                            image = load(paths[index], options.decode, std::move(image));
                        }
                        if (failed.load() || options.cancellation.stop_requested()) return;
                        consume(index, std::move(image));
                    }
                    catch (...)
                    {
                        failed.store(true);
                        std::lock_guard lock(errorMutex);
                        if (index < errorIndex)
                        {
                            errorIndex = index;
                            error = std::current_exception();
                        }
                        return;
                    }
                }
            });
            if (error) std::rethrow_exception(error);
            checkCancelled(options);
        }

        template<class T>
        std::vector<T> ordered(Paths paths, const ImageBatchOptions& options,
                               T (*load)(const std::filesystem::path&, const DecodeOptions&))
        {
            checkCancelled(options);
            std::vector<T> result(paths.size());
            const auto read = [load](const auto& path, const auto& decode, T&&) { return load(path, decode); };
            readBatch<T>(paths, options, read, [&](std::size_t i, T&& image) { result[i] = std::move(image); });
            return result;
        }
    } // namespace

    std::vector<Image> loadImages(Paths paths, const ImageBatchOptions& options)
    {
        return ordered(paths, options, loadImage);
    }

    std::vector<GrayImage> loadGrayImages(Paths paths, const ImageBatchOptions& options)
    {
        return ordered(paths, options, loadGrayImage);
    }

    void forEachGrayImage(Paths paths, const std::function<void(std::size_t, GrayImage&&)>& consume,
                          const ImageBatchOptions& options)
    {
        if (!consume) throw std::invalid_argument("missing grayscale image callback");
        // When a consumer does not take ownership, this worker can reuse
        // the float raster on the next sequential JPEG of the same size.
        readBatch<GrayImage>(paths, options, detail::readGrayFile, consume);
    }
} // namespace plamatch
