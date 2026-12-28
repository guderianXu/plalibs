#include <algorithm>
#include <functional>
#include <optional>
#include <semaphore>
#include <thread>

#include "jpeg.h"

namespace plamatch::detail::jpeg
{
    namespace
    {
        // One producer and one consumer. The producer prepares shared
        // storage only after the previous operation has completed.
        class ScanWorker
        {
            std::binary_semaphore _ready{0}, _idle{1};
            bool _stop = false;
            std::jthread _worker;

        public:
            template<class F>
            explicit ScanWorker(F run) : _worker([this, run]
            {
                for (;;)
                {
                    _ready.acquire();
                    if (_stop) return;
                    run();
                    _idle.release();
                }
            }) {}

            ~ScanWorker()
            {
                _idle.acquire();
                _stop = true;
                _ready.release();
                _worker.join();
            }

            template<class F>
            void submit(F prepare)
            {
                // Once acquired, only the consumer releases the slot.
                static_assert(noexcept(prepare()));
                _idle.acquire();
                prepare();
                _ready.release();
            }

            void wait()
            {
                _idle.acquire();
                _idle.release();
            }
        };

        // Decode the next group of blocks while a worker performs the IDCT
        // on the previous group. No two blocks share output samples.
        class ReconstructionQueue
        {
            struct Work
            {
                Component& plane;
                std::size_t x, y;
                Block coefficients{};
                Work(Component& c, std::size_t bx, std::size_t by) : plane(c), x(bx), y(by) {}
                void run() { plane.reconstruct(x, y, coefficients); }
            };

            static constexpr std::size_t capacity = 2048;
            std::vector<Work> _pending, _active;
            std::size_t _stripBlocks, _blocks = 0, _row = 0, _outputRow = 0;
            std::function<void(std::size_t)> _render;
            // On exceptional exit join the IDCT producer before the renderer.
            std::optional<ScanWorker> _color;
            ScanWorker _idct{[this] { process(_active); }};

            void process(std::vector<Work>& batch)
            {
                for (auto& work : batch)
                {
                    work.run();
                    if (_stripBlocks && ++_blocks == _stripBlocks)
                    {
                        if (_row)
                        {
                            // Render row k while reconstructing k+2. Before IDCT
                            // can reuse k-1, the next submit waits for that render.
                            if (_color) _color->submit([this]() noexcept { _outputRow = _row - 1; });
                            else _render(_row - 1);
                        }
                        ++_row;
                        _blocks = 0;
                    }
                }
            }

        public:
            static constexpr std::size_t bytes = 2 * capacity * sizeof(Work);
            static_assert(bytes <= 3 * parallelPixels);

            ReconstructionQueue(std::size_t blocksPerStrip, bool parallelColor,
                                std::function<void(std::size_t)> render)
                : _stripBlocks(blocksPerStrip), _render(std::move(render))
            {
                _pending.reserve(capacity);
                _active.reserve(capacity);
                if (_stripBlocks && parallelColor)
                    _color.emplace([this] { _render(_outputRow); });
            }

            Block& next(Component& plane, std::size_t x, std::size_t y)
            {
                if (_pending.size() == capacity)
                {
                    _idct.submit([this]() noexcept
                    {
                        _active.clear();
                        _active.swap(_pending);
                    });
                }
                return _pending.emplace_back(plane, x, y).coefficients;
            }

            void finish()
            {
                if (_stripBlocks)
                {
                    // The caller must not overwrite a row still being read by
                    // the worker. No more work can be submitted after finish.
                    _idct.wait();
                }
                process(_pending);
            }
        };
    } // namespace

    void Decoder::scan(std::span<const std::uint8_t> payload)
    {
        if (!_frameReady)
        {
            throw std::runtime_error("JPEG scan precedes frame");
        }
        Bytes bytes(payload);
        const auto count = bytes.byte();
        if (count == 0 || count > _components.size())
        {
            throw std::runtime_error("invalid JPEG scan component count");
        }
        std::vector<std::size_t> selected;
        unsigned blocks_per_mcu = 0;
        for (unsigned i = 0; i < count; ++i)
        {
            const auto id = bytes.byte(), tables = bytes.byte();
            const auto found =
                std::find_if(_components.begin(), _components.end(), [id](const Component& c) { return c.id == id; });
            if (found == _components.end() ||
                std::find(selected.begin(), selected.end(), static_cast<std::size_t>(found - _components.begin())) !=
                    selected.end())
            {
                throw std::runtime_error("unknown or duplicate JPEG scan component");
            }
            found->dc = tables >> 4;
            found->ac = tables & 15;
            found->predictor = 0;
            if (found->dc > 3 || found->ac > 3 || !_quantReady[found->quant])
            {
                throw std::runtime_error("invalid/missing JPEG scan table");
            }
            if (found->quantCaptured && found->quantValues != _quant[found->quant])
            {
                throw std::runtime_error("JPEG quantizer changed within a component");
            }
            found->quantValues = _quant[found->quant];
            found->quantCaptured = true;
            selected.push_back(static_cast<std::size_t>(found - _components.begin()));
            blocks_per_mcu += found->h * found->v;
        }
        if (count > 1 && blocks_per_mcu > 10)
        {
            throw std::runtime_error("JPEG MCU has too many blocks");
        }
        const unsigned start = bytes.byte(), end = bytes.byte(), approximation = bytes.byte();
        const unsigned high = approximation >> 4, low = approximation & 15;
        if (bytes.remaining() || start > end || end > 63 || high > 13 || low > 13 ||
            (!_progressive && (start != 0 || end != 63 || high || low)) ||
            (_progressive && ((start == 0 && end != 0) || (start != 0 && count != 1) || (high && high != low + 1))))
        {
            throw std::runtime_error("invalid JPEG spectral selection/approximation");
        }
        for (const auto index : selected)
        {
            auto& component = _components[index];
            for (unsigned k = start; k <= end; ++k)
            {
                if ((high == 0 && component.progression[k] != -1) ||
                    (high && component.progression[k] != static_cast<int>(high)))
                {
                    throw std::runtime_error("invalid JPEG progressive scan order");
                }
                component.progression[k] = static_cast<int>(low);
            }
        }
        auto& first = _components[selected.front()];
        const auto cols = count == 1 ? first.actualCols : _mcuCols;
        const auto rows = count == 1 ? first.actualRows : _mcuRows;
        if (!_progressive && !_scanned) prepareSamples(count == 3, _workers > 1 ? ReconstructionQueue::bytes : 0);
        std::optional<ReconstructionQueue> queue;
        // Only split conversion from IDCT if the per-file thread budget
        // permits it and MCU rows are long enough to amortize each handoff.
        if (!_progressive && _workers > 1)
            queue.emplace(_strips ? cols * blocks_per_mcu : 0, _workers >= 3 && cols >= 64,
                          [this](std::size_t i) { renderStrip(i); });
        Entropy entropy(_stream);
        unsigned eob_run = 0, restart_number = 0;
        for (std::size_t mcu = 0; mcu < rows * cols; ++mcu)
        {
            const auto group = mcu / cols, column = mcu % cols;
            const auto stored = _strips ? group % stripRows : group;
            if (_restart && mcu && mcu % _restart == 0)
            {
                if (eob_run)
                {
                    throw std::runtime_error("JPEG EOB run crosses restart");
                }
                entropy.align();
                if (_stream.byte() != 255)
                {
                    throw std::runtime_error("JPEG restart marker missing");
                }
                unsigned marker;
                do
                {
                    marker = _stream.byte();
                } while (marker == 255);
                if (marker != 208 + (restart_number++ % 8))
                {
                    throw std::runtime_error("JPEG restart sequence mismatch");
                }
                for (auto& component : _components)
                {
                    component.predictor = 0;
                }
            }
            for (const auto index : selected)
            {
                auto& component = _components[index];
                const auto vertical = count == 1 ? 1U : component.v;
                const auto horizontal = count == 1 ? 1U : component.h;
                for (unsigned y = 0; y < vertical; ++y)
                {
                    for (unsigned x = 0; x < horizontal; ++x)
                    {
                        const auto row = stored * vertical + y, col = column * horizontal + x;
                        if (_progressive)
                        {
                            auto& data = component.coefficients[row * component.cols + col];
                            block(entropy, component, data, start, end, high, low, eob_run);
                        }
                        else if (queue)
                        {
                            block(entropy, component, queue->next(component, col, row), 0, 63, 0, 0, eob_run);
                        }
                        else
                        {
                            Block data{};
                            block(entropy, component, data, 0, 63, 0, 0, eob_run);
                            component.reconstruct(col, row, data);
                        }
                    }
                }
            }
            // For vertical chroma upsampling the last output line needs
            // the first sample of the following MCU row.
            if (_strips && !queue && group && column + 1 == cols) renderStrip(group - 1);
        }
        if (eob_run)
        {
            throw std::runtime_error("JPEG EOB run exceeds scan");
        }
        entropy.align();
        if (queue) queue->finish();
        if (_strips) renderStrip(rows - 1);
    }
} // namespace plamatch::detail::jpeg
