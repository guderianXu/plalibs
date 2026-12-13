# PlaSFM

PlaSFM reconstructs sparse structure from verified image matches or prebuilt
tracks. It uses PlaCamera for camera geometry, PlaCoordinate for coordinate
types, PlaMatrix for numerical operations, and PlaBundle for bundle adjustment.

## Reproduce the CPU stack

The source revisions in [cpu-stack.lock](cpu-stack.lock) are tested together
in the [CPU stack workflow](.github/workflows/cpu-stack.yml). The build
requires CMake 3.25 or newer, a C++20 compiler, OpenMP, Ninja, tinyxml2,
and Google Test. On Ubuntu 24.04, install `libtinyxml2-dev`, `libgtest-dev`,
and `ninja-build`.

```sh
bash scripts/fetch-cpu-stack.sh pla-sources
cmake -S . -B build/cpu -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DPLASFM_PLA_ROOT="$PWD/pla-sources" \
  -DPLASFM_INSTALL=ON -DPLASFM_BUILD_TESTS=ON \
  -DPLACOORDINATE_BUILD_TESTS=ON -DPLACAMERA_BUILD_TESTS=ON \
  -DPLABUNDLE_BUILD_TESTS=ON \
  -DPLAMATRIX_WITH_CUDA=OFF -DPLAMATRIX_WITH_OPENCL=OFF -DPLAMATRIX_WITH_VULKAN=OFF
cmake --build build/cpu --parallel 2
ctest --test-dir build/cpu --output-on-failure
cmake --install build/cpu --prefix "$PWD/build/install"

cmake -S tests/consumer -B build/consumer -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD/build/install"
cmake --build build/consumer
ctest --test-dir build/consumer --output-on-failure
```

Applications link `plasfm::plasfm` after `find_package(plasfm CONFIG REQUIRED)`.
A reconstruction that publishes usable geometry before completion returns
`Status::PartialSuccess`. Check `CameraResult::registered` and diagnostics
alongside the points and components. `Result::succeeded()` indicates a complete
reconstruction.

See the [capability matrix](docs/capability-matrix.md) for the current scope
and model constraints.
