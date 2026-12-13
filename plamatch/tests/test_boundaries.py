"""Enforce the user-requested dependency boundary for the standalone library."""

from pathlib import Path
import re


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    prohibited = re.compile(
        r"opencv|(?:^|/)(?:png|jpeglib|tiffio|zlib|stb_image|cuda|cuda_runtime)(?:\.h|/)|"
        r"^(?:CL|OpenCL|Metal|vulkan)/|plamatrix/internal/",
        re.IGNORECASE,
    )
    checked = 0
    for directory in (root / "include", root / "src"):
        for path in directory.rglob("*"):
            if not path.is_file():
                continue
            assert path.suffix not in (".cu", ".cuh", ".cl", ".metal", ".comp"), path
            if path.suffix not in (".h", ".cpp"):
                continue
            source = path.read_text(encoding="utf-8")
            for header in re.findall(r'^\s*#\s*include\s*[<"]([^>"]+)', source, re.MULTILINE):
                assert not prohibited.search(header), f"forbidden dependency: {path}: {header}"
            checked += 1
    cmake = (root / "CMakeLists.txt").read_text(encoding="utf-8")
    assert not re.search(r"find_package\s*\(\s*(?:OpenCV|PNG|JPEG|TIFF|ZLIB|CUDAToolkit|OpenCL|Vulkan)", cmake, re.I)
    print(f"Dependency boundary passed: {checked} C++ source/header files")


if __name__ == "__main__":
    main()
