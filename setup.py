"""Build script that compiles and bundles native liboxadel into Python wheels."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class CMakeExtension(Extension):
    def __init__(self, name: str) -> None:
        super().__init__(name, sources=[])


class CMakeBuildExt(build_ext):
    def run(self) -> None:
        if os.environ.get("OXADEL_SKIP_CMAKE", "").strip().lower() in ("1", "true", "yes"):
            return
        for ext in self.extensions:
            self._build_cmake(ext)

    def _build_cmake(self, ext: Extension) -> None:
        root_dir = Path(__file__).resolve().parent
        build_temp = Path(self.build_temp).resolve() / "oxadel_cmake"
        build_temp.mkdir(parents=True, exist_ok=True)

        cmake = shutil.which("cmake")
        if not cmake:
            raise RuntimeError(
                "CMake is required to build native liboxadel. "
                "Install cmake (or set OXADEL_SKIP_CMAKE=1 if liboxadel is pre-installed)."
            )

        cfg = "Debug" if self.debug else "Release"
        cmake_args = [
            cmake,
            "-S",
            str(root_dir),
            "-B",
            str(build_temp),
            f"-DCMAKE_BUILD_TYPE={cfg}",
            "-DBUILD_SHARED_LIBS=ON",
            "-DOXADEL_BUILD_TESTS=OFF",
            "-DOXADEL_BUILD_CLI=OFF",
        ]
        subprocess.check_call(cmake_args)

        build_args = [cmake, "--build", str(build_temp), "--target", "oxadel", "--parallel"]
        if platform.system() == "Windows":
            build_args += ["--config", cfg]
        subprocess.check_call(build_args)

        system = platform.system()
        if system == "Darwin":
            candidates = ["liboxadel.dylib", "liboxadel.1.dylib"]
        elif system == "Windows":
            candidates = ["oxadel.dll", "liboxadel.dll"]
        else:
            candidates = ["liboxadel.so", "liboxadel.so.1"]

        found: Path | None = None
        for search_dir in (build_temp, build_temp / cfg, build_temp / "Release", build_temp / "Debug"):
            for name in candidates:
                cand = search_dir / name
                if cand.exists():
                    found = cand.resolve()
                    break
            if found:
                break

        if not found:
            raise RuntimeError(f"Built liboxadel shared library not found in {build_temp}")

        # Destination inside the built oxadel/ package directory
        ext_fullpath = Path(self.get_ext_fullpath(ext.name)).resolve()
        dest_dir = ext_fullpath.parent
        dest_dir.mkdir(parents=True, exist_ok=True)

        if system == "Darwin":
            dest_name = "liboxadel.dylib"
        elif system == "Windows":
            dest_name = "oxadel.dll"
        else:
            dest_name = "liboxadel.so"

        shutil.copy2(found, dest_dir / dest_name)

        if self.inplace:
            inplace_dir = root_dir / "oxadel"
            shutil.copy2(found, inplace_dir / dest_name)


cmdclass: dict[str, type] = {"build_ext": CMakeBuildExt}

try:
    try:
        from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
    except ImportError:
        from wheel.bdist_wheel import bdist_wheel as _bdist_wheel

    class OxadelBdistWheel(_bdist_wheel):
        """liboxadel is loaded via ctypes (no Python C API ABI), so wheels are py3-none-<platform>."""

        def get_tag(self) -> tuple[str, str, str]:
            _, _, plat = super().get_tag()
            return ("py3", "none", plat)

    cmdclass["bdist_wheel"] = OxadelBdistWheel
except ImportError:
    pass


setup(
    ext_modules=[CMakeExtension("oxadel._oxadel_native")],
    cmdclass=cmdclass,
)
