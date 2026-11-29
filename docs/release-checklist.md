# Oxadel Release Checklist

## Pre-Release Verification

- Update the version in `CMakeLists.txt`, `pyproject.toml`, `include/oxadel.h`, and `oxadel/__init__.py`, and add a dated entry to `CHANGELOG.md`.
- Confirm clean Release build and CTest (`oxadel_abi_matrix`, `oxadel_palette`, `oxadel_fuzz_parser`) on Linux x86-64, Linux ARM64, macOS Apple Silicon, and Windows.
- Confirm CMake install and `tests/cmake-consumer` build/run cleanly against `find_package(Oxadel 1.0 REQUIRED CONFIG)`.
- Confirm ASan + UBSan build passes all C++ tests with zero warnings/errors.
- Confirm full Python test suite (`pytest tests/oxadel/ -v`, including high-resolution monotonicity & bit-exact lossless tests) passes.
- Run `python3 scripts/bench_bd_rate.py --threads 0` and `python3 scripts/bench_bd_rate.py --standard --threads 0` to verify no RD or speed regressions.
- Confirm CodeQL and `ruff` / `mypy` report no unresolved issues.

## Publishing

- Tag the verified commit as `v<version>` and create a GitHub release.
- Verify CI builds and attaches the `Oxadel-SDK` CPack archives and Python `sdist`/`wheel` artifacts.
- Smoke-test `tests/wheel_smoke.py` in a clean environment against the built artifacts.
