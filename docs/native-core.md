# Oxadel Native C++ Core & C ABI (`OXADEL::oxadel`)

Oxadel is a standalone C++17 native library with a stable C ABI (`include/oxadel.h`), **zero external library dependencies**, and no Python runtime dependencies.

## Public C ABI (`include/oxadel.h`)

`include/oxadel.h` exposes a memory-only C ABI using fixed-width integers, explicit `struct_size` validation, and structured `oxadel_status` return values. No C++ exception escapes across the ABI boundary (worker-thread exceptions are marshaled via `std::exception_ptr`).

```c
#include "oxadel.h"

oxadel_encode_options opt;
oxadel_encode_options_init(&opt);
opt.quality = 80;
opt.threads = 0; /* auto */

uint8_t* out_data = NULL;
size_t out_size = 0;
oxadel_status st = oxadel_encode(&view, &opt, &out_data, &out_size);
if (st.code == OXADEL_STATUS_OK) {
    /* consume out_data[0..out_size) */
    oxadel_free_buffer(out_data);
}
```

Output buffers allocated by `oxadel_encode` and `oxadel_decode` must be freed with `oxadel_free_buffer()` and `oxadel_free_image()`, respectively.

## Building & Installing with CMake

```bash
cmake -S . -B build -DBUILD_SHARED_LIBS=ON -DOXADEL_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
cmake --install build --prefix /your/install/prefix
```

Consumers can link against the installed package via CMake:

```cmake
find_package(Oxadel 1.0 REQUIRED CONFIG)
target_link_libraries(my_app PRIVATE OXADEL::oxadel)
```

See [tests/cmake-consumer/](../tests/cmake-consumer/) for a minimal working consumer project.

## SIMD, ARM64 & Cross-Architecture Determinism

- **AArch64 (`__aarch64__` / `_M_ARM64`):** Baseline NEON kernels are automatically enabled for color conversion (`src/oxadel_color.cpp`), CDF 9/7 wavelet lifting (`src/oxadel_wavelet.cpp`), multithreaded RGB EPF (`src/oxadel_core.cpp`), and Anti-Rot `GF(2^8)` (`src/oxadel_anti_rot.cpp`).
- **x86-64 (`__SSE2__` / `_M_X64`):** Baseline SSE2 kernel for multithreaded RGB EPF (`src/oxadel_core.cpp`), runtime-dispatched SSE4.2 hardware CRC-32C (`src/oxadel_crc.cpp`), and runtime-dispatched AVX2 kernels (`src/oxadel_simd_avx2.cpp`, compiled exclusively with `-mavx2 -ffp-contract=off` / `/arch:AVX2` and guarded by CPUID leaf 1 OSXSAVE + XGETBV XCR0 + leaf 7 AVX2) for CDF 9/7 lifting, YCoCg-R, fused RGB↔YCbCr 4:2:0, RGB EPF, and Anti-Rot `GF(2^8)`. Baseline object files emit zero VEX/AVX2 instructions so binaries run safely on pre-AVX2 x86-64 CPUs.
- **Hardware CRC-32C:** `src/oxadel_crc.cpp` compiles with `-march=armv8-a+crc` on Linux AArch64 and probes hardware support at runtime (`getauxval(AT_HWCAP)` on Linux, `IsProcessorFeaturePresent` on Windows ARM64, always-on on Apple Silicon; CPUID on x86-64) with a table-driven scalar fallback.
- **Float determinism:** `src/oxadel_wavelet.cpp` and `src/oxadel_simd_avx2.cpp` compile with `-ffp-contract=off` (zero FMA emission) and are regression-tested by `oxadel_simd_parity` and `oxadel_conformance` for bit-exact AVX2 ↔ scalar ↔ ARM64 parity.
