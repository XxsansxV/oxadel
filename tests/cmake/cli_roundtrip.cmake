cmake_minimum_required(VERSION 3.16)

if(NOT DEFINED OXADEL_CLI)
    message(FATAL_ERROR "OXADEL_CLI must be set")
endif()

set(TMP_DIR "${CMAKE_CURRENT_BINARY_DIR}/oxadel_cli_test_tmp")
file(REMOVE_RECURSE "${TMP_DIR}")
file(MAKE_DIRECTORY "${TMP_DIR}")

# 1. Check --version
execute_process(
    COMMAND "${OXADEL_CLI}" --version
    RESULT_VARIABLE rc
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
)
if(NOT rc EQUAL 0 OR NOT out MATCHES "[0-9]+\\.[0-9]+\\.[0-9]+")
    message(FATAL_ERROR "--version failed (rc=${rc}): ${out} ${err}")
endif()

# 2. Generate test 64x48 P6 PPM and P7 PAM images
set(PPM_IN "${TMP_DIR}/sample.ppm")
set(OXD_LOSSLESS "${TMP_DIR}/sample_ll.oxd")
set(PPM_OUT_LL "${TMP_DIR}/sample_ll_dec.ppm")
set(OXD_XYB "${TMP_DIR}/sample_xyb.oxd")
set(PPM_OUT_XYB "${TMP_DIR}/sample_xyb_dec.ppm")
set(PPM_OUT_ROI "${TMP_DIR}/sample_roi_dec.ppm")

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_FOUND)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -c
            "import sys; w,h=64,48; open(sys.argv[1],'wb').write(f'P6\\n{w} {h}\\n255\\n'.encode()+bytes((x*4+y*3)%256 for y in range(h) for x in range(w) for c in (0,1,2))); open(sys.argv[2],'wb').write(f'P7\\nWIDTH {w}\\nHEIGHT {h}\\nDEPTH 4\\nMAXVAL 255\\nTUPLTYPE RGB_ALPHA\\nENDHDR\\n'.encode()+bytes((x*3+y*5+c*40)%256 for y in range(h) for x in range(w) for c in range(4))); open(sys.argv[3],'wb').write(f'P6\\n{w} {h}\\n65535\\n'.encode()+b''.join(((x*900+y*700+c*4000)&65535).to_bytes(2,'big') for y in range(h) for x in range(w) for c in (0,1,2)))"
            "${PPM_IN}" "${TMP_DIR}/sample.pam" "${TMP_DIR}/sample16.ppm"
        RESULT_VARIABLE py_rc
    )
    if(NOT py_rc EQUAL 0)
        message(FATAL_ERROR "Failed to generate test PPM/PAM")
    endif()
else()
    # Fallback: write valid 8x8 ASCII-safe raw bytes
    set(BYTES "")
    foreach(i RANGE 1 192)
        string(APPEND BYTES "A")
    endforeach()
    file(WRITE "${PPM_IN}" "P6\n8 8\n255\n${BYTES}")
endif()

# 3. Lossless encode -> inspect -> decode -> exact file compare
execute_process(
    COMMAND "${OXADEL_CLI}" encode "${PPM_IN}" "${OXD_LOSSLESS}" --lossless --threads 2
    RESULT_VARIABLE rc
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
)
if(NOT rc EQUAL 0)
    message(FATAL_ERROR "encode --lossless failed: ${out} ${err}")
endif()

execute_process(
    COMMAND "${OXADEL_CLI}" inspect "${OXD_LOSSLESS}"
    RESULT_VARIABLE rc
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
)
if(NOT rc EQUAL 0 OR NOT out MATCHES "lossless")
    message(FATAL_ERROR "inspect failed: ${out} ${err}")
endif()

execute_process(
    COMMAND "${OXADEL_CLI}" decode "${OXD_LOSSLESS}" "${PPM_OUT_LL}" --threads 2
    RESULT_VARIABLE rc
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
)
if(NOT rc EQUAL 0)
    message(FATAL_ERROR "decode lossless failed: ${out} ${err}")
endif()

file(SHA256 "${PPM_IN}" HASH_IN)
file(SHA256 "${PPM_OUT_LL}" HASH_OUT)
if(NOT HASH_IN STREQUAL HASH_OUT)
    message(FATAL_ERROR "Lossless PPM roundtrip mismatch: ${HASH_IN} vs ${HASH_OUT}")
endif()

# 4. XYB lossy encode + inspect + progressive layer + ROI decode
execute_process(
    COMMAND "${OXADEL_CLI}" encode "${PPM_IN}" "${OXD_XYB}" -q 85 --xyb
    RESULT_VARIABLE rc
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
)
if(NOT rc EQUAL 0)
    message(FATAL_ERROR "encode --xyb failed: ${out} ${err}")
endif()

execute_process(
    COMMAND "${OXADEL_CLI}" inspect "${OXD_XYB}"
    RESULT_VARIABLE rc
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
)
if(NOT rc EQUAL 0 OR NOT out MATCHES "xyb")
    message(FATAL_ERROR "inspect XYB failed: ${out} ${err}")
endif()

execute_process(
    COMMAND "${OXADEL_CLI}" decode "${OXD_XYB}" "${PPM_OUT_XYB}" --layer 1
    RESULT_VARIABLE rc
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
)
if(NOT rc EQUAL 0)
    message(FATAL_ERROR "decode --layer 1 failed: ${out} ${err}")
endif()

execute_process(
    COMMAND "${OXADEL_CLI}" decode "${OXD_LOSSLESS}" "${PPM_OUT_ROI}" --roi 4 4 8 8
    RESULT_VARIABLE rc
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
)
if(NOT rc EQUAL 0)
    message(FATAL_ERROR "decode --roi failed: ${out} ${err}")
endif()

# 5. PAM RGBA lossless roundtrip if generated
if(EXISTS "${TMP_DIR}/sample.pam")
    execute_process(
        COMMAND "${OXADEL_CLI}" encode "${TMP_DIR}/sample.pam" "${TMP_DIR}/sample_pam.oxd" --lossless --anti-rot
        RESULT_VARIABLE rc
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
    )
    if(NOT rc EQUAL 0)
        message(FATAL_ERROR "PAM encode failed: ${out} ${err}")
    endif()
    execute_process(
        COMMAND "${OXADEL_CLI}" decode "${TMP_DIR}/sample_pam.oxd" "${TMP_DIR}/sample_pam_dec.pam"
        RESULT_VARIABLE rc
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
    )
    if(NOT rc EQUAL 0)
        message(FATAL_ERROR "PAM decode failed: ${out} ${err}")
    endif()
    file(SHA256 "${TMP_DIR}/sample.pam" PAM_HASH_IN)
    file(SHA256 "${TMP_DIR}/sample_pam_dec.pam" PAM_HASH_OUT)
    if(NOT PAM_HASH_IN STREQUAL PAM_HASH_OUT)
        message(FATAL_ERROR "Lossless PAM roundtrip mismatch: ${PAM_HASH_IN} vs ${PAM_HASH_OUT}")
    endif()
endif()

# 6. 16-bit PPM lossless roundtrip (tests BE<->LE byte swap)
if(EXISTS "${TMP_DIR}/sample16.ppm")
    execute_process(
        COMMAND "${OXADEL_CLI}" encode "${TMP_DIR}/sample16.ppm" "${TMP_DIR}/sample16.oxd" --lossless
        RESULT_VARIABLE rc
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
    )
    if(NOT rc EQUAL 0)
        message(FATAL_ERROR "16-bit PPM encode failed: ${out} ${err}")
    endif()
    execute_process(
        COMMAND "${OXADEL_CLI}" decode "${TMP_DIR}/sample16.oxd" "${TMP_DIR}/sample16_dec.ppm"
        RESULT_VARIABLE rc
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
    )
    if(NOT rc EQUAL 0)
        message(FATAL_ERROR "16-bit PPM decode failed: ${out} ${err}")
    endif()
    file(SHA256 "${TMP_DIR}/sample16.ppm" PPM16_HASH_IN)
    file(SHA256 "${TMP_DIR}/sample16_dec.ppm" PPM16_HASH_OUT)
    if(NOT PPM16_HASH_IN STREQUAL PPM16_HASH_OUT)
        message(FATAL_ERROR "Lossless 16-bit PPM roundtrip mismatch: ${PPM16_HASH_IN} vs ${PPM16_HASH_OUT}")
    endif()
endif()

file(REMOVE_RECURSE "${TMP_DIR}")
message(STATUS "oxadel-cli roundtrip test PASSED")
