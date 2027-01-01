# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False, nonecheck=False
# ---------------------------------------------------------------------------
# ImageSearchTool · 图库检索管理器 — PNG 反滤波原生核心 + C 层开环剖析器（Cython）
# Copyright (C) 2026 zccored
# ---------------------------------------------------------------------------
from libc.stdint cimport uint32_t, uint64_t, uintptr_t
from libc.stdlib cimport malloc, free
from libc.string cimport memcpy
import numpy as np

cdef extern from "png_filter_simd.h":
    int pf_unfilter(const unsigned char* src, unsigned char* out,
                    int width, int height, int channels) noexcept nogil
    int pf_cpu_features() noexcept nogil
    int pf_bind_libdeflate(const Py_UNICODE* dll_path) noexcept nogil
    uintptr_t pf_ldf_alloc_decompressor() noexcept nogil
    void pf_ldf_free_decompressor(uintptr_t decomp) noexcept nogil
    int pf_inflate_and_unfilter(uintptr_t decomp,
                                const unsigned char* idat, size_t idat_len,
                                unsigned char* scratch, size_t expect,
                                unsigned char* out,
                                int width, int height, int channels,
                                size_t* actual_out) noexcept nogil
    void pf_prof_set_enabled(int enabled) noexcept nogil
    int pf_prof_get_enabled() noexcept nogil
    void pf_prof_reset() noexcept nogil
    uint64_t pf_qpc_now() noexcept nogil
    uint64_t pf_qpc_freq() noexcept nogil
    void pf_prof_record(int stage_id, uint64_t ticks,
                        uint64_t bytes_in, uint64_t bytes_out) noexcept nogil
    int pf_prof_get_stage_meta(int stage_id, uint64_t* calls, uint64_t* ticks,
                               uint64_t* bytes_in, uint64_t* bytes_out,
                               uint64_t* sample_n) noexcept nogil
    uint32_t pf_prof_copy_samples_ns(int stage_id, uint64_t* dst,
                                     uint32_t max_n) noexcept nogil

cdef extern from *:
    """
    #if defined(_WIN32)
    #include <windows.h>
    #endif
    static int pf_bind_libdeflate_utf8(const char* path_utf8) {
    #if defined(_WIN32)
        wchar_t wbuf[1024];
        int n = MultiByteToWideChar(CP_UTF8, 0, path_utf8, -1, wbuf, 1024);
        if (n <= 0) return -1;
        return pf_bind_libdeflate(wbuf);
    #else
        (void)path_utf8;
        return -1;
    #endif
    }
    """
    int pf_bind_libdeflate_utf8(const char* path_utf8) noexcept nogil


STAGE_NAMES = (
    "FILE_READ",
    "MD5",
    "PNG_PARSE",
    "PNG_INFLATE",
    "UNFILTER_NONE",
    "UNFILTER_SUB",
    "UNFILTER_UP",
    "UNFILTER_AVG",
    "UNFILTER_PAETH",
    "RGBA_TO_RGB",
    "PNG_BYPASS_GLUE",
    "PNG_CV2_FALLBACK",
    "JPEG_DECODE",
    "OTHER_DECODE",
    "PRE_DOWNSCALE",
    "CVTCOLOR",
    "COARSE_PRE_RESIZE",
    "COARSE_GAUSSIAN_BLUR",
    "COARSE_OTSU_HU_FP",
    "WORKER_TOTAL",
    "COARSE_COMMIT",
    "GPU_PREP",
    "GPU_FORWARD",
    "DISK_SAVE",
    "MAIN_WAIT_QUEUE",
    "JPEG_PROBE",
    "JPEG_IMDECODE",
    "JPEG_BGR_TO_RGB",
    "JPEG_PIL_FALLBACK",
)

STAGE_COUNT = 29
MAX_SAMPLES = 65536


cdef inline unsigned char _paeth(int a, int b, int c) noexcept nogil:
    cdef int p = a + b - c
    cdef int pa = p - a
    if pa < 0:
        pa = -pa
    cdef int pb = p - b
    if pb < 0:
        pb = -pb
    cdef int pc = p - c
    if pc < 0:
        pc = -pc
    if pa <= pb and pa <= pc:
        return <unsigned char>a
    if pb <= pc:
        return <unsigned char>b
    return <unsigned char>c


cdef int _unfilter_rgba(const unsigned char* src, unsigned char* out,
                        int width, int height) noexcept nogil:
    cdef int wb = width * 4
    cdef unsigned char* prev = <unsigned char*>malloc(wb)
    cdef unsigned char* cur = <unsigned char*>malloc(wb)
    cdef const unsigned char* p = src
    cdef unsigned char* tmp
    cdef unsigned char ft
    cdef int y, i
    if prev == NULL or cur == NULL:
        if prev != NULL:
            free(prev)
        if cur != NULL:
            free(cur)
        return -1
    for i in range(wb):
        prev[i] = 0
    for y in range(height):
        ft = p[0]
        p += 1
        if ft == 0:
            memcpy(cur, p, wb)
        elif ft == 2:
            for i in range(wb):
                cur[i] = <unsigned char>(p[i] + prev[i])
        elif ft == 1:
            for i in range(4):
                cur[i] = p[i]
            for i in range(4, wb):
                cur[i] = <unsigned char>(p[i] + cur[i - 4])
        elif ft == 3:
            for i in range(4):
                cur[i] = <unsigned char>(p[i] + (prev[i] >> 1))
            for i in range(4, wb):
                cur[i] = <unsigned char>(p[i] + ((cur[i - 4] + prev[i]) >> 1))
        elif ft == 4:
            for i in range(4):
                cur[i] = <unsigned char>(p[i] + _paeth(0, prev[i], 0))
            for i in range(4, wb):
                cur[i] = <unsigned char>(p[i] + _paeth(cur[i - 4], prev[i], prev[i - 4]))
        else:
            free(prev)
            free(cur)
            return -2
        p += wb
        for i in range(width):
            out[0] = cur[0 + i * 4]
            out[1] = cur[1 + i * 4]
            out[2] = cur[2 + i * 4]
            out += 3
        tmp = prev
        prev = cur
        cur = tmp
    free(prev)
    free(cur)
    return 0


cdef int _unfilter_rgb(const unsigned char* src, unsigned char* out,
                       int width, int height) noexcept nogil:
    cdef int wb = width * 3
    cdef unsigned char* prev = <unsigned char*>malloc(wb)
    cdef unsigned char* cur = <unsigned char*>malloc(wb)
    cdef const unsigned char* p = src
    cdef unsigned char* tmp
    cdef unsigned char ft
    cdef int y, i
    if prev == NULL or cur == NULL:
        if prev != NULL:
            free(prev)
        if cur != NULL:
            free(cur)
        return -1
    for i in range(wb):
        prev[i] = 0
    for y in range(height):
        ft = p[0]
        p += 1
        if ft == 0:
            memcpy(cur, p, wb)
        elif ft == 2:
            for i in range(wb):
                cur[i] = <unsigned char>(p[i] + prev[i])
        elif ft == 1:
            for i in range(3):
                cur[i] = p[i]
            for i in range(3, wb):
                cur[i] = <unsigned char>(p[i] + cur[i - 3])
        elif ft == 3:
            for i in range(3):
                cur[i] = <unsigned char>(p[i] + (prev[i] >> 1))
            for i in range(3, wb):
                cur[i] = <unsigned char>(p[i] + ((cur[i - 3] + prev[i]) >> 1))
        elif ft == 4:
            for i in range(3):
                cur[i] = <unsigned char>(p[i] + _paeth(0, prev[i], 0))
            for i in range(3, wb):
                cur[i] = <unsigned char>(p[i] + _paeth(cur[i - 3], prev[i], prev[i - 3]))
        else:
            free(prev)
            free(cur)
            return -2
        p += wb
        memcpy(out, cur, wb)
        out += wb
        tmp = prev
        prev = cur
        cur = tmp
    free(prev)
    free(cur)
    return 0


def unfilter_to_rgb(const unsigned char[::1] src, unsigned char[:, :, ::1] out):
    cdef int height = out.shape[0]
    cdef int width = out.shape[1]
    cdef int channels = (src.shape[0] // height - 1) // width if height > 0 else 0
    cdef int rc
    if height <= 0 or width <= 0 or out.shape[2] != 3:
        return -3
    if channels not in (3, 4):
        return -3
    if src.shape[0] != height * (width * channels + 1):
        return -3
    with nogil:
        rc = pf_unfilter(&src[0], &out[0, 0, 0], width, height, channels)
    return rc


def unfilter_to_rgb_scalar(const unsigned char[::1] src, unsigned char[:, :, ::1] out):
    cdef int height = out.shape[0]
    cdef int width = out.shape[1]
    cdef int channels = (src.shape[0] // height - 1) // width if height > 0 else 0
    cdef int rc
    if height <= 0 or width <= 0 or out.shape[2] != 3:
        return -3
    if channels not in (3, 4):
        return -3
    if src.shape[0] != height * (width * channels + 1):
        return -3
    if channels == 4:
        with nogil:
            rc = _unfilter_rgba(&src[0], &out[0, 0, 0], width, height)
        return rc
    if channels == 3:
        with nogil:
            rc = _unfilter_rgb(&src[0], &out[0, 0, 0], width, height)
        return rc
    return -3


def bind_libdeflate(str dll_path):
    cdef bytes b = dll_path.encode("utf-8")
    cdef const char* cp = b
    cdef int rc
    with nogil:
        rc = pf_bind_libdeflate_utf8(cp)
    return rc


def ldf_alloc_decompressor():
    cdef uintptr_t h
    with nogil:
        h = pf_ldf_alloc_decompressor()
    return h


def ldf_free_decompressor(uintptr_t decomp):
    with nogil:
        pf_ldf_free_decompressor(decomp)


def inflate_and_unfilter_rgb(uintptr_t decomp,
                             const unsigned char[::1] idat,
                             unsigned char[::1] scratch,
                             unsigned char[:, :, ::1] out,
                             int channels):
    cdef int height = out.shape[0]
    cdef int width = out.shape[1]
    cdef size_t expect = <size_t>height * (<size_t>width * <size_t>channels + 1)
    cdef size_t ao = 0
    cdef size_t idat_len = <size_t>idat.shape[0]
    cdef int rc
    if height <= 0 or width <= 0 or out.shape[2] != 3 or channels not in (3, 4):
        return (-3, 0)
    if <size_t>scratch.shape[0] < expect or idat_len == 0:
        return (-3, 0)
    with nogil:
        rc = pf_inflate_and_unfilter(decomp, &idat[0], idat_len, &scratch[0],
                                     expect, &out[0, 0, 0], width, height,
                                     channels, &ao)
    return (rc, int(ao))


def prof_set_enabled(int enabled):
    pf_prof_set_enabled(enabled)


def prof_get_enabled():
    return pf_prof_get_enabled()


def prof_reset():
    pf_prof_reset()


def prof_now():
    return pf_qpc_now()


def prof_freq():
    return pf_qpc_freq()


def prof_record(int stage_id, uint64_t ticks, uint64_t bytes_in=0, uint64_t bytes_out=0):
    pf_prof_record(stage_id, ticks, bytes_in, bytes_out)


def prof_snapshot():
    cdef uint64_t freq = pf_qpc_freq()
    cdef uint64_t calls = 0, ticks = 0, bin_ = 0, bout = 0, sn = 0
    cdef uint32_t copied = 0
    cdef int sid
    cdef double total_s
    cdef uint64_t[::1] buf_view
    buf = np.empty(MAX_SAMPLES, dtype=np.uint64)
    buf_view = buf
    stages = {}
    for sid in range(STAGE_COUNT):
        pf_prof_get_stage_meta(sid, &calls, &ticks, &bin_, &bout, &sn)
        total_s = (<double>ticks / <double>freq) if freq > 0 else 0.0
        copied = pf_prof_copy_samples_ns(sid, &buf_view[0], MAX_SAMPLES)
        if copied > 0:
            arr = np.sort(buf[:copied])
            mean_ms = (total_s * 1000.0 / calls) if calls > 0 else 0.0
            p50_ms = float(arr[copied // 2]) / 1e6
            p90_idx = int((copied - 1) * 0.9)
            p90_ms = float(arr[p90_idx]) / 1e6
            max_ms = float(arr[copied - 1]) / 1e6
        else:
            mean_ms = p50_ms = p90_ms = max_ms = 0.0
        stages[STAGE_NAMES[sid]] = {
            "id": sid,
            "calls": int(calls),
            "sample_n": int(sn),
            "samples_capped": bool(sn > MAX_SAMPLES),
            "total_s": round(total_s, 6),
            "mean_ms": round(mean_ms, 4),
            "p50_ms": round(p50_ms, 4),
            "p90_ms": round(p90_ms, 4),
            "max_ms": round(max_ms, 4),
            "bytes_in": int(bin_),
            "bytes_out": int(bout),
        }
    return {
        "qpc_freq": int(freq),
        "prof_enabled": bool(pf_prof_get_enabled()),
        "stages": stages,
    }


def cpu_features():
    cdef int f
    with nogil:
        f = pf_cpu_features()
    return f
