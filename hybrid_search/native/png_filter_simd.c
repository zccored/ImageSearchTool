/* ---------------------------------------------------------------------------
 * ImageSearchTool · 图库检索管理器 — PNG 反滤波 SIMD 内核 + C 层开环剖析器
 * Copyright (C) 2026 zccored
 *
 * 本程序是自由软件：你可以再发布和/或修改它，但必须遵守 GNU Affero 通用公共
 * 许可证 v3.0（AGPL-3.0-only）的条款；本程序不提供任何担保。完整条款见根目录 LICENSE。
 * This program is free software under the GNU Affero General Public License
 * v3.0 (AGPL-3.0-only), WITHOUT ANY WARRANTY. See the LICENSE file for terms.
 * ---------------------------------------------------------------------------
 * 仅在原有 SIMD 内核上增加可关闭的 C 层 QPC 计时与 libdeflate.dll 直绑入口；
 * 默认 pf_prof_enabled == 0 时不触发任何 QPC 调用，算法与原 2dc146b 内核逐位一致。
 * 重要：绝不使用 MinGW 下不可靠的 __declspec(thread) 静态 TLS（见原注释 0xC0000374）。
 */
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#include "png_filter_simd.h"

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#define PF_X86 1
#include <emmintrin.h>                 /* SSE2 */
#include <tmmintrin.h>                 /* SSSE3 */
#include <immintrin.h>                 /* AVX2（用 target 属性限定） */
#endif

/* ================================================================ C 层开环剖析器 */
typedef struct {
    uint64_t calls;
    uint64_t ticks;
    uint64_t bytes_in;
    uint64_t bytes_out;
    uint64_t sample_n;
    uint64_t samples_ns[PF_MAX_SAMPLES];
} pf_stage_stat_t;

static volatile int pf_prof_enabled = 0;
static uint64_t pf_cached_qpc_freq = 0;
static pf_stage_stat_t pf_stats[PF_STAGE_COUNT];

static inline uint64_t pf_qpc_freq_internal(void)
{
    uint64_t f = __atomic_load_n(&pf_cached_qpc_freq, __ATOMIC_RELAXED);
    if (f != 0)
        return f;
#if defined(_WIN32)
    LARGE_INTEGER li;
    if (QueryPerformanceFrequency(&li) && li.QuadPart > 0) {
        f = (uint64_t)li.QuadPart;
        __atomic_store_n(&pf_cached_qpc_freq, f, __ATOMIC_RELAXED);
        return f;
    }
#endif
    return 10000000ULL;
}

uint64_t pf_qpc_freq(void)
{
    return pf_qpc_freq_internal();
}

uint64_t pf_qpc_now(void)
{
#if defined(_WIN32)
    LARGE_INTEGER li;
    QueryPerformanceCounter(&li);
    return (uint64_t)li.QuadPart;
#else
    return 0ULL;
#endif
}

static inline uint64_t pf_ticks_to_ns(uint64_t ticks, uint64_t freq)
{
    uint64_t q = ticks / freq;
    uint64_t r = ticks % freq;
    return q * 1000000000ULL + (r * 1000000000ULL) / freq;
}

void pf_prof_set_enabled(int enabled)
{
    if (enabled)
        (void)pf_qpc_freq_internal();
    __atomic_store_n(&pf_prof_enabled, enabled ? 1 : 0, __ATOMIC_RELEASE);
}

int pf_prof_get_enabled(void)
{
    return __atomic_load_n(&pf_prof_enabled, __ATOMIC_RELAXED);
}

void pf_prof_reset(void)
{
    int i;
    (void)pf_qpc_freq_internal();
    for (i = 0; i < PF_STAGE_COUNT; ++i) {
        __atomic_store_n(&pf_stats[i].calls, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&pf_stats[i].ticks, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&pf_stats[i].bytes_in, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&pf_stats[i].bytes_out, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&pf_stats[i].sample_n, 0, __ATOMIC_RELAXED);
    }
}

void pf_prof_record(int stage_id, uint64_t ticks, uint64_t bytes_in, uint64_t bytes_out)
{
    uint64_t idx;
    uint64_t freq;
    if (stage_id < 0 || stage_id >= PF_STAGE_COUNT)
        return;
    if (!__atomic_load_n(&pf_prof_enabled, __ATOMIC_RELAXED))
        return;
    __atomic_fetch_add(&pf_stats[stage_id].calls, 1ULL, __ATOMIC_RELAXED);
    __atomic_fetch_add(&pf_stats[stage_id].ticks, ticks, __ATOMIC_RELAXED);
    if (bytes_in)
        __atomic_fetch_add(&pf_stats[stage_id].bytes_in, bytes_in, __ATOMIC_RELAXED);
    if (bytes_out)
        __atomic_fetch_add(&pf_stats[stage_id].bytes_out, bytes_out, __ATOMIC_RELAXED);
    idx = __atomic_fetch_add(&pf_stats[stage_id].sample_n, 1ULL, __ATOMIC_RELAXED);
    if (idx < (uint64_t)PF_MAX_SAMPLES) {
        freq = pf_qpc_freq_internal();
        pf_stats[stage_id].samples_ns[idx] = pf_ticks_to_ns(ticks, freq);
    }
}

int pf_prof_get_stage_meta(int stage_id, uint64_t *calls, uint64_t *ticks,
                           uint64_t *bytes_in, uint64_t *bytes_out,
                           uint64_t *sample_n)
{
    if (stage_id < 0 || stage_id >= PF_STAGE_COUNT)
        return -1;
    if (calls)     *calls     = __atomic_load_n(&pf_stats[stage_id].calls, __ATOMIC_RELAXED);
    if (ticks)     *ticks     = __atomic_load_n(&pf_stats[stage_id].ticks, __ATOMIC_RELAXED);
    if (bytes_in)  *bytes_in  = __atomic_load_n(&pf_stats[stage_id].bytes_in, __ATOMIC_RELAXED);
    if (bytes_out) *bytes_out = __atomic_load_n(&pf_stats[stage_id].bytes_out, __ATOMIC_RELAXED);
    if (sample_n)  *sample_n  = __atomic_load_n(&pf_stats[stage_id].sample_n, __ATOMIC_RELAXED);
    return 0;
}

uint32_t pf_prof_copy_samples_ns(int stage_id, uint64_t *dst, uint32_t max_n)
{
    uint64_t n;
    uint32_t copy_n;
    if (stage_id < 0 || stage_id >= PF_STAGE_COUNT || !dst || max_n == 0)
        return 0;
    n = __atomic_load_n(&pf_stats[stage_id].sample_n, __ATOMIC_ACQUIRE);
    if (n > (uint64_t)PF_MAX_SAMPLES)
        n = (uint64_t)PF_MAX_SAMPLES;
    copy_n = (uint32_t)(n < (uint64_t)max_n ? n : (uint64_t)max_n);
    if (copy_n > 0)
        memcpy(dst, pf_stats[stage_id].samples_ns, (size_t)copy_n * sizeof(uint64_t));
    return copy_n;
}

/* ================================================================ C 层直绑 libdeflate.dll */
typedef void *(*ldf_alloc_fn)(void);
typedef void (*ldf_free_fn)(void *);
typedef int (*ldf_zlib_decomp_ex_fn)(void *decompressor,
                                     const void *in, size_t in_nbytes,
                                     void *out, size_t out_nbytes_avail,
                                     size_t *actual_in_nbytes_ret,
                                     size_t *actual_out_nbytes_ret);

static volatile int g_ldf_ready = 0;
static ldf_alloc_fn g_ldf_alloc = NULL;
static ldf_free_fn g_ldf_free = NULL;
static ldf_zlib_decomp_ex_fn g_ldf_zlib_decomp_ex = NULL;
#if defined(_WIN32)
static HMODULE g_ldf_mod = NULL;
#endif

int pf_bind_libdeflate(const wchar_t *dll_path)
{
#if defined(_WIN32)
    HMODULE mod;
    ldf_alloc_fn fn_alloc;
    ldf_free_fn fn_free;
    ldf_zlib_decomp_ex_fn fn_zdex;
    if (__atomic_load_n(&g_ldf_ready, __ATOMIC_ACQUIRE))
        return 0;
    if (!dll_path || !dll_path[0])
        return -1;
    mod = LoadLibraryW(dll_path);
    if (!mod)
        return -2;
    fn_alloc = (ldf_alloc_fn)(void *)GetProcAddress(mod, "libdeflate_alloc_decompressor");
    fn_free = (ldf_free_fn)(void *)GetProcAddress(mod, "libdeflate_free_decompressor");
    fn_zdex = (ldf_zlib_decomp_ex_fn)(void *)GetProcAddress(mod, "libdeflate_zlib_decompress_ex");
    if (!fn_alloc || !fn_free || !fn_zdex)
        return -3;
    g_ldf_mod = mod;
    g_ldf_alloc = fn_alloc;
    g_ldf_free = fn_free;
    g_ldf_zlib_decomp_ex = fn_zdex;
    __atomic_store_n(&g_ldf_ready, 1, __ATOMIC_RELEASE);
    return 0;
#else
    (void)dll_path;
    return -1;
#endif
}

uintptr_t pf_ldf_alloc_decompressor(void)
{
    if (!__atomic_load_n(&g_ldf_ready, __ATOMIC_ACQUIRE) || !g_ldf_alloc)
        return 0;
    return (uintptr_t)g_ldf_alloc();
}

void pf_ldf_free_decompressor(uintptr_t decomp)
{
    if (decomp && g_ldf_free)
        g_ldf_free((void *)decomp);
}

/* ------------------------------------------------------------------ 标量兜底 */
static inline unsigned char pf_paeth(int a, int b, int c)
{
    int p = a + b - c;
    int pa = p - a; if (pa < 0) pa = -pa;
    int pb = p - b; if (pb < 0) pb = -pb;
    int pc = p - c; if (pc < 0) pc = -pc;
    int best = a, m = pa;
    if (pb < m) { m = pb; best = b; }
    if (pc < m) { best = c; }
    return (unsigned char)best;
}

#ifdef PF_X86
__attribute__((target("avx2")))
static int pf_up_avx2(unsigned char *cur, const unsigned char *p,
                      const unsigned char *prev, int wb)
{
    int i = 0;
    for (; i + 32 <= wb; i += 32)
        _mm256_storeu_si256(
            (__m256i *)(cur + i),
            _mm256_add_epi8(_mm256_loadu_si256((const __m256i *)(p + i)),
                            _mm256_loadu_si256((const __m256i *)(prev + i))));
    return i;
}
#endif

static int pf_unfilter_row(const unsigned char *p, unsigned char *cur,
                           const unsigned char *prev, int wb, int bpp,
                           unsigned char ft, int simd, int bpp4)
{
    int i;
    switch (ft) {
    case 0:
        memcpy(cur, p, (size_t)wb);
        return 0;
    case 2:
#ifdef PF_X86
        if (simd >= 2 && bpp4 && wb >= 32) {
            i = pf_up_avx2(cur, p, prev, wb);
            for (; i < wb; ++i) cur[i] = (unsigned char)(p[i] + prev[i]);
            return 0;
        }
        if (simd >= 1 && bpp4 && wb >= 16) {
            for (i = 0; i + 16 <= wb; i += 16)
                _mm_storeu_si128((__m128i *)(cur + i),
                                 _mm_add_epi8(_mm_loadu_si128((const __m128i *)(p + i)),
                                              _mm_loadu_si128((const __m128i *)(prev + i))));
            for (; i < wb; ++i) cur[i] = (unsigned char)(p[i] + prev[i]);
            return 0;
        }
#endif
        for (i = 0; i < wb; ++i) cur[i] = (unsigned char)(p[i] + prev[i]);
        return 0;
    case 1:
#ifdef PF_X86
        if (simd >= 1 && bpp4 && wb >= 20) {
            cur[0] = p[0]; cur[1] = p[1]; cur[2] = p[2]; cur[3] = p[3];
            {
                __m128i carry = _mm_shuffle_epi32(
                    _mm_cvtsi32_si128((int)(unsigned)cur[0] | ((int)cur[1] << 8) |
                                      ((int)cur[2] << 16) | ((int)cur[3] << 24)), 0x00);
                i = 4;
                for (; i + 16 <= wb; i += 16) {
                    __m128i x = _mm_loadu_si128((const __m128i *)(p + i));
                    x = _mm_add_epi8(x, _mm_slli_si128(x, 4));
                    x = _mm_add_epi8(x, _mm_slli_si128(x, 8));
                    x = _mm_add_epi8(x, carry);
                    _mm_storeu_si128((__m128i *)(cur + i), x);
                    carry = _mm_shuffle_epi32(x, 0xFF);
                }
                for (; i < wb; ++i) cur[i] = (unsigned char)(p[i] + cur[i - 4]);
            }
            return 0;
        }
#endif
        for (i = 0; i < bpp && i < wb; ++i) cur[i] = p[i];
        for (; i < wb; ++i) cur[i] = (unsigned char)(p[i] + cur[i - bpp]);
        return 0;
    case 3:
        for (i = 0; i < bpp && i < wb; ++i) cur[i] = (unsigned char)(p[i] + (prev[i] >> 1));
        for (; i < wb; ++i)
            cur[i] = (unsigned char)(p[i] + ((cur[i - bpp] + prev[i]) >> 1));
        return 0;
    case 4:
        for (i = 0; i < bpp && i < wb; ++i)
            cur[i] = (unsigned char)(p[i] + pf_paeth(0, prev[i], 0));
        for (; i < wb; ++i)
            cur[i] = (unsigned char)(p[i] + pf_paeth(cur[i - bpp], prev[i], prev[i - bpp]));
        return 0;
    default:
        return -2;
    }
}

/* ------------------------------------------------------- RGBA→RGB 打包（SSSE3/AVX2） */
#ifdef PF_X86
static const unsigned char pf_mask4to3[16] = {
    0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 0x80, 0x80, 0x80, 0x80
};

__attribute__((target("ssse3")))
static int pf_pack_rgba_to_rgb_ssse3(const unsigned char *cur, unsigned char *out, int width)
{
    const __m128i mask = _mm_loadu_si128((const __m128i *)pf_mask4to3);
    int i = 0;
    for (; i + 4 <= width; i += 4) {
        __m128i x = _mm_loadu_si128((const __m128i *)(cur + (size_t)i * 4));
        __m128i y = _mm_shuffle_epi8(x, mask);
        int tail = _mm_cvtsi128_si32(_mm_srli_si128(y, 8));
        _mm_storel_epi64((__m128i *)(out + (size_t)i * 3), y);
        memcpy(out + (size_t)i * 3 + 8, &tail, 4);
    }
    return i;
}

__attribute__((target("avx2")))
static int pf_pack_rgba_to_rgb_avx2(const unsigned char *cur, unsigned char *out, int width)
{
    const __m256i mask = _mm256_setr_epi8(
        0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1,
        0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
    int i = 0;
    for (; i + 8 <= width; i += 8) {
        __m256i x = _mm256_loadu_si256((const __m256i *)(cur + (size_t)i * 4));
        __m256i y = _mm256_shuffle_epi8(x, mask);
        __m256i perm = _mm256_permutevar8x32_epi32(
            y, _mm256_setr_epi32(0, 1, 2, 4, 5, 6, 7, 7));
        _mm_storeu_si128((__m128i *)(out + (size_t)i * 3),
                         _mm256_castsi256_si128(perm));
        _mm_storel_epi64((__m128i *)(out + (size_t)i * 3 + 16),
                         _mm256_extracti128_si256(perm, 1));
    }
    return i;
}
#endif

static size_t pf_row_budget = (size_t)96 << 20;
static size_t pf_row_reserved = 0;

void pf_set_rowcap_bytes(size_t n)
{
    pf_row_budget = n;
}

size_t pf_row_reserved_bytes(void)
{
    return __atomic_load_n(&pf_row_reserved, __ATOMIC_RELAXED);
}

/* ------------------------------------------------------------------ 主入口（逐张 malloc/free，避开 MinGW 静态 TLS bug） */
int pf_unfilter(const unsigned char *src, unsigned char *out,
                int width, int height, int channels)
{
    size_t wb = (size_t)width * channels;
    unsigned char *prev, *cur, *tmp;
    const unsigned char *p = src;
    int y;
    int simd = 0;
    int bpp4 = (channels == 4);
    size_t pack_i;
    int prof = __atomic_load_n(&pf_prof_enabled, __ATOMIC_RELAXED);
    uint64_t local_ft_ticks[5] = {0, 0, 0, 0, 0};
    uint64_t local_ft_rows[5] = {0, 0, 0, 0, 0};
    uint64_t local_ft_bytes[5] = {0, 0, 0, 0, 0};
    uint64_t local_pack_ticks = 0;
    uint64_t local_pack_bytes = 0;
    int ft_idx;

#if defined(PF_X86)
    {
        const char *pf_env = getenv("PF_SIMD");
        __builtin_cpu_init();
        simd = __builtin_cpu_supports("avx2") ? 2 : 1;
        if (pf_env != NULL) {
            if (pf_env[0] == '0')      simd = 0;
            else if (pf_env[0] == '1') simd = 1;
            else if (pf_env[0] == '2') simd = 2;
        }
    }
#endif
    if (width <= 0 || height <= 0 || (channels != 3 && channels != 4))
        return -3;
    prev = (unsigned char *)malloc(wb);
    cur = (unsigned char *)malloc(wb);
    if (!prev || !cur) {
        free(prev);
        free(cur);
        return -1;
    }
    memset(prev, 0, wb);

    if (!prof) {
        for (y = 0; y < height; ++y) {
            unsigned char ft = p[0];
            int rc = pf_unfilter_row(p + 1, cur, prev, (int)wb, channels, ft, simd, bpp4);
            if (rc != 0) {
                free(prev);
                free(cur);
                return rc;
            }
            p += (size_t)wb + 1;
            if (bpp4) {
                pack_i = 0;
#if defined(PF_X86)
                if (simd >= 2 && width >= 8)
                    pack_i = (size_t)pf_pack_rgba_to_rgb_avx2(cur, out, width);
                else if (simd >= 1 && width >= 4)
                    pack_i = (size_t)pf_pack_rgba_to_rgb_ssse3(cur, out, width);
#else
                (void)pack_i;
#endif
                for (; pack_i < (size_t)width; ++pack_i) {
                    out[pack_i * 3 + 0] = cur[pack_i * 4 + 0];
                    out[pack_i * 3 + 1] = cur[pack_i * 4 + 1];
                    out[pack_i * 3 + 2] = cur[pack_i * 4 + 2];
                }
            } else {
                memcpy(out, cur, wb);
            }
            out += (size_t)width * 3;
            tmp = prev; prev = cur; cur = tmp;
        }
    } else {
        for (y = 0; y < height; ++y) {
            unsigned char ft = p[0];
            uint64_t t0 = pf_qpc_now();
            int rc = pf_unfilter_row(p + 1, cur, prev, (int)wb, channels, ft, simd, bpp4);
            uint64_t t1 = pf_qpc_now();
            if (rc != 0) {
                free(prev);
                free(cur);
                return rc;
            }
            if (ft < 5) {
                local_ft_ticks[ft] += (t1 - t0);
                local_ft_rows[ft] += 1ULL;
                local_ft_bytes[ft] += (uint64_t)wb;
            }
            p += (size_t)wb + 1;
            if (bpp4) {
                pack_i = 0;
#if defined(PF_X86)
                if (simd >= 2 && width >= 8)
                    pack_i = (size_t)pf_pack_rgba_to_rgb_avx2(cur, out, width);
                else if (simd >= 1 && width >= 4)
                    pack_i = (size_t)pf_pack_rgba_to_rgb_ssse3(cur, out, width);
#else
                (void)pack_i;
#endif
                for (; pack_i < (size_t)width; ++pack_i) {
                    out[pack_i * 3 + 0] = cur[pack_i * 4 + 0];
                    out[pack_i * 3 + 1] = cur[pack_i * 4 + 1];
                    out[pack_i * 3 + 2] = cur[pack_i * 4 + 2];
                }
                local_pack_bytes += (uint64_t)width * 3ULL;
            } else {
                memcpy(out, cur, wb);
                local_pack_bytes += (uint64_t)wb;
            }
            local_pack_ticks += (pf_qpc_now() - t1);
            out += (size_t)width * 3;
            tmp = prev; prev = cur; cur = tmp;
        }
        /* 每张图结束后一次性原子入桶，避免行循环内总线争抢 */
        for (ft_idx = 0; ft_idx < 5; ++ft_idx) {
            if (local_ft_rows[ft_idx] > 0) {
                pf_prof_record(PF_STAGE_UNFILTER_NONE + ft_idx,
                               local_ft_ticks[ft_idx],
                               local_ft_rows[ft_idx],
                               local_ft_bytes[ft_idx]);
            }
        }
        pf_prof_record(PF_STAGE_RGBA_TO_RGB, local_pack_ticks,
                       (uint64_t)height * (uint64_t)wb, local_pack_bytes);
    }

    free(prev);
    free(cur);
    return 0;
}

/* 纯 C: inflate + unfilter + RGBA->RGB，零 Python 包装混入 inflate QPC 计时 */
int pf_inflate_and_unfilter(uintptr_t decomp,
                            const unsigned char *idat, size_t idat_len,
                            unsigned char *scratch, size_t expect,
                            unsigned char *out,
                            int width, int height, int channels,
                            size_t *actual_out)
{
    size_t ao = 0;
    int rc;
    int prof;
    uint64_t t0 = 0, t1 = 0;
    if (!__atomic_load_n(&g_ldf_ready, __ATOMIC_ACQUIRE) || !g_ldf_zlib_decomp_ex || !decomp)
        return -10;
    prof = __atomic_load_n(&pf_prof_enabled, __ATOMIC_RELAXED);
    if (prof)
        t0 = pf_qpc_now();
    rc = g_ldf_zlib_decomp_ex((void *)decomp, idat, idat_len, scratch, expect, NULL, &ao);
    if (prof) {
        t1 = pf_qpc_now();
        pf_prof_record(PF_STAGE_PNG_INFLATE, t1 - t0, (uint64_t)idat_len, (uint64_t)ao);
    }
    if (actual_out)
        *actual_out = ao;
    if (rc != 0 || ao != expect)
        return -11;
    return pf_unfilter(scratch, out, width, height, channels);
}

int pf_cpu_features(void)
{
    int f = 0;
#if defined(PF_X86)
    __builtin_cpu_init();
    f |= 1;
    f |= __builtin_cpu_supports("ssse3") ? 2 : 0;
    f |= __builtin_cpu_supports("avx2") ? 4 : 0;
#endif
    return f;
}
