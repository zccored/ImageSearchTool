/* EXP-S0B pure-C persistent-handle harness wrapping torchvision/jpeg8.dll (libjpeg-turbo 3.0.3).
 * Compiles with MinGW gcc -O3 -shared -> s0b_jpeg8_persistent.dll (no new deps, no static TLS).
 * Implements:
 *   1) Fast C SOF/APP1-EXIF header check + trailing EOI (FFD9) guard
 *   2) Persistent jpeg_decompress_struct reused across images (eliminates per-image init/destroy)
 *   3) Per-call CreateDecompress/DestroyDecompress diagnostic mode (isolates init/destroy overhead)
 *   4) emit_message(msg_level < 0) longjmp abort -> fallback to cv2 (matches cv2 skip on truncated JPEGs)
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define JPEG_LIB_VERSION 80
#define CINFO_SIZE 0x270
#define JCS_RGB 2
#define JCS_CMYK 4
#define JCS_YCCK 5

/* Binary-verified offsets inside torchvision/jpeg8.dll (libjpeg-turbo 3.0.3 win64) */
#define OFF_ERR             0x00
#define OFF_GLOBAL_STATE    0x24
#define OFF_IMAGE_WIDTH     0x30
#define OFF_IMAGE_HEIGHT    0x34
#define OFF_NUM_COMPONENTS  0x38
#define OFF_JPEG_COLORSPACE 0x3c
#define OFF_OUT_COLORSPACE  0x40
#define OFF_SCALE_NUM       0x44
#define OFF_SCALE_DENOM     0x48
#define OFF_OUTPUT_WIDTH    0x74
#define OFF_OUTPUT_HEIGHT   0x78
#define OFF_OUTPUT_SCANLINE 0x98

/* struct jpeg_error_mgr leading fields (win64 ABI):
 * +0x00 error_exit(cinfo)
 * +0x08 emit_message(cinfo, int msg_level)
 * +0x10 output_message(cinfo)
 * +0x18 format_message(cinfo, char*)
 * +0x20 reset_error_mgr(cinfo)
 * +0x28 int msg_code
 * We embed a large padded buffer (512B) + jmp_buf + warn flag right after.
 */
typedef struct {
    unsigned char base_mgr[512];
    jmp_buf jbuf;
    int had_error;
    int had_warn;
} my_jerr_t;

typedef struct {
    unsigned char cinfo[CINFO_SIZE];
    my_jerr_t jerr;
    int alive;
} j8_handle_t;

typedef void *(*fn_std_error_t)(void *err);
typedef void (*fn_create_dec_t)(void *cinfo, int version, size_t structsize);
typedef void (*fn_destroy_dec_t)(void *cinfo);
typedef void (*fn_mem_src_t)(void *cinfo, const unsigned char *inbuffer, unsigned long insize);
typedef int  (*fn_read_header_t)(void *cinfo, unsigned char require_image);
typedef void (*fn_calc_dims_t)(void *cinfo);
typedef unsigned char (*fn_start_dec_t)(void *cinfo);
typedef unsigned int (*fn_read_scan_t)(void *cinfo, unsigned char **scanlines, unsigned int max_lines);
typedef unsigned char (*fn_finish_dec_t)(void *cinfo);
typedef void (*fn_abort_dec_t)(void *cinfo);

static HMODULE g_mod = NULL;
static volatile int g_ready = 0;
static fn_std_error_t   p_std_error = NULL;
static fn_create_dec_t  p_create_dec = NULL;
static fn_destroy_dec_t p_destroy_dec = NULL;
static fn_mem_src_t     p_mem_src = NULL;
static fn_read_header_t p_read_header = NULL;
static fn_calc_dims_t   p_calc_dims = NULL;
static fn_start_dec_t   p_start_dec = NULL;
static fn_read_scan_t   p_read_scan = NULL;
static fn_finish_dec_t  p_finish_dec = NULL;
static fn_abort_dec_t   p_abort_dec = NULL;

static void my_error_exit(void *cinfo)
{
    my_jerr_t *jerr = *(my_jerr_t **)cinfo;
    jerr->had_error = 1;
    longjmp(jerr->jbuf, 1);
}

static void my_emit_message(void *cinfo, int msg_level)
{
    /* msg_level < 0 => corrupt/truncated data warning (e.g. premature end of JPEG) */
    if (msg_level < 0) {
        my_jerr_t *jerr = *(my_jerr_t **)cinfo;
        jerr->had_warn = 1;
        longjmp(jerr->jbuf, 2);
    }
}

static void my_output_message(void *cinfo)
{
    (void)cinfo;
}

static inline uint16_t rd_u16_be(const uint8_t *p) { return (uint16_t)((p[0] << 8) | p[1]); }
static inline uint16_t rd_u16_le(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }
static inline uint32_t rd_u32_be(const uint8_t *p) { return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3]; }
static inline uint32_t rd_u32_le(const uint8_t *p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24); }

/* Fast C EXIF orientation + SOF dimensions scan (returns 0 ok, 1 non-default/fallback) */
static int fast_exif_orient(const uint8_t *seg, size_t len)
{
    const uint8_t *tiff;
    size_t tlen, ifd, pos;
    int le, n, i;
    if (len < 14 || memcmp(seg, "Exif\0\0", 6) != 0)
        return 1;
    tiff = seg + 6;
    tlen = len - 6;
    if (tiff[0] == 'I' && tiff[1] == 'I') le = 1;
    else if (tiff[0] == 'M' && tiff[1] == 'M') le = 0;
    else return 1;
    if ((le ? rd_u16_le(tiff + 2) : rd_u16_be(tiff + 2)) != 42)
        return 1;
    ifd = le ? rd_u32_le(tiff + 4) : rd_u32_be(tiff + 4);
    if (ifd + 2 > tlen) return 1;
    n = le ? rd_u16_le(tiff + ifd) : rd_u16_be(tiff + ifd);
    pos = ifd + 2;
    for (i = 0; i < n; ++i) {
        uint16_t tag, val;
        if (pos + 12 > tlen) break;
        tag = le ? rd_u16_le(tiff + pos) : rd_u16_be(tiff + pos);
        if (tag == 0x0112) {
            val = le ? rd_u16_le(tiff + pos + 8) : rd_u16_be(tiff + pos + 8);
            return (val >= 1 && val <= 8) ? (int)val : 1;
        }
        pos += 12;
    }
    return 1;
}

__declspec(dllexport) int j8_fast_probe(const uint8_t *data, size_t len,
                                        int *out_w, int *out_h, int *out_orient)
{
    size_t i = 2;
    int w = 0, h = 0, orient = 1;
    if (!data || len < 4 || data[0] != 0xFF || data[1] != 0xD8)
        return -1;
    while (i + 4 <= len) {
        uint8_t m;
        uint16_t ln;
        if (data[i] != 0xFF) { i++; continue; }
        m = data[i + 1];
        if (m == 0xFF) { i++; continue; }
        if (m == 0x00 || m == 0x01 || (m >= 0xD0 && m <= 0xD8)) { i += 2; continue; }
        if (m == 0xDA || m == 0xD9) break;
        ln = rd_u16_be(data + i + 2);
        if (ln < 2 || i + 2 + ln > len) break;
        if (m == 0xE1 && orient == 1) {
            orient = fast_exif_orient(data + i + 4, (size_t)(ln - 2));
        } else if (m >= 0xC0 && m <= 0xCF && m != 0xC4 && m != 0xC8 && m != 0xCC) {
            if (ln >= 7) {
                h = rd_u16_be(data + i + 5);
                w = rd_u16_be(data + i + 7);
            }
        }
        i += 2 + ln;
    }
    if (w <= 0 || h <= 0)
        return -1;
    if (out_w) *out_w = w;
    if (out_h) *out_h = h;
    if (out_orient) *out_orient = orient;
    return 0;
}

__declspec(dllexport) int j8_load(const char *dll_path_utf8)
{
    wchar_t wbuf[1024];
    HMODULE mod;
    if (__atomic_load_n(&g_ready, __ATOMIC_ACQUIRE))
        return 0;
    if (!dll_path_utf8 || MultiByteToWideChar(CP_UTF8, 0, dll_path_utf8, -1, wbuf, 1024) <= 0)
        return -1;
    mod = LoadLibraryW(wbuf);
    if (!mod) return -2;
    p_std_error   = (fn_std_error_t)(void *)GetProcAddress(mod, "jpeg_std_error");
    p_create_dec  = (fn_create_dec_t)(void *)GetProcAddress(mod, "jpeg_CreateDecompress");
    p_destroy_dec = (fn_destroy_dec_t)(void *)GetProcAddress(mod, "jpeg_destroy_decompress");
    p_mem_src     = (fn_mem_src_t)(void *)GetProcAddress(mod, "jpeg_mem_src");
    p_read_header = (fn_read_header_t)(void *)GetProcAddress(mod, "jpeg_read_header");
    p_calc_dims   = (fn_calc_dims_t)(void *)GetProcAddress(mod, "jpeg_calc_output_dimensions");
    p_start_dec   = (fn_start_dec_t)(void *)GetProcAddress(mod, "jpeg_start_decompress");
    p_read_scan   = (fn_read_scan_t)(void *)GetProcAddress(mod, "jpeg_read_scanlines");
    p_finish_dec  = (fn_finish_dec_t)(void *)GetProcAddress(mod, "jpeg_finish_decompress");
    p_abort_dec   = (fn_abort_dec_t)(void *)GetProcAddress(mod, "jpeg_abort_decompress");
    if (!p_std_error || !p_create_dec || !p_destroy_dec || !p_mem_src ||
        !p_read_header || !p_calc_dims || !p_start_dec || !p_read_scan ||
        !p_finish_dec || !p_abort_dec)
        return -3;
    g_mod = mod;
    __atomic_store_n(&g_ready, 1, __ATOMIC_RELEASE);
    return 0;
}

static void init_cinfo(j8_handle_t *h)
{
    void (**mgr_fns)(void *);
    memset(h->cinfo, 0, sizeof(h->cinfo));
    memset(&h->jerr, 0, sizeof(h->jerr));
    p_std_error(&h->jerr.base_mgr);
    mgr_fns = (void (**)(void *))&h->jerr.base_mgr;
    mgr_fns[0] = my_error_exit;
    mgr_fns[1] = (void (*)(void *))my_emit_message;
    mgr_fns[2] = my_output_message;
    *(void **)(h->cinfo + OFF_ERR) = &h->jerr;
    p_create_dec(h->cinfo, JPEG_LIB_VERSION, CINFO_SIZE);
    h->alive = 1;
}

__declspec(dllexport) void *j8_alloc_handle(void)
{
    j8_handle_t *h;
    if (!__atomic_load_n(&g_ready, __ATOMIC_ACQUIRE))
        return NULL;
    h = (j8_handle_t *)calloc(1, sizeof(j8_handle_t));
    if (!h) return NULL;
    init_cinfo(h);
    return h;
}

__declspec(dllexport) void j8_free_handle(void *hp)
{
    j8_handle_t *h = (j8_handle_t *)hp;
    if (!h) return;
    if (h->alive)
        p_destroy_dec(h->cinfo);
    free(h);
}

static int denom_for(int w, int h)
{
    int ms = (w > h) ? w : h;
    if (ms <= 2560)  return 1;
    if (ms <= 5120)  return 2;
    if (ms <= 10240) return 4;
    return 8;
}

/* Return codes:
 *   0: decoded RGB OK (*out_w, *out_h populated)
 *   1: fallback to cv2 (orient!=1, missing EOI, CMYK/YCCK, warning/error, or buffer too small)
 *  <0: fatal misuse
 */
__declspec(dllexport) int j8_decode_rgb(void *hp, const uint8_t *data, size_t len,
                                        uint8_t *out_buf, size_t out_cap,
                                        int *out_w, int *out_h,
                                        int per_call_init_destroy,
                                        int *out_reason)
{
    j8_handle_t local_h;
    j8_handle_t *h;
    int pw = 0, ph = 0, orient = 1;
    int denom, cs, ncomp;
    unsigned int ow, oh, row_stride;
    unsigned char *row_ptrs[16];
    int rc = 1;
    int sj;

    if (!data || len < 4 || !out_buf) return -1;
    if (data[0] != 0xFF || data[1] != 0xD8) {
        if (out_reason) *out_reason = 10; /* not JPEG */
        return 1;
    }
    if (data[len - 2] != 0xFF || data[len - 1] != 0xD9) {
        if (out_reason) *out_reason = 11; /* missing EOI */
        return 1;
    }
    if (j8_fast_probe(data, len, &pw, &ph, &orient) != 0) {
        if (out_reason) *out_reason = 12; /* probe failed */
        return 1;
    }
    if (orient != 1) {
        if (out_reason) *out_reason = 13; /* exif != 1 */
        return 1;
    }
    if (per_call_init_destroy) {
        if (!__atomic_load_n(&g_ready, __ATOMIC_ACQUIRE)) return -2;
        memset(&local_h, 0, sizeof(local_h));
        init_cinfo(&local_h);
        h = &local_h;
    } else {
        h = (j8_handle_t *)hp;
        if (!h || !h->alive) return -2;
    }

    h->jerr.had_error = 0;
    h->jerr.had_warn = 0;
    sj = setjmp(h->jerr.jbuf);
    if (sj != 0) {
        if (out_reason) *out_reason = (sj == 2) ? 20 : 21; /* 20=warn(truncated), 21=err */
        p_abort_dec(h->cinfo);
        rc = 1;
        goto cleanup;
    }

    p_mem_src(h->cinfo, data, (unsigned long)len);
    if (p_read_header(h->cinfo, 1) != 1) {
        if (out_reason) *out_reason = 22;
        p_abort_dec(h->cinfo);
        rc = 1;
        goto cleanup;
    }
    ncomp = *(int *)(h->cinfo + OFF_NUM_COMPONENTS);
    cs    = *(int *)(h->cinfo + OFF_JPEG_COLORSPACE);
    if ((ncomp != 1 && ncomp != 3) || cs == JCS_CMYK || cs == JCS_YCCK) {
        if (out_reason) *out_reason = 23; /* CMYK/YCCK/unusual components */
        p_abort_dec(h->cinfo);
        rc = 1;
        goto cleanup;
    }

    denom = denom_for((int)*(unsigned int *)(h->cinfo + OFF_IMAGE_WIDTH),
                      (int)*(unsigned int *)(h->cinfo + OFF_IMAGE_HEIGHT));
    *(int *)(h->cinfo + OFF_OUT_COLORSPACE) = JCS_RGB;
    *(unsigned int *)(h->cinfo + OFF_SCALE_NUM) = 1;
    *(unsigned int *)(h->cinfo + OFF_SCALE_DENOM) = (unsigned int)denom;
    p_calc_dims(h->cinfo);
    ow = *(unsigned int *)(h->cinfo + OFF_OUTPUT_WIDTH);
    oh = *(unsigned int *)(h->cinfo + OFF_OUTPUT_HEIGHT);
    row_stride = ow * 3u;
    if ((size_t)ow * (size_t)oh * 3ULL > out_cap) {
        if (out_reason) *out_reason = 24; /* out_cap too small (caller should query dims/grow) */
        if (out_w) *out_w = (int)ow;
        if (out_h) *out_h = (int)oh;
        p_abort_dec(h->cinfo);
        rc = 2;
        goto cleanup;
    }

    p_start_dec(h->cinfo);
    while (*(unsigned int *)(h->cinfo + OFF_OUTPUT_SCANLINE) < oh) {
        unsigned int cur = *(unsigned int *)(h->cinfo + OFF_OUTPUT_SCANLINE);
        unsigned int rem = oh - cur;
        unsigned int batch = (rem < 16u) ? rem : 16u;
        unsigned int k;
        for (k = 0; k < batch; ++k)
            row_ptrs[k] = out_buf + (size_t)(cur + k) * (size_t)row_stride;
        if (p_read_scan(h->cinfo, row_ptrs, batch) == 0) {
            if (out_reason) *out_reason = 25;
            p_abort_dec(h->cinfo);
            rc = 1;
            goto cleanup;
        }
    }
    p_finish_dec(h->cinfo);
    if (h->jerr.had_warn || h->jerr.had_error) {
        if (out_reason) *out_reason = 26;
        rc = 1;
        goto cleanup;
    }
    if (out_w) *out_w = (int)ow;
    if (out_h) *out_h = (int)oh;
    if (out_reason) *out_reason = 0;
    rc = 0;

cleanup:
    if (per_call_init_destroy) {
        p_destroy_dec(h->cinfo);
    }
    return rc;
}

__declspec(dllexport) int j8_decode_dims_scaled(const uint8_t *data, size_t len,
                                                int *out_w, int *out_h, int *out_denom, int *out_orient)
{
    int w = 0, h = 0, orient = 1, denom;
    if (j8_fast_probe(data, len, &w, &h, &orient) != 0)
        return -1;
    denom = denom_for(w, h);
    if (out_w) *out_w = w;
    if (out_h) *out_h = h;
    if (out_denom) *out_denom = denom;
    if (out_orient) *out_orient = orient;
    return 0;
}

/* Query exact libjpeg-turbo output dimensions for caller buffer sizing */
__declspec(dllexport) int j8_query_scaled_size(void *hp, const uint8_t *data, size_t len,
                                               int *out_w, int *out_h, int *out_denom)
{
    j8_handle_t *h = (j8_handle_t *)hp;
    int iw, ih, denom;
    if (!h || !h->alive || !data || len < 4) return -1;
    h->jerr.had_error = 0;
    h->jerr.had_warn = 0;
    if (setjmp(h->jerr.jbuf) != 0) {
        p_abort_dec(h->cinfo);
        return -2;
    }
    p_mem_src(h->cinfo, data, (unsigned long)len);
    if (p_read_header(h->cinfo, 1) != 1) {
        p_abort_dec(h->cinfo);
        return -3;
    }
    iw = (int)*(unsigned int *)(h->cinfo + OFF_IMAGE_WIDTH);
    ih = (int)*(unsigned int *)(h->cinfo + OFF_IMAGE_HEIGHT);
    denom = denom_for(iw, ih);
    *(unsigned int *)(h->cinfo + OFF_SCALE_NUM) = 1;
    *(unsigned int *)(h->cinfo + OFF_SCALE_DENOM) = (unsigned int)denom;
    p_calc_dims(h->cinfo);
    if (out_w) *out_w = (int)*(unsigned int *)(h->cinfo + OFF_OUTPUT_WIDTH);
    if (out_h) *out_h = (int)*(unsigned int *)(h->cinfo + OFF_OUTPUT_HEIGHT);
    if (out_denom) *out_denom = denom;
    p_abort_dec(h->cinfo);
    return 0;
}
