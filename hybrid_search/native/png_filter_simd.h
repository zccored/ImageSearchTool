/* ImageSearchTool · PNG 反滤波 SIMD 内核 + 可关闭 C 层开环性能剖析接口 */
#ifndef PF_PNG_FILTER_SIMD_H
#define PF_PNG_FILTER_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 阶段 ID（25 个独立原子计时桶，默认关闭时零 QPC 调用） */
enum {
    PF_STAGE_FILE_READ = 0,
    PF_STAGE_MD5 = 1,
    PF_STAGE_PNG_PARSE = 2,
    PF_STAGE_PNG_INFLATE = 3,
    PF_STAGE_UNFILTER_NONE = 4,
    PF_STAGE_UNFILTER_SUB = 5,
    PF_STAGE_UNFILTER_UP = 6,
    PF_STAGE_UNFILTER_AVG = 7,
    PF_STAGE_UNFILTER_PAETH = 8,
    PF_STAGE_RGBA_TO_RGB = 9,
    PF_STAGE_PNG_BYPASS_GLUE = 10,
    PF_STAGE_PNG_CV2_FALLBACK = 11,
    PF_STAGE_JPEG_DECODE = 12,
    PF_STAGE_OTHER_DECODE = 13,
    PF_STAGE_PRE_DOWNSCALE = 14,
    PF_STAGE_CVTCOLOR = 15,
    PF_STAGE_COARSE_PRE_RESIZE = 16,
    PF_STAGE_COARSE_GAUSSIAN_BLUR = 17,
    PF_STAGE_COARSE_OTSU_HU_FP = 18,
    PF_STAGE_WORKER_TOTAL = 19,
    PF_STAGE_COARSE_COMMIT = 20,
    PF_STAGE_GPU_PREP = 21,
    PF_STAGE_GPU_FORWARD = 22,
    PF_STAGE_DISK_SAVE = 23,
    PF_STAGE_MAIN_WAIT_QUEUE = 24,
    PF_STAGE_JPEG_PROBE = 25,
    PF_STAGE_JPEG_IMDECODE = 26,
    PF_STAGE_JPEG_BGR_TO_RGB = 27,
    PF_STAGE_JPEG_PIL_FALLBACK = 28,
    PF_STAGE_COUNT = 29
};

#define PF_MAX_SAMPLES 65536

/* 反滤波 + 打包成 RGB。src 为 inflate 输出（每行 1B 滤波类型 + width*channels），
 * out 为 (height, width, 3) uint8 连续缓冲。
 * channels ∈ {3,4}。返回 0 成功；-1 内存不足；-2 非法滤波类型；-3 参数非法。 */
int pf_unfilter(const unsigned char *src, unsigned char *out,
                int width, int height, int channels);

/* 行缓冲全局预算(字节)与当前占用量（Python 侧可调，用于钳住峰值 RSS） */
void pf_set_rowcap_bytes(size_t n);
size_t pf_row_reserved_bytes(void);

/* 运行时可用的指令集：bit0=SSE2, bit1=SSSE3, bit2=AVX2 */
int pf_cpu_features(void);

/* C 层直绑 libdeflate.dll（无 ctypes FFI 开销；支持纯 C 计时 inflate） */
int pf_bind_libdeflate(const wchar_t *dll_path);
uintptr_t pf_ldf_alloc_decompressor(void);
void pf_ldf_free_decompressor(uintptr_t decomp);

/* 纯 C: inflate(QPC) + unfilter(按滤波类型分列 QPC) + RGBA->RGB(QPC)。
 * 返回: 0 成功; -10 未绑定 libdeflate; -11 inflate 失败/长度不符;
 * 其余负值同 pf_unfilter。 */
int pf_inflate_and_unfilter(uintptr_t decomp,
                            const unsigned char *idat, size_t idat_len,
                            unsigned char *scratch, size_t expect,
                            unsigned char *out,
                            int width, int height, int channels,
                            size_t *actual_out);

/* C 层开环剖析控制与计时器 */
void pf_prof_set_enabled(int enabled);
int pf_prof_get_enabled(void);
void pf_prof_reset(void);
uint64_t pf_qpc_now(void);
uint64_t pf_qpc_freq(void);
void pf_prof_record(int stage_id, uint64_t ticks, uint64_t bytes_in, uint64_t bytes_out);

/* 读取单阶段累计与样本（供 Cython snapshot 汇总 Mean/P50/P90/Max） */
int pf_prof_get_stage_meta(int stage_id, uint64_t *calls, uint64_t *ticks,
                           uint64_t *bytes_in, uint64_t *bytes_out,
                           uint64_t *sample_n);
uint32_t pf_prof_copy_samples_ns(int stage_id, uint64_t *dst, uint32_t max_n);

#ifdef __cplusplus
}
#endif
#endif
