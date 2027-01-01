# EXP-S0B 实验：JPEG 单核/并发解码与 J1 持久句柄

> 分支：`experiment/s0b-jpeg8-persistent-20270101`  
> 基线：`v3.5.2-beta`（`d6e8fac`）的干净生产树 + 本分支的 C 层开环剖析改动  
> 结论：**研究性保留，不合入 `main`，不改产品默认 JPEG 路径，不参与打包/Release。**  
> 本次只推送源码与实验资产；没有建 tag，没有触发 Release 构建。

## 一句话结论

JPEG 解码器本身能快约 **11%**（纯 C 持久句柄 J1 直接调用 libjpeg-turbo 3.0.3），
但全库建库端到端收益只有 **约 1% wall / 2.17% CPU**，未过 `<5%` 门禁；
**EXP-S0B 已封项，J1 不进入产品实现。** 本分支保留其源码、数据与复现脚本供后续研究。

## 保留内容

| 文件/目录 | 说明 |
| :--- | :--- |
| `hybrid_search/`（分支改动） | C 层开环剖析器与 JPEG 子阶段桶 `25..28`；`IMAGE_SEARCH_C_PROF=0` 默认关闭 |
| `s0b_jpeg8_persistent.c` | J1 纯 C 持久句柄包装：动态绑定 `torchvision\jpeg8.dll`（libjpeg-turbo 3.0.3） |
| `s0b_jpeg8_persistent.dll` | 本轮构建的 Windows x64 研究模块（MinGW gcc，无新依赖） |
| `bench_s0b_single_core.py` | N=300 单核/绑核、JPEG 子阶段拆分、候选对照 |
| `bench_s0b_mixed_abba.py` | N=600 混合 PNG+JPEG、4 轮 ABBA、20 线程流水线 A/B |
| `verify_s0b_correctness.py` | 编译 J1、Gate A 正确性、异常/EXIF/合成/并发压测 |
| `s0b_jpeg_census_and_sample.py` | `F:\视频` 只读 JPEG 普查与分层样本生成 |
| `EXP_S0B_VERDICT.md` | 一页结论 |
| `results.json` / `correctness_report.json` / `single_core_results.json` / `mixed_600_abba_summary.json` | 原始汇总数据 |
| `jpeg_census.json` / `run_manifest.json` | 全库普查、环境与版本快照 |

完整原始归档（含逐轮 JSON、日志和清单）：
`F:\项目测试存档\image-search-tests\image-search_20270101-123643524_924e14130132e145b7bd4d702c01cabfffc80bc41a3d8052b4b76b1ecf7ce0f5`

改前备份：
`F:\项目测试存档\image-search-backups\image-search_20270101-123638242_c8594f78ff5aa231f60d90319cc7257b8de7d0d34dd071f993d3d2c128ad85e1`

## 关键结果

- 全库普查：25,173 个 JPEG / 75.139 GiB；DCT 1/1 46.81%、1/2 41.95%、1/4 11.12%、1/8 0.11%；
  **91.82% 像素依赖 DCT 域缩放**。
- JPEG_DECODE 子阶段（单核 N=300）：`cv2.imdecode` **98.12%**，BGR→RGB 1.57%，probe 0.27%；
  子阶段优化上限 <1.84% of JPEG_DECODE。
- J1 单核：**9.2497 s vs cv2 10.2809 s，+11.15%**；1/1 档 +12.76%；
  1/2 +12.30%、1/4 +6.26%、1/8 +6.24%。
- 关键机制：J1 优势不是减少 `tj3Init/tj3Destroy`（C 层逐张 init/destroy 与持久句柄几乎同速），
  而是绕过 OpenCV 包装、省掉 1/2、1/4、1/8 档的 BGR↔RGB 转换。
- 正确性 Gate A：N=300 300/300 零位差；74 个真实异常 74/74 安全回退；
  25 项合成矩阵、EXIF 1..8、12 个截断/损坏、20 线程 1,200 次压测均 0 崩溃 / 0 位差。
- Gate C（N=600，4 轮 ABBA）：`ΔJPEG_DECODE` 中位 **−11.25%**，`ΔPNG_core` **−0.52%**（历史
  PyTurboJPEG 的 +43% PNG 回归已消除），但 `ΔCPU` **−2.17%**、`Δwall` **−1.06%**，
  未达 Gate C（≤ −2.0%），更低于 5% 采纳线；**不进入产品**。

## 研究性风险（不要直接搬到生产）

- J1 使用**二进制验证的 libjpeg-turbo 3.0.3 / jpeg8.dll 结构偏移**，与特定 DLL 版本绑定，
  不是稳定 ABI；升级 torchvision/OpenCV 必须重新验证。
- 需要额外原生 C 绑定、线程生命周期管理和打包自检；虽然当前方案无需新 DLL，
  但维护成本高于收益。
- 全库仅约 1% wall 收益，远低于门禁；保持实验分支即可。
- 本分支的 `hybrid_search` 修改是剖析/观测代码，`IMAGE_SEARCH_C_PROF` 默认关闭；
  不要把这些改动混入正式版本。

## 复现提示

脚本保留本轮原始硬编码路径（仓库 `D:\code\新的代码\全栈图库管理器 v3.2bata\image-search`、
图库 `F:\视频`、本机 `torchvision\jpeg8.dll`），运行前按本机环境调整：

```powershell
# 仅研究环境；需要系统 gcc（本轮为 C:\mingw64）与已安装 torchvision 的 jpeg8.dll
python experiment\s0b_jpeg8\verify_s0b_correctness.py
python experiment\s0b_jpeg8\bench_s0b_single_core.py
python experiment\s0b_jpeg8\bench_s0b_mixed_abba.py
```

构建 J1 模块：

```powershell
gcc -O3 -shared -o experiment\s0b_jpeg8\s0b_jpeg8_persistent.dll `
  experiment\s0b_jpeg8\s0b_jpeg8_persistent.c
```

注意：`bench_*` 读取同目录 `current_s0b_archive.txt` 指向的原始归档；
复测请改指向自己的新归档根目录。不要修改 `F:\视频`，不要覆盖原 B0-torch/B0-trace 索引。
