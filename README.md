# 二值法粗筛 + ResNet 精排 —— 混合图库检索系统

![ImageSearchTool](docs/brand/banner.svg)

针对“相似性图像对比为主要判别依据”的本地图库，实现 **两级漏斗式检索**。
提供三种使用方式：**Web 版界面 `gui_web.py`**（现代界面，推荐日常使用）、
**tkinter 版界面 `gui.py`**（零额外 GUI 依赖，保底）与 **CLI 命令行 `main.py`**（脚本 / 自动化）。

> 🔰 **第一次使用？** 直接看 [「快速上手（给第一次使用的用户）」](#快速上手给第一次使用的用户)：
> 三种用法怎么选、下载的打包版怎么开、从源码怎么跑、首次建库要多久。

> 许可证：**AGPL-3.0-only**（GNU Affero General Public License v3.0）——见 [LICENSE](LICENSE)；
> 仓库内全部源文件头均带版权与许可声明（英文 + 中文双语，**不使用**
> `SPDX-License-Identifier:` 行），详见文末「开源协议」（2026-09-12 由 MIT 变更）。

> **最新预发行（2027-01-01）**：[`v3.5.2-beta`](https://github.com/zccored/ImageSearchTool/releases/tag/v3.5.2-beta)
> （分支 `bugfix/v3.5.2-beta-zccored-2027.01.01`）。
> 这是 **bugfix / 稳定性预发行**，不是已验证的性能优化版；当前 Release 已包含 Web 前端产物和原生 PNG 模块。
> GitHub 默认分支 `main` 仍保留稳定基线源码；v3.5.2 的修复和分盘功能以该预发行分支/Release 为准。
>
> **本机实测（2027-01-01，v3.5.2-beta 干净基线）**：`F:\视频` 扫描 **40,147** 张，去重入库 **37,952** 张；
> 完整构建 **370.05 s / 104.3 张/秒**；进程 CPU 均值 13.41 核，系统 CPU 均值 84.36%；
> GPU 均值 27.42%（峰值 96.0%）；RSS 峰值 8,444.4 MB。B0-torch 基线未修改 `hybrid_search/`；
> C 层开环剖析与 EXP-S0A 见下方「本机基准与 C 层开环剖析」。

## 最近主要更新（2026-12-18 — 2027-01-01）

- **分盘插件**：多热图源、唯一热分盘、主盘总索引、全量/增量同步、索引锁定/解锁、
  MD5/大小校验、删除原图前置保护、复制阶段进度日志与完整 CLI（`disk-split` /
  `add --use-hot-sources` / `stats --json`）。
- **v3.5.1-beta**：断点特征检查点、u16 预处理缓存、缓存/检查点签名与校验链路。
- **v3.5.2-beta**：P0-1～P0-6 正确性修复、`stream_decode` 字节预算/在途上限与及时释放、
  跨 CUDA/CPU/OpenVINO 归一化统一、严格检查点/缓存签名、多进程瓦片槽位与故障重试、
  PNG 解压预期值保护、`db_root` 修复、CLI 默认值修复。
- **格式与界面**：BMP 文件头快速探测 + OpenCV 快速/域缩放解码；GUI 左侧参数页纵向滚动；
  OpenVINO iGPU 后端与 `auto` 选择；CLI 分盘/多热图源/JSON 输出补齐。
- **发布与打包**：v3.5.2-beta 由 GitHub Actions 自动构建；CI 现场构建 `frontend/dist` 与
  `_pngfast.cp312-win_amd64.pyd`，打包后强制自检，缺失任一项即失败。
- **本机基准与剖析（2027-01-01）**：B0-torch 干净生产基线 370.05 s；C 层开环
  B0-trace（未提交插桩）385.19 s、索引逐项一致；EXP-S0A 封项：随包 libdeflate 已是本机
  最快的无损 zlib 实现（1,692.3 MB/s），没有替换方案。
- **PRE_DOWNSCALE 候选集（2027-01-01 全量复跑）**：触发 **5,022 张，全部为 PNG**；
  源文件 40.272 GiB；当前阶段 **714.636 s / 10.95% of Worker**；逐图清单已保存。
- **明确未包含**：无序解码、GPU 预处理流、PNG RGB/SIMD 旁路、异步检查点、同大小预去重、
  `Config.prep` 默认改为 `torch` 等纯性能实验均未进入本版；本版不宣称整体建库提速。

## 历史版本：v3.5.0-beta 更新摘要（2026-10-31）

> 历史分支：`perf/v3.5.0-beta-zccored-2026.10.31` · v3.5.0 的旧性能数据仅作历史记录，当前版本口径见 README 开头。

- **CPU/GPU 双路同源**：新增 `hybrid_search/prep_torch.py`，CPU 与 GPU 共用同一套
  `Resize(256, bilinear, antialias) + CenterCrop(224)` torch 算子；两路特征余弦 **0.9999997**。
- **批量 GPU 预处理**：解码线程只交原始 RGB，由单线程在 GPU 上批量 resize/crop，
  单图预处理尾段 **17.9 ms → 3.69 ms**；`forward_rgb` 预分配 `[n,3,224,224]` 并逐张 `copy_`，
  替代 `torch.stack` 256 个 GPU 张量（52 ms → 6.4 ms）。
- **实测**：10k 张 **−14.3%** 墙钟；全量 37,682 张 **408.96 s → 334.13 s（−18.3%）**，
  吞吐 92.1 → 112.8 img/s，GPU 利用率 10.3% → 26.3%。
- **索引语义**：`prep` 写入 meta 并纳入 fatal 校验（旧索引缺键按 `cpu` 处理）；
  `add/add_tiles` 自动对齐，避免新旧行混空间；白化侧车与瓦片查询侧同步修正。
- **界面/CLI**：新增「预处理实现(cpu/torch)」「GPU 批量预处理张数」；`--prep` / `--prep-batch`。

## v3.5.2-beta 更新摘要（2027-01-01）

> 分支：`bugfix/v3.5.2-beta-zccored-2027.01.01` · 本次改动为 bugfix / 稳定性预发行，不是已验证的性能优化版。
> 完整说明见 [v3.5.2-beta Release](https://github.com/zccored/ImageSearchTool/releases/tag/v3.5.2-beta)。

- **P0 正确性**：混合批次检查点、`extract_batch` 归一化、跨 CUDA/CPU/OpenVINO 归一化、
  多进程瓦片 `min_side` 槽位、瓦片前向故障重试、PNG 解压预期值上限保护均修复。
- **内存防崩**：`stream_decode` 增加字节预算与在途上限，及时释放解码字节、原始 RGB、
  张量和 GPU 中间结果；保留队首防死锁路径。
- **检查点/缓存签名**：`FeatureCheckpoint` 增加 `norm_contract` / `norm_on_gpu` 严格校验；
  `TorchPrepCache` 升级到 v3；旧检查点/旧缓存不会静默混用。
- **分盘插件**：支持多热图源、唯一热分盘、全量/增量同步、锁定/解锁、MD5/大小校验、
  删除原图前置条件保护、复制阶段进度与完整 CLI（`disk-split`、`add --use-hot-sources`、
  `stats --json`）。
- **明确不包含**：纯性能实验（无序解码、GPU 预处理流、PNG RGB/SIMD 旁路、异步检查点、
  同大小预去重、`Config.prep` 默认改 `torch`）已回退；本版不宣称整体提速。
  已知历史测试失败与未运行脚本见发布说明。

## 目录结构

```text
image-search/
├─ main.py                  CLI 入口（build/add/search/whiten/tiles/stats…）
├─ gui.py                   tkinter 界面（零额外 GUI 依赖）
├─ gui_web.py               Web 界面入口
├─ perfscope.py / perfwatch.py   只读图库观测仪 / 性能报告
├─ hybrid_search/           核心包
│  ├─ service.py            前端无关的唯一编排层（任务/参数/schema/事件）
│  ├─ engine.py             建库、增量、检索、融合流水线、帧追踪
│  ├─ fine.py               ResNet 抽取、并行解码、批量前向
│  ├─ prep_torch.py         CPU/GPU 同源 resize/crop 算子
│  ├─ coarse.py             二值指纹 + Hu 矩 + 融合
│  ├─ tile_index.py         瓦片索引（切块/检索/混合合并）
│  ├─ whiten.py             精排白化侧车（fit/apply/load/remove）
│  ├─ disk_split.py         分盘复制/多热图源/热分盘同步/校验与锁定
│  ├─ store.py              索引文件与 meta 读写（npz / 侧车 .npy）
│  ├─ config.py             全部可调参数
│  ├─ cli.py                CLI 子命令
│  └─ io_utils.py           读盘/解码/PNG 旁路/日志
├─ frontend/                Web 前端（Vue）
├─ docs/                    文档与历史实验资料（docs/cli.md 为 CLI 完整参考）
├─ devtools/                验证脚本（hybrid merge / parameters）
├─ branch/                  分支与交接文档
└─ perf_reports/            性能图 JSON/HTML（本地产物，不入库）
```

```
查询图片
  │
  ▼
┌─────────────────────────────────────────────────────────┐
│ 阶段 1 · 二值法粗筛（纯 CPU，毫秒级）                     │
│   灰度 → 高斯降噪 → 64×64 → OTSU 二值化                  │
│   ├ 特征 A：最大轮廓 Hu 矩（7 维，旋转/缩放/平移不变）    │
│   └ 特征 B：二值图像指纹（4096 bit 汉明距离）            │
│   两路距离按 k 近邻基准归一后加权融合                     │
│   输出：相似度 top coarse_k（默认 300）张候选             │
└──────────────────────┬──────────────────────────────────┘
                       ▼
┌─────────────────────────────────────────────────────────┐
│ 阶段 2 · ResNet 精排（语义特征）                          │
│   resnet18(512维)/resnet50(2048维) 去分类头 → L2 归一化   │
│   方式A：有全库索引 → 按行号取特征 → 余弦一次算完          │
│   方式B：无全库索引 → 仅对候选实时批量抽特征               │
│   输出：最终 top_k（默认 10）                             │
└─────────────────────────────────────────────────────────┘
```
## 快速上手（给第一次使用的用户）

### 0. 先选一种用法

| 你的情况 | 用哪个 | 怎么启动 |
| :--- | :--- | :--- |
| 想直接看界面，不想折腾依赖 | **打包版 · Web 版**（现代界面） | 双击 `ImageSearchWeb.exe` |
| 同上，但系统装不了 WebView2 | **打包版 · tkinter 版** | 双击 `ImageSearchGUI.exe` |
| 写脚本 / 批量处理 / 跑在无界面环境 | **CLI** | `ImageSearchCLI.exe <子命令>` 或 `python main.py <子命令>` |
| 想改代码 / 从源码跑 | 源码三种都行 | 见下面「三、从源码跑」 |

> tkinter 版与 Web 版**功能一致、共用同一编排层** `hybrid_search/service.py`；
> 用哪个都不影响索引内容与检索结果。

### 一、用打包版（最省事，目标机不需要 Python）

> 📦 **最新预发行**：`v3.5.2-beta`（2027-01-01）。
> Release 附件：`ImageSearchTool-v3.5.2-beta-win64-cuda.zip.001` / `.002` + `SHA256SUMS.txt`；
> 由 GitHub Actions 从 tag 构建，CI 现编 `frontend/dist` 和 `_pngfast` 原生模块，打包后自检。
> GitHub 同时提供该 tag 的自动源码 zip/tar.gz。

**先下载**：到 [Releases](https://github.com/zccored/ImageSearchTool/releases) 页下最新的打包版
（当前是 `ImageSearchTool-v3.5.2-beta-win64-cuda.zip.001` / `.002`）。GitHub 单个附件上限 2 GiB，
所以一个包拆成两卷；两卷放到**同一目录**后，用 `cmd` 合并、再解压：

```bat
copy /b ImageSearchTool-v3.5.2-beta-win64-cuda.zip.001 + ImageSearchTool-v3.5.2-beta-win64-cuda.zip.002 ImageSearchTool-v3.5.2-beta-win64-cuda.zip
```

> 两卷合计 **2,477.1 MiB**（`.001` 1900.0 MiB + `.002` 577.1 MiB）。
> **各卷的 SHA256 见 Release 附件的 `SHA256SUMS.txt`**，合并/解压前可自行核对。
> 解压得到 `ImageSearch/`。

> 📦 **从 v3.3.1-beta 起，打包由 GitHub Actions 自动完成**
> （`.github/workflows/build-release-win64-cuda.yml`）：推一个 tag 就在 runner 上
> 装 CUDA torch、现下 resnet18 权重、构建 Web 前端与原生 PNG 模块、`pyinstaller` 出三个 exe、
> 打包后自检、切卷上传 —— **本机不需要下 2.5 GB 的 torch、也不需要上传 2.4 GB**。

> 🖥️ **一个包，自己选「满血 CUDA」还是「纯 CPU」**：包里带的是 CUDA 版 torch（v3.5.2 压缩分卷合计
> 约 2.48 GB），目标机**没有 NVIDIA 显卡/驱动时会自动回退 CPU** 照常运行，只是精排慢一些。
> 想手动固定：桌面版与 Web 版都在「**建库参数**」页的「**ResNet 精排**」组里，把
> **`设备`** 设为 **`auto` / `cuda` / `cpu`**（`auto` = 有显卡用显卡、没有就用 CPU）；
> CLI 用 `--device auto|cuda|cpu` —— **换模式不用换包**。

1. 解压得到 `ImageSearch/` 目录（内含 `ImageSearchWeb.exe` / `ImageSearchGUI.exe` /
   `ImageSearchCLI.exe` 与 `_internal/`）——**整个目录一起用**，不要只拷 exe；
2. 双击 **`ImageSearchWeb.exe`** 即起窗。系统需 **WebView2 运行时**
   （Win10 1803+ 一般已内置；缺失时会提示去装 Microsoft Edge WebView2 Runtime，装完重开）；
3. 首次使用四步：**① 填图库目录 → ② 扫描图库 → ③ “全部入库并建索引” → ④ 到「以图搜图」页检索**。

> 界面只起一个**只读**本地服务、**只监听 `127.0.0.1`**，不对外网开放。

### 二、首次建库要多久（本机实测，2027-01-01）

| 场景 | 实测 | 说明 |
| :--- | ---: | :--- |
| **B0-torch 干净生产基线**（`F:\视频`） | **370.05 s / 104.3 张/秒** | 扫描 40,147 张，去重入库 37,952 张；`--prep torch --prep-batch 8 --png-decoder libdeflate --no-prep-cache --force --no-progress`；未修改 `hybrid_search/` |
| B0-torch 资源 | CPU 均值 84.36%（13.41 核）；GPU 均值 27.42%，峰值 96.0%；RSS 峰值 8,444.4 MB | 0.5 s 采样；16GB / RTX 4060 Laptop（8,188 MiB）；电源 AC 100% + 高性能方案 |
| C 层开环剖析 B0-trace | 385.19 s（相对 B0-torch +4.09%） | 插桩版本，未提交、未进入 Release；索引逐项与 B0-torch 对齐 |
| EXP-S0A PNG inflate 天花板 | 随包 libdeflate **1,692.3 MB/s / 1.517 cycles/B** | N=200 真图 IDAT，全部候选无损检测 0/200 位差；无更优替代，已封项 |

- 以上均为**本机**实测，`F:\视频` 只读参与测试，未改动；不是通用硬件基准。
- B0-torch 是干净 v3.5.2-beta 生产基线；B0-trace 的 C 层计时器和 EXP-S0A 诊断代码是
  **未提交的实验改动**，不影响正式 Release 的默认路径（`IMAGE_SEARCH_C_PROF=0`）。
- 建库期间 CPU 会吃满；**GPU 利用率不高属正常**——瓶颈通常在 CPU 解码，不在显卡。

### 三、从源码跑

```bat
git clone https://github.com/zccored/ImageSearchTool
cd ImageSearchTool

:: 1) Python 依赖（torch/torchvision 建议按 pytorch.org 选与显卡匹配的 CUDA 版）
pip install -r requirements.txt
pip install torch torchvision

:: 2) 只用 tkinter 版 / CLI，到这里就够了
python gui.py            :: tkinter 版界面
python main.py --help    :: CLI

:: 3) 想用 Web 版：再装界面依赖 + 构建一次前端产物
pip install pywebview pythonnet bottle
cd frontend && pnpm install && pnpm build && cd ..
python gui_web.py        :: Web 版界面（另需系统 WebView2 运行时）
```

> 发行包里的 `frontend/dist` 是**已构建好**的，所以打包版**不需要 Node**；
> 只有从源码跑 Web 版才需要 Node + pnpm 构建一次（改文案/配色可以不重建，见「〇·八」）。

### 四、三条硬性提醒

1. **索引里存的是绝对路径**：移动原图目录后需要重新 `build` 或同步路径；
   索引文件本身可以复制到其他盘/前缀使用，只要其中的图片路径仍然有效；
2. **关键参数必须与建库时一致**（指纹边长 / 模糊核 / Hu·指纹开关 / 白多取反 /
   归一化契约等），改了会被「参数与索引不一致」拒绝打开、需重建；
   `coarse_k` / `top_k` / 权重可随时调；
3. **默认只读图库**：索引写在独立目录（默认 `<图库根>\.gallery_index\`），
   删掉索引即回到未建库状态。只有显式启用 `disk-split` 且通过 MD5/大小/全目标校验时，
   才会按配置复制或删除源图。


## 文档快速查阅
>以下是文档快速查阅，选你想看的就行了~
>

<details>
  <summary>本机基准与 C 层开环剖析（2027-01-01，[实测]）</summary>

### 环境与口径

- 机器：15.73 GiB 内存（可用 8.88 GiB）/ RTX 4060 Laptop 8,188 MiB（驱动 610.88）；
  AC 供电 100% + 高性能电源方案；磁盘剩余 C: 158.38 / D: 245.39 / F: 51.70 GiB。
- 版本：Python 3.12.0 / torch 2.4.0+cu124 / OpenCV 4.11.0（libjpeg-turbo 3.0.3-70、libpng 1.6.43、AVX2）/
  imagecodecs 2026.8.16（zlib 1.3.2、zlib_ng 2.3.3、libdeflate 1.25、isa-l 2.32.1）。
- 随包 `libdeflate.dll`：127,843 B；MinGW GCC 13.1.0；SHA256
  `f727c6507b974461650b73fc215f37282e5df9ad24995642a553c9c5c7e7aef9`。
- 后台残留：`msedge.exe`/`cloudmusic.exe` 为 0；NVIDIA Overlay 仍有 5 个进程运行（未擅自结束）。
- 测试代码：B0-torch 为 `d6e8fac`（tag `v3.5.2-beta`）干净生产树；B0-trace 使用未提交的
  C 层开环插桩，仅供分析，不是生产版本。所有 P50/P90/Max 均按 0.5 s 遥测或 C 层采样口径注明。

### B0-torch 干净生产基线（未修改 hybrid_search）

`python -E main.py build "F:\视频" --prefix "...\b0_torch\gallery" --prep torch --prep-batch 8 --png-decoder libdeflate --no-prep-cache --force --no-progress`

| 指标 | 实测 |
| :--- | ---: |
| 扫描 / 入库 | 40,147 / **37,952** |
| 退出码 | 0 |
| wall / 内部日志耗时 | **370.05 s / 368.7 s** |
| 吞吐 | **104.3 张/s** |
| 进程 CPU | 4,963.12 s（均值 13.41 核） |
| 系统 CPU | 均值 84.36% / P50 92.1% / P90 99.2% / max 100.0% |
| 进程 RSS | 均值 2,394.19 MB / P50 2,314.8 / P90 2,933.2 / 峰值 8,444.4 MB |
| VMS 峰值 | 11,348.6 MB |
| 线程数 | 均值 45.91 / max 50 |
| 系统可用内存最低 | 1.47 GiB |
| GPU 利用率 | 均值 27.42% / P50 25.5% / P90 54.9% / max 96.0% |
| 显存峰值 / GPU 温度 / 功耗 | 2,308 MB / 54–78°C / 均值 27.34 W，max 65.83 W |

### C 层开环剖析 B0-trace（插桩，未提交）

- 实现：`png_filter_simd.c/.h` 使用 Win32 QPC + 原子累加实现 25 桶无锁计时器；
  `png_fast.py` 直绑随包 `libdeflate.dll`；默认开关 `IMAGE_SEARCH_C_PROF=0`。
- N=300 小样本门禁：逐位一致 300/300（`rgb_sha_diff=0`、`fp_diff=0`、`hu_max_diff=0.0`、
  端到端 `fine_cos_min=0.99999970`）；OFF/ON 三组中位 6.233 s / 6.243 s（+0.16%）。
- 全库：扫描 / 入库 40,147 / 37,952；wall 385.19 s（内部 383.633 s），相对 B0-torch
  +15.14 s（+4.09%，含插桩同步、逐行 QPC 和 GPU 初始温度差异）；索引 `paths_eq=True`、
  `md5s_eq=True`、`fp_bit_diff=0`、`hu_max_abs_diff=0.0`、`fine_cos_min=0.99999964`。
- 全库资源：CPU 13.47 核；RSS 峰值 8,644.2 MB；GPU 均值 25.19%；温度 63–82°C。

| Worker 阶段 | calls | total s | 占 Worker% | mean ms |
| :--- | ---: | ---: | ---: | ---: |
| JPEG_DECODE | 23,595 | 2,047.426 | 29.93% | 86.774 |
| FILE_READ | 40,147 | 855.578 | 12.51% | 21.311 |
| PRE_DOWNSCALE（>8MP） | 5,022 | 709.460 | 10.37% | 141.270 |
| PNG_INFLATE（纯 C） | 12,768 | 579.438 | 8.47% | 45.382 |
| COARSE_OTSU_HU_FP | 76,804 | 459.536 | 6.72% | 5.983 |
| PNG_CV2_FALLBACK | 2,044 | 404.274 | 5.91% | 197.786 |
| UNFILTER_PAETH（纯 C，仅 2,349 张） | 2,349 | 387.718 | 5.67% | 165.057 |
| MD5 | 40,147 | 346.146 | 5.06% | 8.622 |
| **WORKER_TOTAL** | **40,147** | **6,841.447** | **100.00%** | **170.410** |

- 路由对账：40,147 = 12,767 PNG 纯旁路 + 1,868 skip_ctype2 + 175 cv2 fallback +
  23,592 JPEG_CV2 + 1,737 去重预筛 + 8 解码失败；`png_fast` 记录
  `fallback_inflate_rc11=1`、`fallback_ctype4=151`、`fallback_ctype0=18`、
  `fallback_ctype3=4`、`fallback_depth16=2`。
- 与旧估算的纠正：撤回“2~8MP GaussianBlur 约 1,179 核秒”的旧估算；全库
  `COARSE_GAUSSIAN_BLUR` 实测 184.988 s（2.70%），非解码前排为 PRE_DOWNSCALE 709.460 s
  （10.37%）和 COARSE_OTSU_HU_FP 459.536 s（6.72%）。
- 当前版本（未插桩）仍使用 libdeflate 默认路径；B0-trace 数据只用于确定下一步优化对象。

### EXP-S0A：PNG inflate 单核可行性与天花板（N=200）

输入 160 RGBA + 40 RGB，685.33 MiB → 4,035.73 MiB；绑核 CPU 0，2 轮预热 + 7 轮正式计时；
全部 11 项 0/200 位差。

| 候选 | 中位 s | 输出 MB/s | cycles/B | vs C0_c |
| :--- | ---: | ---: | ---: | ---: |
| C0_libdeflate_zlib（随包 DLL，纯 C） | 2.3847 | 1,692.3 | 1.517 | +0.00% |
| C0_raw_no_adler32_diag（仅诊断上限） | 2.2040 | 1,831.1 | 1.427 | +8.20% |
| C0_py_ctypes_zlib | 2.4641 | 1,637.8 | — | −3.22% |
| C4_imagecodecs_libdeflate_1_25 | 2.6160 | 1,542.7 | — | −8.84% |
| C5_imagecodecs_isal_zlib | 2.7087 | 1,489.9 | — | −11.96% |
| C4_raw_libdeflate_1_25_diag（仅诊断） | 2.5785 | 1,565.1 | — | −7.52% |
| C5_raw_isal_diag（仅诊断） | 2.6238 | 1,538.1 | — | −9.11% |
| C3_imagecodecs_zlibng_2_3_3 | 3.3268 | 1,213.1 | — | −28.32% |
| C2_imagecodecs_zlib_1_3_2 | 7.1680 | 563.0 | — | −66.73% |
| C1_mingw_libz | 7.5247 | 536.3 | 4.798 | −68.31% |
| C1_mingw_libz_reuse（inflateReset） | 7.5138 | 537.1 | 4.800 | −68.26% |

- 判定：随包 libdeflate 是全部候选中最快的无损 zlib 解码器（1,692.3 MB/s）；
  AVX2 Adler-32 仅占约 7.58%；所有无损替代方案提升均为负（−5.81% ~ −68.31%）。
  **EXP-S0A 正式封项，保留 libdeflate.dll 不变。**
- 全库 B0-trace 中 PNG_INFLATE 并发均值 539.6 MiB/s，相比单核 1,692.3 MiB/s 降约 3.1×；
  全库 20 线程瓶颈更可能来自内存带宽/共享资源竞争及 JPEG_DECODE、FILE_READ、
  PRE_DOWNSCALE 等大头（[推测]），不是单核 inflate 算法。

### PRE_DOWNSCALE 候选大图（2027-01-01 19:42 全量复跑）

- 触发 **5,022 张**，**全部是 PNG**；唯一路径 5,022，分布在 1,099 个目录；
  源文件 **40.272 GiB**，解码输入 RGB **181.887 GiB**，缩放输出 RGB **42.766 GiB**；
  平均 12.96 MP，最大 90.24 MP（9395×9605），最小 8.006 MP。
- 尺寸分布：8–12 MP **2,934 张（58.42%）**、12–20 MP **1,612（32.10%）**、
  20–50 MP **436（8.68%）**、50–100 MP **40（0.80%）**、≥100 MP 0 张。
- C 层阶段 14 `PRE_DOWNSCALE`：**714.636 s / 10.95% of Worker (6,526.295 s)**；
  mean **142.301 ms** / P50 **130.901 ms** / P90 **195.820 ms** / max **998.039 ms**；
  `bytes_in` 195,299,533,773 / `bytes_out` 45,920,075,178。
- 本次临时逐图 hook（不含日志写开销）测得纯 resize **655.373 s**，mean 130.5 ms /
  P50 121.0 ms / P90 174.0 ms / max 940.2 ms。上一轮 B0-trace 无逐图 hook 的阶段口径为
  **709.460 s / 10.37%**；两者均有 5,022 calls。
- 逐图清单：`F:\项目测试存档\image-search-tests\image-search_20270101-194257_pre_downscale\pre_downscale_manifest.csv`
  （另有 `large_png_paths.txt`、`pre_downscale_summary.json`、`PRE_DOWNSCALE_CENSUS.md`）。
  这是下一步优化的**候选集与现状数据**，不是优化结论；当前 JPEG 大图已被 DCT 域缩放，
  不进入 PRE_DOWNSCALE。

### 回归与未运行项

- `prof_is_enabled_default == False`、`compileall -q hybrid_search devtools main.py`、
  `verify_p0_rework.py`（7/7）、`verify_cli_defaults.py`（14/14，0 漂移）、
  `verify_phase_events.py`、`verify_web_gui.py --no-window`、
  `verify_png_fast.py 500 20 150`（150/150 位差 0，旁路 125 张，7.31 s vs cv2 10.48 s = 1.43×）
  均 rc=0。
- 历史遗留未重跑：`verify_tile_flush_clock`、`verify_store` 第 8 步、`verify_service`、
  `verify_fused_rollback`，以及交互 GUI / 外部参数 / 长跑召回脚本。
- B0-trace 的插桩代码（`coarse.py`、`engine.py`、`fine.py`、`io_utils.py`、
  `png_fast.py`、原生 C/.pyd）**未 commit、未进入 Release**；正式 v3.5.2-beta 仍是
  B0-torch 的干净代码路径。

</details>

<details>
  <summary>可视化界面</summary>
  
> 小贴士：初入这个软件还不会使用CLI指令时，可以快速跟着下面的指引过一遍所有功能，再去开发属于你的工作流吧。
> 
  
<details>
  <summary>新界面（Web 版，Bu Ling~Bu Ling 好看的界面，以后可视化的主要更新中心）</summary>
与上一节**功能一致的现代化界面**：Python 侧只有一层壳 `gui_web.py`（pywebview 6 + 自建只读
WSGI），界面本体在 `frontend/`（Vue3 + Vite，本质是一个本地网页）。两套界面共用同一服务层
`hybrid_search/service.py`（命令、事件、参数取值只有这一份），所以**建出来的索引完全一样**，
随时可以切回上一节。

**怎么打开**：

```bat
:: ① 打包版（最省事）：双击与 ImageSearchGUI.exe 并列的 ImageSearchWeb.exe
ImageSearchWeb.exe

:: ② 源码运行（首次需构建前端；只改文案/配色不必重建，见下）
cd frontend
pnpm install
pnpm build
cd ..
python -E gui_web.py
```

可选参数（`python -E gui_web.py -h` 查看）：

| 参数 | 作用 |
| :--- | :--- |
| `--gallery <目录>` | 启动时预填图库根目录 |
| `--prefix <前缀>` | 指定索引前缀（留空＝按图库根推导 `<图库根>\.gallery_index\gallery`） |
| `--debug` | pywebview 调试模式（开开发者工具） |

> ⚠️ 这个 exe 只出现在用**当前打包配置**（`image-search.spec`）构建的包里；
> 2026-09-07 及更早的分发包里只有 GUI + CLI（见 `packaging_README_分发说明.txt`）。

**页面**（能力与上一节界面的操作流一致）：图片列表（✔/· 已索引标记、缩略图网格）、以图搜图
（Top-K 网格 + 命中详情 + 打开原图 / 复制路径 / 导出总览图）、去重审查（分组 + 虚拟滚动 +
批量删除 / 移动 + 报告就地更新）、参数（两页，默认值只来自 `hybrid_search/config.py`）、
日志·可视化（阶段进度 + 实时帧 + 性能图导出）；**页签行右端可切换亮色 / 暗色**（记住选择）；
双击任意命中 / 重复图 = 页内**大图对比覆盖层**（双区独立缩放与平移、成员条拖放换区、
`F11` 全屏、`Esc` 关闭）。

**运行期要求**：Windows 的 **WebView2** 运行时（Win10 1803+ 一般已内置；缺失时会提示去装
Microsoft Edge WebView2 Runtime）。界面只起一个**只读**本地服务、**只监听 127.0.0.1**，
仅暴露前端产物与缩略图 / 原图缓存；命令不经过 HTTP（走 pywebview 的 js_api，每个方法先校验 token）。

### 改文案 / 改配色：不用 Node、不用重新打包

| 想改什么 | 怎么做（文件放**包根目录**，即 exe 旁边） |
| :--- | :--- |
| 文案 | `ui_strings.json`：只写要覆盖的键（其余回落内置）；删掉该文件 = 全用内置。**窗口标题也在里面**（`app.title`，页面内不再重复显示产品名） |
| 配色 / 圆角 / 字号 | `ui_theme.css`：只写要覆盖的 CSS 变量（变量名见 `frontend/src/theme.css`）。**亮/暗两套分别写**：暗色 `:root {…}`、亮色 `:root[data-theme="light"] {…}` |
| 布局 / 交互 | 改 `frontend/src/**` → `pnpm build` → 重新发布（**只有这一档需要 Node**） |

三条路径都只碰界面：检索 / 建库 / 去重 / 参数的逻辑照旧改 Python（`hybrid_search/*`）。
维护细节见 `frontend/README.md`；分发给最终用户的说明见 `packaging_README_分发说明.txt` 第六节。
</details>

<details>
  <summary>可视化界面（日常使用推荐）</summary>

```bat
python gui.py   :: bash启动
```

界面操作流（左侧两页参数、右侧列表与检索页、底部日志/进度条）：

1. **自定义图库位置**：顶部输入框直接填目录，或点“浏览…”选择；
2. **扫描图库**：点“扫描图库”递归遍历目录内全部图片，兼容
   jpg/jpeg/png/bmp/tif/tiff/webp 等格式（“建库参数-图片格式”可增删，如加 gif），
   可选“校验可解码(慢)”把损坏文件剔除；扫描后列表显示每张的大小与格式统计；
3. **选图索引**：
   - “① 全部入库并建索引” —— 第一次使用选这个；
   - “② 仅索引勾选的图片” —— 在列表里 Ctrl/Shift 多选若干张后点它；
   - “③ 增量入库” —— 之后目录里新增的图片一键补进索引（路径+MD5 自动去重）；
   - “查验去重” —— 找出图库里“一对多”的重复图（见下）；
   - “刷新已索引标记” —— 列表第一列 ✔/· 标记哪些已在索引内；
   - 双击列表任意图片 = 设为查询图；
4. **参数微调**：两页输入控件——建库参数（指纹边长、高斯模糊核、Hu矩/指纹权重与开关、
   白多取反、ResNet 模型/设备/批大小/FP16/是否预建全库索引/去重/并行线程/图片格式），
   检索参数（粗筛候选数 coarse_k、返回数 top_k、剔除自身、索引前缀）；
   校验通过才生效，改错会弹窗提示；
5. **以图搜图**：在“以图搜图”页填/选查询图 → “开始检索”→ Top-K 缩略图网格；
   点选格子看命中详情，可一键“打开原图 / 复制路径 / 导出总览图”。
   缩略图无法生成时（超大 PNG/WebP、解码失败）会显示**占位格子**而不是直接跳过——
   保证格子与命中一一对应（点哪张就是哪张），结果区始终排满 Top-K。

</details>

### 处理过程可视化（窗口左下角面板，24fps）

建索引时，日志区左侧的“处理过程可视化”面板会实时播报数据真正在流经系统：

- **① 粗筛阶段**：每帧 = 正在处理的一张图经过
  “灰度 → 降采样 → OTSU 二值化”后的 **64×64 激活点阵**（荧光点即指纹 0/1 散点），
  画面逐帧切换表明每一张图都被实况采样；
- **② ResNet 阶段**：粗筛画面在原位被覆盖为 **16×16 采样象限图**——
  每帧 = 当前图片“中心 224×224 采样窗口”降采样成的彩色马赛克，
  对应 ResNet 真正截取做语义分析的内容；
- 两者都以 **24fps 上限** 刷新（数据源可能更快，中间帧自动丢弃、突发帧自动摊平），
  面板状态行显示当前阶段与已绘制帧数；任务结束保留最后一帧。

性能保障：数据通道是可选回调（GUI 外零开销），worker 线程只做“把一帧小图入队”；
解码/前向/进度统计全部不受影响，绘制由主线程按 24fps 节流执行，单帧绘制亚毫秒级。

> 提示：与索引几何强相关的参数（指纹边长/模糊核/Hu·指纹开关/取反）在建库后修改，
> 检索时会因“参数与索引不一致”被拒绝，需重新“① 全部入库”重建——这是防错乱设计；
> 权重、coarse_k、top_k、剔除自身等可随时微调。

### 性能图导出（可选，默认关）

“建库参数/检索参数”页各有一个开关：**索引阶段导出性能图** / **搜图阶段导出性能图**。
勾选时会弹一次“有性能损耗”提示（采样 0.4s 一次，开销 <1%，但报告占磁盘）；
任务结束即在 `perf_reports/gui_<阶段>_<时间>.html`（+同名 `.json` 原始采样）生成报告，
内容含：CPU/GPU/内存(RSS)/磁盘读写时间轴、阶段打点耗时表、参数快照。
工具栏 **📈 最近性能图** 一键打开最新报告。

配套两个内存工具：

- **🧹 释放索引内存**：清掉已缓存的索引引擎（含 mmap、LSH 表），并 `gc` +
  `torch.cuda.empty_cache()`；日志给出 RSS 回落量。
- 引擎缓存策略：同一（索引前缀 + 关键参数）只加载一次，因此**重复搜图不再重新
  加载索引**（444k 瓦片库实测：冷启动 6.2 s → 热检索 **0.47 s**）；建库前会自动
  释放缓存腾内存，索引被改写或参数变化时缓存自动失效。

  ### 局部（瓦片）索引与混合检索

整图索引只能回答“哪张图整体像它”；当查询图是**某张图的一部分**（裁切、局部、拼图一角）
时，整图会被缩到 224 而与被查图里的细节尺度错配，正确原图往往排不进来。为此增加了
**瓦片（局部）索引**：把每张图按 **512px + 25% 重叠**切成瓦片单独建索引，小图
（较短边 < 768）整块入库。

```bat
:: 建瓦片索引（与整图索引并存于 .gallery_index 下）
python main.py build-tiles "<图库根目录>" --prefix "<图库根目录>\.gallery_index\gallery_tiles"
python main.py add-tiles   "<图库根目录>" --prefix "<图库根目录>\.gallery_index\gallery_tiles"

:: 检索：tiles=只搜瓦片；hybrid=整图+瓦片合并（按原图去重、取两路较高分，返回条数遵循 top_k）
python main.py search "局部截图.png" --mode tiles  --tiles-prefix "<图库根目录>\.gallery_index\gallery_tiles"
python main.py search "局部截图.png" --mode hybrid --prefix "<图库根目录>\.gallery_index\gallery"
```

GUI 里等价操作为工具栏 **④ 子图索引(512 切块·建/增量)**，检索页有
**整图 / 局部 / 混合** 三种模式单选（混合模式首次会提示性能损耗）。

要点：

- **查询侧也会切块**：从索引 meta 恢复建库协议（缺省长边 ≥768 时切块），
  缩放后的查询使用对应坐标切块。全库瓦片 × 全部查询块做有界分块余弦评分，
  按原图取最大分，不再使用 LSH 桶截断或指纹硬过滤；小查询退回单块。
  `--cand lsh/coarse` 仅保留兼容，实际也走全覆盖评分；`--lsh-*` 不再改变召回。
  `coarse_k` 仍影响整图检索，不再限制瓦片原图数量；瓦片输出由 `top_k` 决定。
  全覆盖是已有特征的精确排名保证，不代表任意小裁切都能匹配语义。
  **旧索引可直接使用，无需重建**；运行中的程序需重启以载入修复。
- **结果带命中框**：命中项返回命中框（缩略图叠加红框），详情栏显示
  `命中框 (x0,y0)-(x1,y1)`；命中类型标注 `局部 / 整图 / 双`。
  > ⚠️ **已知偏差**：长边 >2560 的 JPEG 解码时会做域缩放（1/2、1/4、1/8，见
  > 「硬件利用与基准」），库内框存的是**缩放后坐标系**，而 GUI 用文件名义尺寸换算
  > → 这类图（本图库实测占 **53.2%**）的红框会按 1/2 或 1/4 偏位；长边 ≤2560
  > 的图不受影响。**检索本身不受影响**（查询图走同一条解码路径，尺度一致）。
  > 自检脚本：`devtools/verify_tile_index.py`，详见「已知问题」。
- **历史性能（旧 LSH 路径，非当前召回口径）**（约 44.4 万 块瓦片库、RTX 4060 Laptop）：索引加载 **0.71 s**；首个查询含
  ResNet 模型加载 + LSH 建表（~1.9 s）合计 **2.2 s**，引擎常驻后 **~1 s / 次**；
  全量建库 约 4 万 张 → 约 44.4 万 块耗时 **1843.5 s（21.7 张/秒 · 241 块/秒）**；
  靶子用例（整图横切 ~24% 高度）Top1 命中原图、余弦 **0.9987**、
  命中框 (1045,384)-(1557,896)。

### 查验去重（找“一对多”重复图）

工具栏“查验去重”按钮：先问一次近似阈值（默认 2%，可调 0.2%~20%），然后扫描当前
图库并弹出审查窗口。两类重复分开标注：

- **完全重复**：文件内容 MD5 相同（字节一致），删哪张都不损失画质；
- **近似重复**：64×64 二值指纹汉明距离 ≤ 阈值（重编码/缩放/换格式/加水印），
  组内显示每张与“保留候选”的汉明距离与 ResNet 余弦，便于人工判断。
  阈值别开太大：4%~10% 会把画师“差分图”（A-01…A-14 这类刻意近似变体）也并组。

速度来自复用索引：已入库图片的 MD5/指纹/特征直接从索引读（不重新解码），
只有未入库文件才读盘解码；条带（band）阻塞 + 汉明复核把比对从 O(N²) 降到
近线性。历史 v3.5.0 实测（42,414 张，2% 阈值）：89s 出结果，6,899 组 / 23,906 张 /
可释放 72.9GB，峰值内存 115MB；当前版本未重复该口径。命令行只读版：
`python devtools/dedup_scan_real.py <图库根目录>`。

审查窗口（每组第一张为默认“保留候选”：像素最多 → 体积最大 → 最新）：

| 操作 | 说明 |
| :--- | :--- |
| 点击成员行 | 切换 ☑/☐（☑ = 将被处理） |
| 点击组标题行 | 该组“保留最佳、其余全选/全不选”切换 |
| 每组保留最佳，其余全选 | 一键把所有组标记为“留一张、删其余” |
| 仅选完全重复(字节相同) | 只勾选字节一致的副本，最保守 |
| 一键选中：MD5相同且未入库 | 入库的那份是“正本”，只勾选未入库的字节级副本（最安全的清理）；命中常散落在几千组里，选中后会自动切到“只看含勾选的组” |
| 显示组数 | 大报告默认只列空间最大的 500 组（可切 100/1000/全部） |
| 只看含勾选的组 | 只显示有勾选的组（忽略显示组数上限），便于核对一键选中的结果 |
| 删除选中(回收站) | 移入 Windows 回收站（可还原）；不做不可逆删除 |
| 移动到… | 选择目标图库位置，保留相对目录结构，重名自动加后缀 |
| 同步从索引移除… | 默认勾选：删除/移动后立即重写索引剔除这些条目（整图 + 瓦片） |

> 缩略图性能：实测 24~27MP 的 JPEG 单张解码约 120ms（熵解码占主导，JPEG 的
> `draft` 降采样只能省一半），若在主线程解码会直接卡死界面。因此改成
> **磁盘缩略图缓存 + 后台线程解码**：缓存写在 `<索引目录>/thumbs/<前2位>/<md5>.jpg`
> （96px，约 5KB/张，同一内容多份副本共用一张），命中后每张读取 <2ms；
> 未命中的交给 3 个后台线程解码（界面不阻塞），失败行显示“无预览”占位图；
> 滚动停住 2.5s 后自动释放显示范围以外的缩略图（实测持有 164 → 61 张、
> 内存回落）。实测 2.4 万行窗口：**构建 0.5s、冷启动首屏 0.7s 填满、
> 二次打开 <0.1s、浏览内存 ~110MB**。

### 大图对比预览（双击任意一行）

双击审查窗口里的任意一行（组标题也行）打开对比窗：

- 黑底窄边框、可 **F11 无边框全屏**；左/右两个展示区各放一张图，**各自独立缩放**
  （滚轮以光标为锚点、中键拖动平移、双击复位）；缩放用**分层采样源**（适应画布的
  预览层 / 1/4 / 1/2 / 原图，只允许向下采样），交互中用 BILINEAR、停手 200ms 后
  自动补一帧 LANCZOS——实测 24MP 图 **稳态缩放 ~22ms/次、高质量重绘 ~8ms/次**
  （优化前 150ms+/次）；
- 最右侧是**当前组的纵向小图栏**（约 296px 宽，滚轮/滚动条可滑动），每张小图带
  **复选框，与审查窗口的勾选双向联动**；信息分四行完整显示：文件名 / 尺寸·体积 /
  汉明·余弦 / 字节相同·已入库；
- 单击小图 → 载入左展示区；把小图**拖到左/右任意展示区**，或把左区的图
  **拖到右区**（右区作为临时对比槽）；拖动时目标区边缘高亮，跟随光标的
  小缩略图指示拖动内容；
- 单击某个展示区 → 该区成为“活动图”（边框高亮，小图栏对应项同步高亮）；
- **Esc**：全屏时先退出全屏，再按一次关闭**所有**对比预览窗。

> 安全设计：组内“链式传递”（A~B~C 但 A 与 C 不相似）会在组标题标 ⚠ 并在
> 删除确认里单独计数；删除数量 >500 张时也会额外提醒先小批量试。
> 缩略图只解码当前可见行（实测 2.4 万行窗口 2.8s 打开、内存 115MB）。
>
### 预处理缓存（L2 内存 + L3 磁盘）：解决“CPU 喂不饱 GPU”
>相关实测数据见上面「本机实测」与「本机基准与 C 层开环剖析」；旧 v3.5.0 的 860 张/秒等数据不再作为当前版本承诺。
>

- 开关：`cfg.prep_cache=True`（默认）、CLI `--no-prep-cache`、GUI 建库参数页
  「启用预处理缓存(重复建库更快/占磁盘)」。当前 `Config.prep="cpu"`（默认）、
  `prep_cache_dtype="u16"`；CPU 路径使用 `<索引目录>/prep_cache/`（PNG 无损，
  约 53 KB/张量输入），torch 路径使用 `prep_cache_torch_u16/` 等独立目录
  （u16 约 301 KB/张，v3.5.1 数据；fp16 同体积，fp32 约 602 KB/张）。
  缓存体积随预处理路径和 dtype 不同，删掉对应目录即清空。
- 生效场景：**重建整图索引、改参数重算、build-fine、重复图查验**（后两者也走缓存）。
  首次全量建库仍需完整解码（这是填充缓存的唯一代价，并增加首次写入 IO/CPU）。
- 瓦片索引另需一次整体解码（要 512px 瓦片，无法用 224 裁剪复用），暂未纳入缓存。
- 缓存签名已加入归一化契约。v3.5.2 中 `TorchPrepCache` 为 **v3 签名**，
  旧 v2 缓存自动 miss；`FeatureCheckpoint` 增加 `norm_contract` / `norm_on_gpu`
  严格校验，旧检查点不会静默复用。
- 复现脚本：`devtools/verify_prep_cache.py`、`probe_cpu_cost.py`（单张成本分布）、
  `probe_pipeline_split.py`（生产/消费端占比）、`probe_decode_threads.py`（线程扩展性）、
  `probe_cache_exact.py`（缓存格式选型）。

### 索引存储格式：~npz~ 与“侧车 .npy”

- ~旧格式 `<前缀>.coarse.npz / <前缀>.fine.npz`：npz 成员**无法 mmap**，
  打开时必须整体解压进内存（历史实测：444k 瓦片库 3.1 s / 常驻 +1.18 GB）。~
- 新格式（侧车）：大数组拆成可 mmap 的 `.npy`
  （`paths/md5s/hu/fp/boxes/hu_stats/fine/fine_paths`），meta 里标记
  `"storage": "sidecar"`，按需 mmap；读取异常或行数不符时自动回退旧 npz。
  旧版本 444,189 块瓦片库的 0.71 s / +76 MB 数据属于历史记录，不再作为当前版本基准。
- 就地转换已有索引：

```bat
python main.py compact --prefix "<图库根目录>\.gallery_index\gallery_tiles"
python main.py compact --prefix "<图库根目录>\.gallery_index\gallery"        :: 幂等
python main.py compact --prefix <前缀> --delete-legacy                 :: 顺手删旧 npz
```

  GUI 里等价按钮为工具栏 **⏩ 优化索引存储**（同时处理整图与瓦片两套索引，
  旧 npz 默认保留可回退）。新建索引用 `--fast-load`（或“建库参数”页
  “新索引用侧车 .npy 存储”勾选）直接写成新格式。



## 只读图库观测仪 perfscope.py（不写图库）

在不改动图库任何文件的前提下，扫描档案、分层抽样实测解码效能、
做一次小样本融合建库并采样 CPU/GPU 时间轴，最后生成 HTML“图纸报告”：

```bat
python perfscope.py <图库根目录>                 :: 全流程（扫描档案缓存后可秒复用）
python perfscope.py <图库根目录> --scan-only     :: 只做档案分布
python perfscope.py <图库根目录> --no-fused      :: 跳过 GPU 时间轴
python perfscope.py <图库根目录> --rescan        :: 强制重扫（忽略缓存）
```

报告含：真实格式/分辨率档/大小档/解码档位分布、按(格式×分辨率档)的实测解码
耗时矩阵与 16 线程折算吞吐、融合建库期间 CPU%/GPU%/显存/img/s 时间轴折线，
以及数据驱动的修改建议（只出方案，不自动改动）。中间产物全部写在工作目录
`perf_reports/`（含 `scan_cache_*.json`，同图库二次观测直接复用，秒级进入采样）。

## 与 img_server 的自动交接（下载完成 → 增量建库）

img_server（下载方）完成下载与哈希校验后，在其 UI 按按钮：
先弹出**交接方案**勾选框（整图增量 / 子图(瓦片)增量，默认都勾选）→ 写 `request_*.json`
→ 启动过渡进程 → img_server 及上级主程序退出 → 自动打开本管理器并**按勾选的方案
顺序增量建库**（整图在前、子图在后；校验 + 路径/MD5 去重，全程可视），完成后写
`result_*.json` 回审计目录。

- **交接方案（request 的 `modes`，schema v2）**：

  | `modes` | 做什么 | 产出 |
  | :--- | :--- | :--- |
  | `["full","tiles"]`（缺省 / 老请求 / 两个都勾） | 整图增量 → 子图瓦片增量，顺序连做 | `<图库根>\.gallery_index\gallery.*` 与 `…\gallery_tiles.*` |
  | `["full"]` | 只做整图增量 | 只有 `gallery.*` |
  | `["tiles"]` | 只做子图瓦片增量 | 只有 `gallery_tiles.*`（首次会自动切块构建 512px） |

  两边都没勾 / 选了「暂不处理」/ 直接关窗 → img_server 不发起交接，改为把本批落盘
  信息暂存为 `<管理器目录>\handoff\pending_<时间戳>.json`，并在其「未处理项目」列表
  里提供**立即交接**与红 × 删除（pending 文件由 img_server 侧读写，本程序不读不写）。
- **img_server 侧第二十轮起会自己打理这些文件**（本程序无需任何配合）：
  重开交接弹框时**回读** `result_*.json`（顶部「最近一次交接结果」+ 历史下拉 + 未处理列表每行的结果标注与
  「查看结果」明细），未处理列表支持**分页**（每页 20）与多词 **搜索**；`pending_*.json` 按
  **TTL 30 天 / 上限 200 条**自动清理（另有「清理过期」按钮），只动 pending 与崩溃残留的 `*.json.tmp`，
  不碰 `request_*.json` / `result_*.json` / 图片。
- 协议全文：`docs/HANDOFF_PROTOCOL.md`
- img_server 侧接入需求（可直接交给对方智能体）：`docs/img_server_接入需求.md`
- 本侧组件：
  - `handoff_launcher.py`：过渡进程（等待 img_server 退出 → 打开 GUI）
  - `hybrid_search/handoff.py`：request 校验 / modes 归一化 / 图库根自动定位 / 增量执行 / result 回写
  - GUI 自动模式：`python gui.py --auto-handoff <request.json>`
  - CLI 无界面模式：`python main.py ingest <request.json>`（可加 `--modes full,tiles`
    覆盖请求里的方案，便于手工补做某一项）
- **图库根自动定位**：请求 roots 是图库根下的子目录（如新下载批落在
  `<图库根目录>\<子图集>`）时，自动沿祖先目录向上找到含 `.gallery_index` 的
  图库根，把新图增量并入既有索引，不会在子目录里另建一套；
  `prefix` 留空即启用该行为（详见 `docs/HANDOFF_PROTOCOL.md` §4）。
- 无参启动 GUI/CLI 行为与平时完全一致（不影响正常打开与处理流程）。
- 自检：`python devtools/verify_handoff_modes.py`（modes 归一化 / 只整图 / 只子图 /
  两个都做 / 幂等 / 子目录并入宿主 / CLI `--modes` 覆盖 / 服务层 `handoff()` 事件流 /
  `handoff_launcher.py` cli 模式端到端 / 启动器等待超时分支，共 80 项断言）。

## 〇·七、切换启动全栈图库管理器（两套程序互切）
>图库管理器相关项目详情参考https://github.com/zccored/Library_Manager_zc_cored
>这里的作用仅为程序间信息传递上下交接、互切、建表等相关作用
>
工具栏第 4 行的 **“⇄ 切换启动：全栈图库管理器”** 按钮用于与本管理器
互切：img_server 侧按钮是“关全栈管理器 → 打开本管理器”，本按钮是反向的
“关本管理器 → 打开 `.\main.py`”。

激活门槛（任一不满足 → 按钮禁用，旁边给出原因）：
1. **建库/检索等后台任务运行中**（busy）→ 禁用，任务结束自动恢复；
2. 绝对路径下必须真实存在 `…v3.2bata\main.py` —— 本管理器作为**独立数据包**
   分发到其它位置/机器时路径上不存在该文件，按钮保持禁用；
3. **内容哈希校验**：main.py 的 SHA256 必须与本包 `peer_manifest.json`
   登记的白名单一致（当前为 2026-08-08 版 `1E0E1A5F…F6F77`）。
   内容被改动/被植入后门 → 哈希矛盾 → 禁用并显示新旧哈希；
   官方升级后可点 **“校验/信任…”** 人工核对后重新登记（登记留痕时间）。

实现：`peer_launcher.py`（校验/登记/独立进程启动；`python peer_launcher.py
check|register|launch` 可命令行调用）+ GUI 按钮。目标用 **python.exe + 独立
最小化控制台**启动（**不能用 pythonw**：全栈管理器每秒刷新 GPU 性能、内部
反复 spawn nvidia-smi 等控制台子进程，无控制台的父进程会导致窗口每秒弹窗
抢前台；也不能把控制台完全隐藏，实测会卡住其 Qt 主窗口）；2 秒存活探测
通过后才关闭本程序；启动失败会保留本程序并给出 stderr 尾部原因。
main.py 启动后会弹**启动确认框**（人工点击后才进主程序）——属预期，
点确认即可；此前把等待该确认误判为“卡死”的形态（SW_HIDE）勿再使用。
</details>



<details>
  <summary>CLI命令行快速开始</summary>

> 完整 CLI 参考（全部子命令、分盘/多热图源、JSON 协议、流水线示例）：
> [docs/cli.md](https://github.com/zccored/ImageSearchTool/blob/bugfix/v3.5.2-beta-zccored-2027.01.01/docs/cli.md)（v3.5.2 分支）

## 一、快速开始（5k 张模拟测试）

```bat
:: 1) 装依赖（精排需要 torch/torchvision，CUDA 版命令去 pytorch.org 生成）
pip install -r requirements.txt
pip install torch torchvision

:: 2) 生成 5000 张模拟图库 + 60 张查询（近重复分组，文件名带 g<组号>）
python make_test_dataset.py --out ./test_data --db 5000 --per-group 8 --queries 60

:: 3) 构建索引（粗筛 + ResNet18 全库特征；4060 笔记本约 20~40 秒）
python main.py build ./test_data/db --prefix ./test_data/gallery

:: 4) 以图搜图（输出 Top-10，可保存总览图）
python main.py search ./test_data/queries/q_g00000_v0.jpg --prefix ./test_data/gallery
python main.py search ./test_data/queries/q_g00000_v0.jpg --prefix ./test_data/gallery --save top10.png

:: 5) 批量召回率评估（验证系统效果）
python main.py eval ./test_data/queries --prefix ./test_data/gallery

:: 6) 索引信息
python main.py stats --prefix ./test_data/gallery
```

> 查询图 q_g00000_v0 的真实“答案”是 db 里所有 `img_g00000_*`；
> Recall@k 越高说明粗筛没漏、精排排得越准。

## 二、换成你自己的图库

```bat
:: 首次
python main.py build D:\我的图库\壁纸 --prefix E:\index\wallpaper --model resnet18

:: 之后陆续有新增图片
python main.py add  D:\我的图库\壁纸\2025-06新增 --prefix E:\index\wallpaper

:: 只建粗筛（不预构建 ResNet，省内存，查询时对候选实时抽特征）
python main.py build D:\我的图库 --prefix E:\index\gallery --no-store-fine

:: 之后想补全库精排索引
python main.py build-fine --prefix E:\index\gallery
```

## 三、子命令一览

| 子命令 | 作用 |
| :--- | :--- |
| `build <图库目录>` | 从零建索引（粗筛必建；默认同时预构建 ResNet 全库索引） |
| `add [新增目录]` | 增量入库；`--use-hot-sources` 合并扫描全部热图源；路径/MD5 重复都会跳过 |
| `build-fine` | 给已有粗筛索引补建/重建 ResNet 全库索引 |
| `whiten` | 生成/重建精排白化侧车（ZCA/PCA，免重建） |
| `build-tiles <目录>` / `add-tiles <目录>` | 瓦片(局部)索引全量/增量 |
| `search <查询图>` | 两级检索，Top-K 输出（终端表格 + 可选 PNG 总览 + JSON） |
| `eval <查询目录>` | 批量召回率：粗筛窗口命中率 + 最终 Recall@1/5/10 |
| `ingest <request.json>` | 处理 img_server 交接请求，自动增量入库 |
| `stats` | 索引统计（支持 `--json`；**也接受 feature 参数**，用于对非默认解码器建的索引显式声明基准） |
| `compact` | 旧 npz 索引 → 侧车 `.npy` 快载格式（`--delete-legacy` 删旧文件）；**不做参数一致性校验**（只转存储格式），因此不需要 feature 参数 |
| `bench <目录>` | 硬件吞吐基准：粗筛/精排/检索延迟实测（接受 feature 参数） |
| `disk-split`（别名 `split`） | 分盘插件：状态、配置图源/多热图源/热分盘、同步、索引扫描；支持 `--json` |

## 四、关键参数（都有 CLI 开关，`python main.py search -h` 查看）

| 参数 | 默认 | 说明 |
| :--- | :--- | :--- |
| `--prefix` | `./gallery` | 索引前缀，产出 `<前缀>.meta.json` 与侧车 `<前缀>.paths.npy` 等（旧 npz 仍可读取） |
| `--coarse-size` | `64` | 二值指纹边长（64=4096bit/张；尺寸需和建库一致） |
| `--blur` | `5` | 二值化前高斯模糊核（奇数） |
| `--no-hu / --no-fp` | 都开 | 关掉 Hu 矩 / 二值指纹这一路特征 |
| `--hu-weight / --fp-weight` | 0.35/0.65 | 两路粗筛距离的融合权重 |
| `--invert-binary` | 关 | 白像素过半时取反（适合白底内容多、极性不一致的图库） |
| `--model` | `resnet18` | resnet18/34/50/101/152；重语义精度可选 resnet50 |
| `--device` | `auto` | auto=有 CUDA 用 GPU；可强制 cuda/cpu |
| `--no-fp16` | FP16 开 | GPU 上关掉半精度 |
| `--no-store-fine` | 预构建 | 不预构建 ResNet 全库索引 |
| `--coarse-k` | `300` | 粗筛候选数（越大召回越稳、精排越慢） |
| `--no-dedup` | MD5 去重 | 关闭内容去重（大图库全量 hash 有 IO 开销） |
| `--workers N` | `0` | 粗筛特征并行线程：0=自动(≤8)，1=串行 |
| `--decode-workers N` | `0` | 精排解码/预处理并行线程：0=自动(≤8)，与 GPU 前向重叠 |
| `--torch-threads N` | `0` | torch 推理线程：0=默认（多数 CPU 上 1 线程最快） |
| `--png-decoder` | **不覆盖**（用 `Config` 的 `libdeflate`） | PNG 解码器：`libdeflate`（默认；自建 inflate + SIMD 反滤波，实测比 cv2 快）；`cv2`=OpenCV 捆绑 libpng；`imagecodecs`；`pillow`（安静较慢）。**留空＝不覆盖 Config**，保证 GUI / Web / CLI 建出的索引参数一致、可互相打开 |
| `--fast-load` | **不覆盖**（用 `Config` 的 `True`） | 新索引写成侧车 `.npy`（可 mmap，默认开）；**只有显式传参才覆盖**，避免 CLI 悄悄写回旧 npz 格式 |
| `--limit N` | 无 | 只处理前 N 张（冒烟测试） |
| `--no-exclude-self` | 剔除自身 | 查询图正好在库里时，是否把“自己”从结果中剔除 |
| `--no-progress` | 开 | 关闭实时进度（默认开启，见下节） |

>`devtools/` 常用脚本：
>

| 脚本 | 用途 |
| :--- | :--- |
| `verify_tile_index.py` | 瓦片索引体检：行数/范数/框合法性/内容复核/去重账/命中框坐标系 |
| `verify_prep_cache.py` | 预处理缓存冷热建库对比（耗时/CPU/位一致性） |
| `bench_real_index.py` | 真实索引基准（粗筛/精排/检索延迟） |
| `probe_cpu_cost.py` · `probe_pipeline_split.py` · `probe_decode_threads.py` | 单张成本分布 / 生产消费占比 / 解码线程扩展性 |
| `watch_running_build.py` | 非侵入观测正在运行的建库进程（读速/CPU/内存 → 张·块每秒） |
| `make_brand_svg.py` | 生成品牌图 SVG（banner / social / logo / icon），确定性输出、可复现 |
| `verify_stderr_filter.py` | libpng 噪音过滤的"吞噪音/透告警"回归验证 |

## 五、索引进行到哪一步？（融合建库实时进度）

需要 ResNet 全库索引时，系统走 **融合建库**：每条解码流水线把一张图解码一次，
**同时**产出二值指纹（粗筛）与 ResNet 输入张量，CPU 解码与 GPU 前向全程并行；
进度条报告单一融合阶段（decode+粗筛+精排作为一个整体），显示
当前计数/总数、百分比、张/秒、预计剩余时间（ETA）。

**GUI**：底部进度条实时推进，状态栏显示类似
`粗筛+ResNet 融合提取(单遍解码)：1,234/4,940 张（25%）| 812 张/秒 | 预计剩余 4m 12s`；
左下角可视化面板先回放 **① 二值点阵**帧流，播完后原位覆盖 **② ResNet 采样象限**
帧流（各 24fps，任务完成后排队帧继续自然播完）。

**CLI**（build / add / build-fine 均支持）：
- 终端里单行原地刷新（非 TTY 时每 20% 打一行）：

```text
[阶段 1/1] 粗筛 + ResNet 融合提取（单遍解码，CPU/GPU 并行），共 <N> 张
  <已处理>/<N> 张 (xx.x%)  |  <吞吐> 张/秒  |  预计剩余 <ETA>
```

- 不需要进度输出可加 `--no-progress`。

> ETA 按当前实测吞吐估算（前 0.1s 内显示 `--`）；阶段一旦卡住（解码大图、
> 磁盘慢），张/秒会掉下来、ETA 相应拉长——可用于判断“正常慢”还是“卡死”。

## 六、硬件利用与基准（bench）

融合建库的设计要点（“CPU/GPU 谁也别空等”）：

- **单遍解码**：同一张图只读盘一次、解码一次（过去粗筛灰度一遍 + ResNet
  RGB 一遍 = 双倍 IO 与解码）；解码线程里顺带算完 OTSU/Hu/指纹，
  主线程按批把张量送 GPU——**不再有“粗筛阶段 GPU 空转”**；
- **解码器域缩放（JPEG 大图关键）**：真实照片（12MP+）JPEG 解码不再全尺寸
  解出，解码器直接输出 ~2048 最长边（采样域 1/2/1/4/1/8 缩放），降低大图
  解码成本；具体耗时随图库和硬件变化，旧版 52ms → 31ms 数据仅作历史参考；
- **PNG 解码**：当前 `Config.png_decoder` 默认 **`libdeflate`**（自建 inflate +
  原生反滤波；`cv2` / `imagecodecs` / `pillow` 作为可选备选）；坏文件有
  `png_fast` 预期值上限保护和自动回退。旧版以 cv2/libpng 为主时的解码对比数据
  属于历史记录（v3.5.0 等），不作为当前版本默认口径；
- **解码线程供给**：GPU 场景自动放宽到 ≤20 线程（解码/熵解码每张单核，
  20 核机器全核供给）；CPU-only 场景自动 8 线程（与前向平衡）；
- **cudnn.benchmark**：GPU 场景自动开启，固定输入尺寸下挑选最快卷积内核；
- **纯粗筛**（`--no-store-fine` / `build-fine` 补库）仍走各自单阶段最短路；
- **查库快**：全库特征常驻内存，粗筛扫描与精排打分都是整段向量化运算。

内置基准命令实测你的机器（自动建临时索引，测完自删）：

```bat
:: 粗筛吞吐 / 检索延迟 / ResNet 吞吐一次全测
python main.py bench D:\我的图库\壁纸 --limit 500 --fine-sample 64
```

> 当前 v3.5.2-beta **没有同条件全库 A/B 提速结论**；上面的 348 张/秒、1,082 张/秒、
> 87 张/秒以及 2026-09-28 的 145.4 张/秒等数字属于旧 v3.5.0/旧硬件口径，
> 已从当前性能承诺中移除。需要本机数据时请直接运行 `bench`。
> 本次本机 B0-torch / B0-trace / EXP-S0A 数据见 README 开头「本机实测」与
> 「本机基准与 C 层开环剖析」。
> 想快速安装/升级 CUDA 版 torch，可用国内镜像直链（cu124 示例）：
> ```bat
> pip install ^
>   https://mirrors.aliyun.com/pytorch-wheels/cu124/torch-2.4.0+cu124-cp312-cp312-win_amd64.whl ^
>   https://mirrors.aliyun.com/pytorch-wheels/cu124/torchvision-0.19.0+cu124-cp312-cp312-win_amd64.whl ^
>   --extra-index-url https://mirrors.aliyun.com/pypi/simple/
> ```
> 版本号/平台需匹配（cu121/cu124、cp312、win_amd64），到
> `https://mirrors.aliyun.com/pytorch-wheels/<cu版本>/` 目录下核对文件名。

## 七、内存与规模预估（对照你的 16GB / 4060 Laptop）

| 规模 | 粗筛索引 | ResNet18 全库(512维 fp32) | ResNet50 全库(2048维) | 建议 |
| :--- | :--- | :--- | :--- | :--- |
| 5k 张 | ~3 MB | ~10 MB | ~41 MB | 全开，GPU 建索引 ~15s |
| 10 万张 | ~65 MB | ~192 MB | ~0.8 GB | 全开没问题；当前 B0-torch 使用了 37,952 条索引，峰值 RSS 8,444.4 MB |
| 200 万张 | ~1.2 GB | ~4 GB | ~16 GB | **用 resnet18** 或 `--no-store-fine`；粗筛换 faiss 二进制索引；磁盘索引分片 |

> **侧车 `.npy` 格式下这些数字是“磁盘占用”而非“常驻内存”**：数值大数组按需
> 换页（mmap），其余由系统在内存压力下自动回收；旧 npz 格式则要一次性解压
> 进内存。需要立刻腾内存时点 GUI「🧹 释放索引内存」。
> 历史 444,189 块瓦片库（粗筛 232 MB + 精排 868 MB）打开后 +76 MB 的实测属于
> 旧版本记录，不代表当前索引。

## 八、实现要点与常见问题

- **为什么粗筛用“Hu 矩 + 二值指纹”两路？**
  Hu 矩对旋转/缩放鲁棒但只描述单一最大轮廓；二值指纹保留整体明暗布局但对几何扰动敏感。
  两路融合在“形状粗筛”与“布局粗筛”之间互补，旋转类变体靠 Hu，平移/缩放类靠指纹。
- **为什么不直接用灰度直方图？** 直方图对整体光照不敏感但对内容位置完全不敏感；
  二值指纹(OTSU 自适应阈值)天然抵消了全局亮度/对比度差异，是廉价且稳定的“内容布局”指纹。
- **OTSU 会不会在极端图（纯色）上崩？** 不会——OTSU 对单峰直方图会退化为全 0/全 255，
  Hu 矩退化为零向量、指纹全 0/全 1，这类图在粗筛里自然排后，由精排兜底。
- **PNG 解码怎么选？** 默认 `Config.png_decoder = "libdeflate"`（可用
  `--png-decoder cv2|imagecodecs|pillow` 覆盖；CLI 留空表示不覆盖 Config，
  以保证 GUI/Web/CLI 参数一致）；坏 iCCP 文件刷出的
  `libpng warning: iCCP: known incorrect sRGB profile` 现在**默认被过滤**
  ——C 层 fd 2 改接管道 + 抽取线程，只吞已知噪音行、**其余原样转发**（实测一次解码
  51 行噪音被吞、1 行真实告警正常透出），避免刷屏挤占终端/日志；要完全关掉过滤加
  `--no-silence-png`（GUI 建库参数页「屏蔽 libpng/iCCP 噪音输出(推荐)」为默认勾选）；
  旧版 cv2 与 Pillow 的约 1.3× 对比和逐像素声明属于历史测试数据；当前版本请以实际
  解码器选择和 `bench` 结果为准。JPEG/WebP/TIFF/BMP 继续走 OpenCV 快速路径。
- **巨型图（几千万~上亿像素的长图/全景 PNG）怎么处理？** 支持入库检索：
  超过 256M 像素的文件跳过（防内存炸弹）；大图解码并发由 `big_decode_conc`
  钳制（默认 16，按内存余量调）；精排解码后先降采样到 ≤2048 边长再进模型，
  粗筛在 OTSU 前先降到 ≤1024；单张巨型图解码 1~3 s 属正常。预览侧：结果网格与
  重复图审查页对无法预览的图显示**占位格子**（不会丢格子/错位），超大 JPEG 会用
  `draft` 降采样解码出缩略图。
- **ResNet 特征为什么取 fc 前一层？** 那是“全局池化后、分类前”的通用视觉特征，
  比分类概率更适合做相似性度量；L2 归一化后点积即余弦相似度。
- **索引文件的路径是绝对路径**；移动原图后需重新 build/同步路径。索引文件本身可复制到
  另一前缀使用，只要图片路径仍然有效。
- **参数一致性保护**：打开索引时会校验建库时的粗筛参数/归一化契约，不一致直接报错，
  避免“用新参数查旧索引”产生错乱结果；查索引请使用与 build 一致的参数，
  只有 `--coarse-k`、`--top-k`、权重类参数可以随意调。
- **加图时精排索引怎么处理？** add 只对新增图抽 ResNet 特征并追加写回 fine 侧车；
  大规模扩展可改用 faiss/磁盘分片方案。
- **速度参考**：当前 v3.5.2-beta 未宣称整体提速；当前本机 B0-torch / B0-trace 实测见
  README 开头「本机实测」与「本机基准与 C 层开环剖析」。其他机器请用
  `python main.py bench <目录>` 测量。
- **v3.5.2 验证状态**：P0 回归 7/7、CLI 默认值 0/14 漂移、Web 无窗口验证通过；
  历史遗留的 `verify_service.py` 参数字段、旧瓦片 mock 等失败仍如实记在 Release 说明中，
  未被伪装成通过。
</details>

<details>
  <summary>目录结构</summary>

```
image-search/
├── gui_web.py                       # Web 版界面壳（pywebview 6 + 只读 WSGI；界面源码见 frontend/）
├── gui.py                           # tkinter 版界面（保底界面，零额外 GUI 依赖）
├── main.py                          # 命令行 CLI 入口
├── frontend/                        # Web 版界面源码（Vue3 + Vite；dist 不入库，随包分发）
├── ui_strings.json                  # 外置文案/窗口标题示例（放包根即可覆盖，不用重建）
├── perfscope.py                     # 只读观测仪（档案/解码效能/CPU·GPU 时间轴 HTML）
├── perfwatch.py                     # GUI 内阶段画像（索引/搜图，可选导出 HTML+JSON）
├── compare_view.py                  # 重复图大图对比窗（左右双图缩放/拖动/联动勾选）
├── handoff_launcher.py              # 与 img_server 的过渡进程（见「自动交接」）
├── peer_launcher.py                 # 「切换启动」校验/登记/独立进程启动
├── make_test_dataset.py             # 模拟图库生成器（分组近重复 + 查询集）
├── CONTRIBUTING.md                  # 代码约定（铁律/目录职责/验证命令/提交前检查）
├── LICENSE                          # AGPL-3.0（2026-09-12 由 MIT 变更）
├── peer_manifest.json               # 「切换启动」白名单哈希
├── image-search.spec                # PyInstaller 打包配置（GUI / Web / CLI 三入口）
├── docs/perf/                       # 收录的性能图（整页 PNG + 原始 HTML + 采样 JSON）
├── docs/brand/                      # 品牌图（banner/social/logo/icon，SVG 矢量 + PNG 渲染）
├── docs/HANDOFF_PROTOCOL.md         # 与 img_server 的交接协议全文
├── docs/img_server_接入需求.md       # 交给 img_server 侧的接入清单（弹框/pending/参数）
├── devtools/                        # 开发期回归/基准脚本（见下）
├── requirements.txt
└── hybrid_search/
    ├── service.py                   # **唯一编排层**：GUI / Web / CLI 共用（命令+事件）
    ├── config.py                    # 全部可调参数（Config dataclass，默认值的唯一来源）
    ├── io_utils.py                  # 图片解码/EXIF/日志/路径收集 + libpng 噪音过滤
    ├── png_fast.py                  # PNG 旁路解码（libdeflate + 原生 SIMD 反滤波）
    ├── coarse.py                    # 阶段1：二值法粗筛（Hu 矩 + 指纹汉明）
    ├── fine.py                      # 阶段2：ResNet 特征抽取（批量/FP16/归一化）
    ├── store.py                     # 索引读写（meta.json + npz / 侧车 .npy 快载）
    ├── thumbs.py                    # 缩略图磁盘缓存（96px，供重复图审查页秒开）
    ├── prep_cache.py                # 预处理缓存（重复建库跳过解码：25× 提速/省 99% CPU）
    ├── dedup.py                     # 重复图查验（MD5 完全重复 + 指纹近似重复）
    ├── tile_index.py                # 瓦片(局部)索引：切块建库 + 全覆盖分块评分 + 原图聚合
    ├── engine.py                    # 两级检索流水线 + 索引生命周期
    ├── handoff.py                   # img_server 交接：request 校验/modes 归一化/图库根定位/整图+子图增量/回写
    ├── visuals.py                   # Top-K 总览图输出
    ├── progress.py                  # CLI 双阶段进度渲染（计数/百分比/吞吐/ETA）
    └── cli.py                       # argparse 子命令
```
</details>



## 写给后续扩展（4TB / 200 万张路线）
>PS:部分已经改动，如有提议可以Issues。
>

当前实现把“正确、可验证、零重型依赖”放在第一位，天然具备的升级点：

1. **粗筛换 FAISS 二进制索引**：二值指纹打包字节可以直接喂
   `faiss.IndexBinaryFlat(4096)`，汉明距离由 SIMD 加速，200 万张单次查询亚毫秒；
   Hu 矩 7 维可用 `IndexFlatL2`。候选融合逻辑不用改。
2. **精排索引落盘分片**：已用“侧车 .npy + mmap 懒加载”（见“索引存储格式”一节），
   200 万 × 512 维 = 4GB 在 16GB 机器上按需换页即可；更大则按目录分前缀建索引。
3. **增量的工程化**：文件级状态（md5/尺寸/修改时间）落 SQLite，
   之后 add 只解码真正的增量（当前 md5 需全量读文件，属 IO 换简单）。
4. **以文搜图**：把 ResNet 换成或更改为双框架/并联 CLIP 双塔即可获得文本查询能力，检索骨架不动。

<details>
  <summary>更新日志</summary>

### 2027-01-01（v3.5.2-beta：P0/内存安全/签名/分盘 CLI；CI 补齐 Web 前端与原生 PNG）

- **P0 正确性**：混合批次检查点、`extract_batch` 归一化、跨 CUDA/CPU/OpenVINO 归一化、
  多进程瓦片 `min_side` 槽位、瓦片前向故障重试、PNG 解压预期值保护全部修复。
- **内存安全**：`stream_decode` 字节预算/在途上限、解码字节/原始 RGB/张量/GPU 中间结果释放，
  保留队首防死锁路径。
- **签名**：`FeatureCheckpoint` 增加 `norm_contract`/`norm_on_gpu` 校验；
  `TorchPrepCache` v3，旧缓存/检查点不会静默复用。
- **分盘插件**：多热图源、唯一热分盘、全量/增量同步、锁定/解锁、MD5/大小校验、
  删除原图前置保护、进度日志与完整 CLI（`disk-split` / `add --use-hot-sources` / `stats --json`）。
- **发布包补齐**：GitHub Actions 现场构建 `frontend/dist` 与 `_pngfast.pyd`，打包后强制校验；
  v3.5.2-beta Release 已包含三个 exe、权重、Web 前端和原生 PNG 模块。
- **本机基准与剖析（2027-01-01）**：B0-torch 干净生产基线 `F:\视频` 40,147 扫描 / 37,952 入库，
  **370.05 s**；B0-trace 未提交插桩版 385.19 s（+4.09%）；EXP-S0A 判定随包 libdeflate
  （1,692.3 MB/s）已是本机最快无损实现，封项。
- **未包含**：性能实验回退，本版不宣称整体提速；测试状态与旧遗留见 Release 说明。

### 2026-11-26（v3.5.1-beta：断点特征检查点 + u16 预处理缓存）

- 新增按路径复用的 512 维精排特征检查点、manifest 原子提交、CRC/SHA/stat 校验；
- 新增 u16 预处理缓存（约 301 KB/张），缓存与 fp16/fp32 物理隔离；
- 校验工具与旧索引迁移脚本；发布分支为 refactor/v3.5.1-beta 系列。

### 2026-10-31（v3.5.0-beta：CPU/GPU 双路同源 + 批量 GPU 预处理）

- **同源算子**（`prep_torch.py`）：CPU/GPU 共用 `Resize(256)+CenterCrop(224)` torch 数学；
  与旧 PIL 路径特征余弦 0.9971（不同源），与 GPU 路径 0.9999997（同源）。
- **批量 GPU 预处理**：`prep_batch>0` 时解码线程只交 RGB；`forward_rgb` 单线程批量 H2D +
  resize/crop + 一次前向，预分配 `[n,3,224,224]` 替代 stack（52 ms → 6.4 ms）。
  单图预处理尾段 17.9 → 3.69 ms；全量 37,682 张 408.96 → 334.13 s（**−18.3%**）。
- **语义保护**：`prep` 进 meta / fatal 校验 / 旧索引默认 `cpu`；`add`、`add_tiles` 自动对齐；
  瓦片查询侧白化、白化侧车缓存失效、混合检索白化守卫一并修复。
- **界面/CLI**：新增 `prep`、`prep_batch` 两个参数；GUI 打开索引时回填。
- **诊断**：`HERMES_TRACE=1` 输出轻量帧追踪（默认关，零开销）。

### 2026-10-10（打包全自动化：GitHub Actions 出包并发布）

- **打包从"本机手工"改为"runner 自动"**：推一个 tag 即触发
  `.github/workflows/build-release-win64-cuda.yml` —— 装 CUDA torch、**现下 resnet18 权重**
  （它不在仓库里，但 spec 会把它塞进包内供离线建索引）、`pyinstaller` 出 GUI/CLI/Web 三个 exe、
  打包后自检、`7z -v1900m` 切卷、建 Release 并上传。**本机不用下 2.5 GB torch、也不用传 2.4 GB**。
  仓库是 public，Actions 分钟数免费不限量。
- **`v3.3.1-beta` 由此产出**（两个分卷 + `SHA256SUMS.txt`）。
- 踩过的 CI 环境坑（都写在 workflow 注释里了）：runner 会把 `run` 块落成 `.ps1` 再执行，
  因此 **PowerShell 反引号续行会被写坏**、且 **ExecutionPolicy 会挡住 dot-source**；
  runner 控制台是 **cp1252**，spec 里的中文 `print()` 会抛 `UnicodeEncodeError`；
  清理磁盘时**绝不能删 `C:\Program Files\PowerShell`**（那是跑 step 用的 pwsh 自己的目录）。

### 2026-10-03（瓦片召回修复：LSH 桶截断 → 全覆盖评分；性能档案归档）

- **瓦片（局部）检索不再漏图**：旧路径靠 LSH 桶取候选 + 指纹硬过滤，桶外/指纹不同的
  正确瓦片会被直接丢掉。现在改为 **全库瓦片 × 全部查询块的有界分块余弦评分**，
  按原图取最大分 —— 这是**已有特征下的精确排名**，不再有桶截断带来的漏召回。
- **开关语义变化（重要）**：`--cand lsh/coarse` **仅保留兼容**，实际也走全覆盖评分；
  `--lsh-*` 系列参数**不再改变召回结果**。`coarse_k` 仍影响**整图**检索，但不再限制
  瓦片候选的原图数量；瓦片输出条数由 `top_k` 决定。
- **性能口径随之变化**（靶子库 455,175 块）：全覆盖评分进程首查约 **4.10 s**，
  引擎常驻后热查约 **0.80 s / 次**。⚠ 旧 LSH 路径的历史延迟（2.2 s 首查 / ~1 s 热查）
  **不是等正确性对照**，别拿来对比。
- **旧索引可直接使用，无需重建**；正在运行的程序需**重启**以载入修复。
- **新增 `docs/perf-plan.md`**：性能优化的**唯一事实来源** —— 每条都带本机实测数字、
  开关名与验证方式，并且**保留被证伪的假设**（附反证数据），避免以后重复踩。
  涵盖 P0/P1 已落地项（块 md5 复用 −37% wall、重复内容预过滤、归一化搬 GPU、
  批大小 64→256 −24% wall 等）、未采纳项（瓦片 tick 20→120 ms 无收益）与后续计划。
- **`devtools/` 基准/回归脚本成体系**：`ab_build_bench.py`（A/B 建库基准）、
  `bench_*.py`、`probe_*.py`、`verify_*.py`（含 `verify_tile_index.py` 瓦片索引自检）。

### 2026-10-02（交接协议 v2：整图 / 子图 可选或都做）

- **交接方案可选（`modes`，schema v2）**：img_server 按交接按钮后先让用户勾
  「整图增量 / 子图(瓦片)增量」（默认都勾），请求里写 `"modes": ["full","tiles"]`；
  本侧按 `full → tiles` 固定顺序连做，逐阶段上报进度（`fused` / `tiles`），
  result 里给出 `modes`、`stages[]`、`total_added`、`total_tiles_added`。
  schema v1 老请求仍被接受（等价于两个都做）；两边都没勾则由 img_server 侧暂存
  `handoff/pending_<时间戳>.json`（本程序不读不写）。
- **CLI 可覆盖方案**：`python main.py ingest <request.json> --modes full,tiles`
  （也接受 `--modes tiles` 手工补做子图），用于重跑或补做漏掉的阶段。
- **img_server 侧第二十轮补齐（本侧零改动）**：交接弹框现在会**回读** `result_*.json`
  （顶部「最近一次交接结果」摘要 + 历史下拉 + 未处理列表每行的结果标注与「查看结果」明细），
  未处理列表支持**分页**（每页 20 条）与多词（AND）**搜索**（可搜时间戳 / request_id / reason /
  modes / 根路径 / 结果状态）；`pending_*.json` 按 **TTL 30 天 / 上限 200 条**自动清理
  （另有「清理过期」按钮），只动 pending 与崩溃残留的 `*.json.tmp`。协议与 result 字段均未变。
- **`handoff.py` 重构**：新增 `normalize_modes()` / `mode_labels()` /
  `_stage_progress()`；`run_ingest(req, progress, modes)` 每根目录产出
  `stages[] = [{mode, label, prefix, added, build_mode, secs, total_in_index|total_tiles}]`
  （两个阶段都用 `added` 报本次新增数：整图=张、子图=瓦片块）；
  阶段边界事件（save/done）统一归到当前阶段，避免整图做完就显示"全部完成"。
- **GUI / CLI / 过渡进程同步**：结果提示形如
  `自动增量完成（整图+子图）：新增 X 张 / Y 瓦片，耗时 Zs -> <前缀>`。
- **新增 `devtools/verify_handoff_modes.py`**：modes 归一化 / 只整图 / 只子图 /
  两个都做 / 幂等 / `locate_gallery_root` 定位规则 / 子目录新图并入宿主 /
  CLI `--modes` 覆盖 / 服务层 `handoff()` 事件流 / `handoff_launcher.py` cli 模式
  端到端 / 启动器等待超时分支，共 80 项断言全绿（ALL PASS）。
  > 注意：该脚本默认把工作目录放在索引器**上一级目录**的 `_handoff_verify\`
  > （本机 `F:\` 根上有一套 2026-09 建的旧索引，而系统 TMP 在 `F:\Revit`，
  > 用系统临时目录会被祖先链定位命中并污染用例）。
- **启动器超时分支修正**：`expect_exit` 里的进程超过 `--wait` 仍未退出时，那条
  `ok:false` 的错误 result 现在写进 **request 所在目录**（img_server 的 `handoff\`），
  不再落到本程序自己的 `image-search\handoff\` —— 之前 img_server 侧看不到这条失败记录。
- **文档**：`docs/HANDOFF_PROTOCOL.md` 整体升到 schema v2（新增 §交接方案、
  §pending 暂存说明、排查清单两项）；新增 `docs/img_server_接入需求.md`（给
  img_server 侧的接入清单，含弹框 / pending 文件字段 / 启动参数）。

### 2026-09-28（合并一轮：Web 版并入主线 + 路径治理 + 全量复测）

- **Web 版与新界面一轮的改动已并入主线**（`service.py` 服务层、`gui_web.py`、`frontend/`、
  三入口打包、CLI 默认值订正、`CONTRIBUTING.md` / `docs/HANDOFF_PROTOCOL.md`）。
  合并时只出现 2 处冲突（`.gitignore` 与 `image-search.spec`），均已解决：
  `.gitignore` 取并集（本机路径 + `frontend/` 构建产物）；`image-search.spec` 的 `SRC`
  取「由 `SPECPATH` 推导 + `ISE_SRC` 可覆盖」的写法。
  验收：`compileall` 0、`verify_cli_defaults.py` **漂移 0/11**、`verify_service.py` 与
  `verify_web_gui.py`（含真窗口）**结果: 全部通过**。
- **本机路径治理**：把散落在 `devtools/*.py`、`image-search.spec`、`peer_manifest.json` 等
  已跟踪文件里的真实图库路径/仓库绝对路径清除，改由 `devtools/paths.py` 统一取值
  （优先级：环境变量 → `devtools/local_paths.py`〔不入库〕→ 占位符并给出清晰报错）。
  `peer_manifest.json` 的 `path` 字段改为占位符（该字段从未被 `check()` 消费），
  且 `peer_launcher.register()` **不再把真实路径写回清单**。
- **全量建库复测（约 3.8 万张真实图，本机 2026-09-28）**：整图冷缓存
  **571 s / 66.0 张每秒**（含写 2.6 GB 预处理缓存）；热缓存重建 **52.6 s / 716 张每秒**（10.9×）；
  瓦片 **1023.9 s / 434 块每秒**（444,254 块）。瓦片一次曾测得 1188.5 s，
  后确认是**背景负载**抬高而非回归 —— 详见「性能速览」下的口径说明。
- **`stats` 补齐 feature 参数**（2026-09-28）：此前它没有注册 `--png-decoder` 等参数，
  无法对「用非默认解码器建的索引」显式声明基准，一致性校验会直接拒绝打开（rc=2）。
  现已注册（默认值全部与 `config.py` 对齐，不传即用 Config 默认；`漂移: 0/11` 回归通过）。
  实测：`stats --prefix <cv2-meta 索引>` rc=2 → 加 `--png-decoder cv2` 后 **rc=0**。
  另经代码与实测确认：**`compact` 不需要** feature 参数（它走 `store.compact`，不读 `Config`、不做一致性校验），
  `bench` 本来就已注册。
- **`gui_web.py` 清理 20 行死代码**（`if __name__ == "__main__":` 之后残留的 `def _enrich` 与 `# @@TAIL@@`，
  是服务层抽取时的重复副本；同功能模块级函数 `enrich_search_result` 一直在正常工作），858 → 838 行，Web 回归复跑全绿。
- 新增 `docs/web-interface-design.md`：Web 版与服务层的设计说明（目标与硬约束、分层与事件契约、
  打包、行为变化与兼容矩阵、验收清单、遗留项）。
- 性能档案：`docs/perf-plan.md` 新增第六节（JPEG 解码器对照：TurboJPEG 解码级 1.125×
  且逐位一致，但**建库级净负**，故不采纳）、第七节（预处理缓存覆盖率实测 100%），
  第三节补入「更激进 DCT 缩放阈值」的实测否决。

- **打包版随 Release 发布**：`v3.3.0-beta` 起提供可直接双击运行的 Windows 打包版
  （PyInstaller onedir，GUI / Web / CLI 三入口共享 `_internal/`，共 **4,149 MB / 4,308 个文件**，
  构建耗时 641.8 s）。GitHub 单附件上限 2 GiB，因此拆成 `.zip.001`（1400.0 MiB）
  + `.zip.002`（1288.1 MiB）两卷，`copy /b` 合并后解压即用；包内是 CUDA 版 torch，
  无 N 卡会**自动回退 CPU**，桌面版与 Web 版均在「建库参数」页的「ResNet 精排」组里
  可手动选 `设备` = `auto` / `cuda` / `cpu` —— **一个包同时覆盖满血 CUDA 与纯 CPU 两种用法**。
  验收：包内 CLI `stats` rc=0（37,683 张）、Web 版只监听 `127.0.0.1` 且 `/health` 200、
  全包敏感信息扫描无本机路径/用户名/令牌；详见 Release 说明与上「快速上手 · 一」。

### 2026-09-27（新界面一轮）

- **新增 Web 版界面（可选，与 tkinter 版并存）**：`gui_web.py`（pywebview 6 + 自建只读 WSGI）
  + `frontend/`（Vue3 + Vite）。页面：图片列表 / 以图搜图 / 去重审查（虚拟滚动 + 批量删除与移动）
  / 参数 / 日志·可视化，另加页内**大图对比覆盖层**（双区缩放平移、拖放换区、`F11`、`Esc`）；
  详见「〇·八、新界面（Web 版）」。
- **抽出服务层 `hybrid_search/service.py`**：两套界面共用的**唯一编排层**（命令带 `task_id`；
  事件 `log` / `progress` / `phase_boundary(save|done)` / `viz_frame` / `perf_report` /
  `task_done` / `task_error`）；`gui.py` 相应瘦身（−352 行），只留 UI 与线程调度。
  **检索与索引行为不变**（仍是同一份 `engine`）；回归脚本 `devtools/verify_service.py` /
  `devtools/verify_web_gui.py`。
- **免构建改文案 / 配色**：包根放 `ui_strings.json` / `ui_theme.css` 即可覆盖（缺失则回落内置），
  改完刷新界面即可 —— 不需要 Node，也不需要重新打包（见「〇·八」的小节）。
- **打包**：`image-search.spec` 增第三入口 `ImageSearchWeb`（GUI / Web / CLI 三入口，共享
  binaries/datas）、`frontend/dist` 随包；`SRC` 改为 `ISE_SRC`/`SPECPATH` 推导（不再硬编码
  绝对路径）。实测 onedir 包 778 MB，其中 **Web 层增量 ≈ 4.6 MB**，起包后只监听回环。
  > ⚠️ **包体随"torch 变体"与机器变化**：该 778 MB 是**本机口径**（AMD RX 6700 XT +
  > `torch 2.14.0+**cpu**`，即纯 CPU 版；`torch/lib/torch_cpu.dll` 291.7 MB 占大头）。
  > 装 **CUDA 版 torch** 的机器打包会**大得多** —— 实测对比：**CUDA 版发布包 4.01 GB**
  > （2026-09-07 那个包）vs 本机 CPU 版 778 MB。而 Web 层增量
  > （pythonnet / clr_loader / webview / `frontend/dist`）与显卡无关，基本恒定 ≈ 4.6 MB。
- **依赖与合规**：新增 `pywebview` / `pythonnet` / `bottle`（`requirements.txt` 的「新 Web 界面」组），
  运行期需系统 **WebView2**；`frontend/LICENSE-NOTICE` 列明随包的第三方组件，
  `pnpm build` 自动产出 `frontend/dist/Vue-LICENSE.txt`。

- **CLI 参数默认值订正（两处一致性缺陷）**：`--png-decoder` 的 argparse 默认从 `cv2` 改为
  **不覆盖 Config**（`default=None`），`--fast-load` 改为**仅显式传参才覆盖** —— 此前
  `stats` / `compact` / `bench` 会因「CLI `build` 写进 meta 的 `png_decoder` ≠ 读索引时的基准」
  而**拒绝打开自己刚建的索引**（rc=2），`--fast-load` 还会把 CLI 建库悄悄写回旧 npz 格式。
  另修：PNG 噪音过滤（fd 2 接管成管道 + daemon 泵线程）会**吞掉进程退出前的最后几行日志**
  （报错时终端只剩 INFO 行、正文丢失）→ 日志改为直写真终端 fd，退出前再 drain 管道。
  这两条已固化为回归：**`python -E devtools/verify_cli_defaults.py`**（判据 `漂移: 0/11`）。
  > 口径仍是**参数默认值只在 `config.py` 写一次**：CLI 各子命令现在都不改 Config 默认值
  > （用 `--xxx` 显式覆盖），因此 GUI / Web / CLI 建的索引参数一致、可互相打开。
- **新界面细节**：窗口标题栏已显示产品名 → **页内不再重复标题**；运行状态徽标（`空闲` / `处理中…`）
  移到**底部状态栏左侧**；**页签行右端新增亮色 / 暗色切换**（选择记住，`ui_theme.css` 可分别覆盖两套配色）。

### 2026-09-12（上一轮）

- **预处理缓存（L2 内存 + L3 磁盘）**：缓存"PIL 处理后的 224 裁剪 + 粗筛特征 + MD5"
  （键 = 路径 + 大小 + mtime，带模型/尺寸签名），重复建库跳过读盘与解码——1500 张实测
  **44.4 s → 1.7 s（25.6×）**、CPU 566 s → 7.3 s（省 99%）、索引**逐位一致**
  （余弦偏差 2.4e-07）；占 ~70 KB/张，开关 `prep_cache` / `--no-prep-cache`。
- **libpng/iCCP 噪音过滤**：C 层 fd 2 改接管道 + 抽取线程，只吞已知噪音行、**其余原样
  转发**（回归验证：51 行噪音被吞、1 行真实告警透出），`--no-silence-png` 可关。
- **阶段边界事件（save/done）**：整图/瓦片建库在"特征提取完成 → 写盘 → 全部完成"分别
  上报，GUI 状态与性能图不再误判成"ResNet 还没跑完就出性能图"。
- **瓦片索引全量重建实测**：约 4 万 张 → 约 44.4 万 块，**1843.5 s（21.7 张/秒 · 241 块/秒）**，
  CPU 7.5 核 / GPU 均值 26% / 写盘 1.17 s；报告与整页截图收录进 `docs/perf/`
  并在 README 中渲染（⚠️ 该轮报告本体已在公开发布版移除，见「性能图」章节；
  2026-09-26 一轮重建后为 **1033.6 s**）。
- **新增 `devtools/verify_tile_index.py`**：瓦片索引体检（行数/范数/框合法性/内容复核/
  去重账/命中框坐标系），据此记录上面「已知问题」三条。
- **开源协议由 MIT 变更为 AGPL-3.0**（`LICENSE` 已整体替换，见下节）；**52 个源文件
  统一插入 AGPL-3.0-only 声明头**（保留 BOM/换行风格，纯新增 520 行，`compileall` 全绿、
  CLI 与包导入冒烟通过）。
- **品牌图**：新增 `docs/brand/`（banner 1600×900 / social 1280×640 / logo 760×200 /
  icon 512×512，SVG 矢量 + PNG 渲染），由 `devtools/make_brand_svg.py` 确定性生成；
  视觉元素取自项目自身——九宫格按 **25% 重叠**排布（= 瓦片切块协议）、两条连线把选中
  瓦片放大到前景、前景方块是 GUI 可视化面板的 **16×16 采样象限马赛克**、红框用命中框
  原色 `#ff4040`。README 顶部与「可视化界面」章节已完成置入。

### 2026-09（上一轮）

- **局部（瓦片）索引 + 混合检索**：512px 切块、LSH 候选、查询侧切块聚合、
  命中框回传；GUI 三种检索模式。444,189 块库：加载 0.71 s、首查 2.7 s、之后
  ~1 s/次；靶子用例 Top1 余弦 0.9987。
- **侧车 `.npy` 快载格式**：npz 成员无法 mmap（444k 瓦片库打开 3.1 s / 常驻 +1.18 GB），
  改为并列 `.npy` 后 **0.71 s / +76 MB**（约 3.8 万 张整图库 0.09 s）；`compact` 命令与
  GUI「优化索引存储」可就地转换，读取异常自动回退 npz。
- **阶段性能画像 `perfwatch.py`**：建库/搜图可选导出 HTML+JSON（CPU/GPU/内存/磁盘时间轴、
  阶段打点、参数快照），工具栏「最近性能图」一键打开。
- **重复图查验**：MD5 完全重复 + 指纹汉明近似重复（条带阻塞，O(N²)→近线性）；
  审查窗口分组展示、复选框、一键选中「MD5 相同且未入库」、回收站删除/移动、
  索引同步剔除。实测 <图库根目录> 42,414 张：**89 s** 出结果，6,899 组 / 23,906 张 /
  可释放 **72.9 GB**。
- **大图对比预览**：双击行打开左右双图对比窗，独立缩放、拖动投放、小图栏复选框联动、
  F11 全屏、Esc 退出；分层采样 + 交互快速/停手精修，24 MP 图稳态缩放
  **21 ms/次**、停手精排 8 ms/次。
- **缩略图磁盘缓存**：96px 小图 + 后台线程解码 + 滑出释放；2.4 万行窗口构建 **0.5 s**、
  冷启动首屏 **0.7 s**、二次打开 **<0.1 s**、浏览内存 **~110 MB**。
- **修复**：结果网格缩略图失败导致点击错位/不足 Top-K；全局 LSH 缓存导致搜图后
  内存不释放；每次搜图重复加载索引（热检索 **0.47 s**）；`add_tiles` 去重集合 O(N×M)
  （实测 **530 ms/张**）；Windows 下被 mmap 的 `.npy` 无法替换。

  </details>

## 开源协议（AGPL-3.0 License）

本项目采用 **GNU Affero General Public License v3.0（AGPL-3.0-only）**，完整条款见
[LICENSE](LICENSE)。2026-09-12 起由 MIT 变更为 AGPL-3.0：**此前已发布的副本仍适用当时
的 MIT 条款**，此后版本与后续提交适用 AGPL-3.0。

**源码文件头声明**：仓库内全部源文件（本机实测 **75 个** —— `main.py`、`gui.py`、`gui_web.py`、
`perfscope.py`、`perfwatch.py`、`compare_view.py`、`handoff_launcher.py`、`peer_launcher.py`、
`pyinstall_runtime_*.py`、`hybrid_search/*.py`、`devtools/*.py`、`image-search.spec`、
`frontend/**` 的 `.vue/.js/.css/.json/.mjs`）已在文件头标注 `Copyright (C) 2026 zccored`
与 **AGPL-3.0-only** 的**英文 + 中文双语**声明；本项目**不使用** SPDX
`SPDX-License-Identifier:` 行，文件头即许可声明本身（插入时保留原有 BOM 与换行风格、
模块 docstring 不受影响）。第三方依赖（PyTorch / torchvision / OpenCV / Pillow / numpy、
以及 `frontend/` 构建的 Vue 等，见 `frontend/LICENSE-NOTICE`）文件内不带本声明，仍按其原协议。

```text
Copyright (C) 2026 zccored

This program is free software: you can redistribute it and/or modify it under
the terms of the GNU Affero General Public License as published by the Free
Software Foundation, version 3 of the License.

This program is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE.  See the GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License along
with this program.  If not, see <https://www.gnu.org/licenses/>.
```

对使用者的实际影响：

- **自用/自改**：随便用，含商用，无额外义务；
- **分发或用它对外提供网络服务**：需以 AGPL 兼容方式提供**本项目及其修改版**的完整
  源码（AGPL 第 13 条：通过网络提供服务同样视为分发）；
- **第三方依赖**（PyTorch / torchvision / OpenCV / Pillow / numpy 等）各自仍按其原
  协议（BSD / MIT / Apache-2.0 等），不受本变更影响。
