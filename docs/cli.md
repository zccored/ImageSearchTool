# ImageSearchTool CLI 参考（自动化/流水线）

> 适用版本：`feat/disk-split-auto-index` 功能分支（含自动索引目录、分盘路由；NAS 包构建提交 `7fee46e`）。
> 入口：`ImageSearchCLI.exe`（发布包）或 `python main.py`（源码）。
> 所有命令都支持 `-h/--help`；本页重点说明流水线可依赖的参数、输出和退出码。

## 0. 交接摘要（先看）

- **NAS 当前运行包**：`W:\ImageSearchPackage\ImageSearch`（NAS 本机路径 `C:\NAS-Share\ImageSearchPackage\ImageSearch`）。
  包内自带完整运行环境，**不需要 NAS 安装 Python**；`ImageSearchCLI.exe`、`ImageSearchGUI.exe`、`ImageSearchWeb.exe` 必须和 `_internal/` 整个目录一起使用，不能只拷 exe。
- **当前包来源**：分支 `feat/disk-split-auto-index`，提交 `7fee46e`，本地构建于 `2027-01-02 01:22`。
- **旧运行包备份**：`Y:\_backs\ImageSearchPackage-ImageSearch-20270102-011627`。
- **源码镜像**：`W:\ImageSearchTool`（已同步同一功能分支的已跟踪文件；不是运行包）。
- **本分支新增**：自动索引目录、`add --use-auto-sources`、增量按源目录路由；旧的 `--use-hot-sources` 仍保留为只扫热图源的兼容入口。
- **自动配对的配置入口**：当前 CLI **没有** `--add-pair` 这类参数；配对请用 GUI 的「自动索引目录」，或在插件空闲时直接编辑 `disk_split.json`（无头环境写法见第 5 节）。其他 `disk-split` 配置命令会保留 `active_sources` / `index_targets`，`disk-split --json` 也会返回它们。
- **快速自检（在 NAS 上直接运行 exe）**：

```powershell
$exe = 'C:\NAS-Share\ImageSearchPackage\ImageSearch\ImageSearchCLI.exe'
& $exe add --help                         # 应包含 --use-auto-sources
& $exe disk-split --prefix 'C:\NAS-Share\ImageGalleryTemp\视频\.gallery_index\gallery' --json
```

## 1. 基础约定

```powershell
# 源码目录
python main.py <子命令> [参数]

# 发布包（目录必须完整）
W:\ImageSearchPackage\ImageSearch\ImageSearchCLI.exe <子命令> [参数]
```

- 日志写 **stderr**；`disk-split --json`、`stats --json` 的 JSON 写 **stdout**；`search --json` 写指定文件。
- Windows 终端已强制 UTF-8 输出；PowerShell 里可用 `ConvertFrom-Json` 解析 JSON。
- 退出码：

| 退出码 | 含义 |
|---:|---|
| 0 | 成功 |
| 1 | 命令执行失败（例如 ingest 出现错误步骤） |
| 2 | 参数/配置错误、文件不存在、索引锁定/不兼容等 |
| 130 | Ctrl+C 中断 |

- 默认索引前缀 `./gallery`，实际流水线建议始终显式传 `--prefix`。
- `build`/`add` 在 `disk_split.json` 已启用时自动触发分盘同步：
  - `build` → 全量复制到全部分盘（`incremental=False`）；
  - `add` → 增量复制：存在自动索引配对时按源目录路由；没有配对时仍只复制到热分盘。
- GUI 的增量会扫描全部手动图源；CLI 用 `add --use-auto-sources` 扫描全部手动图源，用 `add --use-hot-sources` 只扫描热图源；`add <img_dir>` 只扫描指定目录。`add --use-hot-sources` 和 `add <img_dir>` 如果配置了自动配对，仍然按源目录路由目标。
- 所有需要索引的命令都可显式传特征/解码参数；**查旧索引时要带与建库相同的硬参数**，否则可能因 meta 校验失败返回 2。

## 2. 公共参数

以下参数由 `_add_feature_args` 注册，出现在 `build`、`add`、`build-fine`、`build-tiles`、`add-tiles`、`search`、`eval`、`bench`、`stats` 中（各命令按需使用）：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--prefix P` | `./gallery`（`build-tiles`/`add-tiles` 为 `./gallery_tiles`；`bench` 无此参数） | 索引前缀；产出 `P.*` |
| `--coarse-size N` | 64 | 二值指纹边长 |
| `--blur N` | 5 | 二值化前高斯模糊核（奇数） |
| `--no-hu` | 关闭 | 不提取 Hu 矩 |
| `--no-fp` | 关闭 | 不提取二值指纹 |
| `--hu-weight X` | 0.35 | Hu 融合权重 |
| `--fp-weight X` | 0.65 | 指纹融合权重 |
| `--invert-binary` | 关闭 | 白像素过半时取反 |
| `--binarize-norm` | Config 默认 `none` | `none` / `eq` / `quantile`；改动需重建索引 |
| `--model NAME` | `resnet18` | `resnet18/34/50/101/152` |
| `--device` | `auto` | `auto/cuda/cpu` |
| `--backend` | `auto` | `auto/torch/openvino`；auto 有 CUDA 优先 torch，否则 OpenVINO |
| `--openvino-device` | Config 默认 | `auto/GPU/GPU.0/CPU` |
| `--openvino-model` | 包内 `resnet18.xml` | OpenVINO IR 路径 |
| `--no-fp16` | 关闭 | GPU 禁用 FP16 |
| `--batch N` | 0（自动） | 精排批大小 |
| `--prep` | Config 默认 | `cpu=PIL`，`torch=同源 torch 预处理` |
| `--prep-batch N` | Config 默认 | GPU 批量预处理张数 |
| `--no-store-fine` | 关闭 | 不预构建全库 ResNet 精排 |
| `--no-dedup` | 关闭 | 关闭 MD5 内容去重 |
| `--workers N` | 0（自动） | 粗筛线程数 |
| `--decode-workers N` | 0（自动） | 精排解码/预处理线程数 |
| `--torch-threads N` | 0 | torch 推理线程数 |
| `--opencv-threads N` | Config 默认 | OpenCV 内部线程数 |
| `--png-decoder` | Config 默认 `libdeflate` | `cv2/imagecodecs/pillow/libdeflate/libdeflate_compat` |
| `--png-fast-scratch-mb` | 32 | libdeflate 每线程 scratch 上限 MB |
| `--big-decode-conc` | 16 | >12MP 大图解码并发上限 |
| `--tile-decode-slots` | Config 默认 `24` | 瓦片建库同时解码原图数 |
| `--tile-flush-ms` | 20 | 瓦片 GPU 批最长等待毫秒 |
| `--fast-load` | 不覆盖（Config 默认开） | 显式写侧车 `.npy` 快载格式 |
| `--no-prep-cache` | 关闭 | 关闭预处理缓存 |
| `--no-silence-png` | 关闭 | 不屏蔽 libpng stderr 噪音 |
| `--ext X` | 无 | 额外图片扩展名，可重复（如 `--ext .gif`） |
| `--coarse-k N` | 300 | 粗筛候选数 |
| `--fine-whiten` | 关闭 | 检索使用精排白化侧车 |
| `--no-exclude-self` | 关闭 | 不剔除查询图自身 |
| `--no-progress` | 关闭 | 关闭实时进度输出 |

## 3. 命令总览

| 命令 | 用途 |
|---|---|
| `build <img_dir>` | 从零构建整图索引；启用分盘时复制到全部分盘 |
| `add [img_dir]` | 增量入库；`--use-hot-sources` 只扫热图源；`--use-auto-sources` 扫全部手动图源；存在自动配对时按源目录路由 |
| `build-fine` | 为已有粗筛索引补建 ResNet 全库特征 |
| `whiten` | 生成/重建精排白化侧车（ZCA/PCA） |
| `build-tiles <img_dir>` | 从零构建瓦片（局部）索引 |
| `add-tiles <img_dir>` | 瓦片索引增量 |
| `search <query>` | 以图搜图（full/tiles/hybrid） |
| `eval <queries_dir>` | 批量召回率评估 |
| `ingest <request>` | 处理 img_server 交接请求，自动增量 |
| `bench <img_dir>` | 硬件吞吐基准 |
| `stats` | 索引统计；支持 `--json` |
| `compact` | 旧 npz 索引转侧车 `.npy` 快载格式 |
| `disk-split`（别名 `split`） | 分盘插件状态/配置/同步/扫描；自动配对字段可通过 GUI 或 JSON 配置；支持 `--json` |

## 4. 各命令说明

### build

```powershell
ImageSearchCLI.exe build <img_dir> --prefix P --force [--limit N] [公共参数]
```

- 从零构建；索引已存在时需 `--force`。
- 启用分盘且生成索引成功后，**自动全量复制到全部分盘**（`incremental=False`）。
- `--limit N` 仅用于测试，不要用于正式库。

### add

```powershell
# 指定目录增量
ImageSearchCLI.exe add <img_dir> --prefix P [--limit N] [公共参数]

# 兼容旧流水线：只合并扫描热图源
ImageSearchCLI.exe add --prefix P --use-hot-sources [--limit N] [公共参数]

# 自动索引目录：扫描全部手动图源并按配对路由（推荐）
ImageSearchCLI.exe add --prefix P --use-auto-sources [--limit N] [公共参数]
```

- `--use-hot-sources`：合并扫描 `hot_sources` 中全部目录并去重；要求分盘插件已启用且至少有一个热图源。
- `--use-auto-sources`：扫描 `sources` 中全部手动图源并去重；要求分盘插件已启用且至少有一个图源。
- 上述两个选项与 `img_dir` 二选一；任意一个图源目录不存在/离线时返回 2，不扫描整个主库。
- 增量索引结束后，若存在自动索引配对（`active_sources` / `index_targets` 非空），按源目录匹配目标：
  - 手动热图源 → `hot_target`；
  - 活页表源 → 对应序号的索引目标；
  - 活页表中缺一侧的行跳过（输出 `unmapped`）；
  - 其余手动图源 → `hot_target`；
  - 不属于任何图源目录的路径也回退 `hot_target`。
  若没有配置自动索引配对，仍只复制到 `hot_target`。
- 新增的 `--use-auto-sources` 目的：无头流水线不需要依赖 GUI 也能按「全部手动图源」扫描；没有自动配对时等价于所有源都复制到热分盘。
- `delete_source=true` 时，只有目标 MD5 与索引一致才允许删除源图；否则中止删除。

### build-fine

```powershell
ImageSearchCLI.exe build-fine --prefix P [公共参数]
```

为已有粗筛索引补建全库 ResNet 特征；不改变分盘目录。

### whiten

```powershell
ImageSearchCLI.exe whiten --prefix P [--mode zca|pca] [--dims N] [--eps 1e-6] [--force]
```

生成精排白化侧车；`--dims 0` 表示 PCA 全维度。

### build-tiles / add-tiles

```powershell
ImageSearchCLI.exe build-tiles <img_dir> --prefix T [--tile 512] [--overlap 0.25] [--min-side 768] [--force] [--limit N] [公共参数]
ImageSearchCLI.exe add-tiles <img_dir> --prefix T [--limit N] [公共参数]
```

瓦片索引是独立索引前缀（通常 `.../.gallery_index/gallery_tiles`）。分盘插件只处理整图索引路径，不自动复制瓦片索引。

### search

```powershell
ImageSearchCLI.exe search <query> --prefix P [--top-k 10] [--mode full|tiles|hybrid] \
  [--tiles-prefix T] [--save top10.png] [--json result.json] [--cand exact] [公共参数]
```

- `--json FILE` 写机读结果（`query/db_size/coarse_kept/times/results[]`）。
- `--lsh-bits/--lsh-tables` 仅为旧参数兼容，不影响瓦片召回。
- 可用 `--mode hybrid` 同时搜整图+瓦片索引。

### eval

```powershell
ImageSearchCLI.exe eval <queries_dir> --prefix P [--tag-pattern "g(\d+)"] [--limit N] [公共参数]
```

按文件名分组评估召回率；输出逐组与汇总。

### ingest

```powershell
ImageSearchCLI.exe ingest <request.json> [--modes full,tiles]
```

处理 img_server 交接请求；`--modes` 覆盖请求内方案。适合跨进程交接；成功后输出每个根/阶段的统计。

### bench

```powershell
ImageSearchCLI.exe bench <img_dir> [--limit 300] [--fine-sample 64] [公共参数]
```

吞吐基准；不读写正式索引。

### stats

```powershell
ImageSearchCLI.exe stats --prefix P [--json] [公共参数]
```

- `--json` 输出完整统计结构到 stdout（自动化建议使用）。
- 索引硬参数不匹配会返回 2；用建库同参数或显式传参数声明基准。

### compact

```powershell
ImageSearchCLI.exe compact --prefix P [--delete-legacy]
```

旧 npz → 侧车 `.npy`（mmap 快载）；默认保留旧 npz，可回退。

### disk-split（别名 split）

```powershell
ImageSearchCLI.exe disk-split --prefix P [动作] [配置项] [--json]
```

无动作时显示状态；`--json` 输出结构见第 6 节。

#### 配置项

| 参数 | 说明 |
|---|---|
| `--enable` / `--disable` | 启用/关闭插件 |
| `--delete-source` / `--keep-source` | 构建/增量后删原图；必须目标 MD5 一致 |
| `--lock` / `--unlock` | 锁定/解锁配置 |
| `--source-root PATH` | 主图库根目录 |
| `--clear-sources` | 清空全部图源 |
| `--add-source PATH` | 添加候选图源（可重复） |
| `--remove-source PATH` | 移除候选图源（可重复） |
| `--clear-hot-sources` | 清空全部热图源 |
| `--add-hot-source PATH` | 添加热图源（可重复，可多个） |
| `--remove-hot-source PATH` | 移除热图源（可重复） |
| `--clear-targets` | 清空全部分盘 |
| `--add-target PATH` | 添加分盘目录（可重复） |
| `--remove-target PATH` | 移除分盘目录（可重复） |
| `--hot-target PATH` | 设置唯一热索引分盘；必须在 targets 中 |
| `--scan` | 按总索引 `paths.npy` 扫描并锁定（JSON 含全部路径） |
| `--sync` | 立即同步；默认全量，可加 `--full` / `--incremental` |
| `--force` | 配置已锁定时仍允许 `--sync` |
| `--full` / `--incremental` | 与 `--sync` 用：全部分盘 / 增量（有配对按源路由，否则仅热分盘） |
| `--json` | 状态、扫描、同步输出 JSON |

> **自动索引配对配置**：当前 CLI **没有** `--add-pair` / `--remove-pair` / `--clear-pairs` 参数。自动配对只能通过以下两种方式配置：
> 1. GUI「自动索引目录」：左侧默认表选源 → 右侧默认表选分盘 → 「加入索引表（配对）」；
> 2. 无头环境直接编辑 `<prefix 所在目录>\disk_split.json` 的 `active_sources` / `index_targets`，PowerShell 示例见第 5 节。
>
> 通过 CLI 修改其它分盘字段、或运行 `disk-split --json`，会读取并保留这两个字段；不会丢掉已有配对。

规则：

- 配置修改前若 `locked=true`，必须 `--unlock`（或先单独解锁）；`--sync` 在锁定时需 `--unlock` 或 `--force`。
- 图源必须位于 `source_root` 下（或等于 `source_root`）；分盘不能与 source_root 重叠。
- 热图源可以多个，但必须是 `sources` 的子集；热分盘有且只有一个。
- 自动索引配对字段 `active_sources` / `index_targets` 同序号一一对应；未进入活页表的源（默认表）跟随 `hot_target`，缺任一侧跳过。
- 手动热图源优先级最高：一个源若是热图源，它原来的活页表行会被清空，并路由到 `hot_target`；不要再把同一个热图源作为活页配对使用。
- 右侧默认表只是展示未进入索引表的分盘目录，不参与自动路由。
- 不属于任何 `sources` 的路径（如主图库根目录下的散图）会回退到 `hot_target`；入库前应把图片归属到明确的源目录。
- `--add-source` 不会自动加为热图源，需要显式 `--add-hot-source`。
- GUI 会在图源为空时自动列出直接子目录；CLI **不自动发现**，流水线应显式传 `--add-source`/`--add-hot-source`。
- `--scan` 会把配置锁定；之后修改需解锁。
- `--sync` JSON 报告的 `delete_aborted`/`conflict`/`missing` 是自动化判断是否发生删除保护的关键字段。

## 5. 流水线示例（PowerShell）

```powershell
$exe    = 'C:\NAS-Share\ImageSearchPackage\ImageSearch\ImageSearchCLI.exe'
$prefix = 'C:\NAS-Share\ImageGalleryTemp\视频\.gallery_index\gallery'
$root   = 'C:\NAS-Share\ImageGalleryTemp\视频'
$A      = Join-Path $root '批次A'
$B      = Join-Path $root '批次B'
$targetMain = 'D:\主图库\目标盘A'
$targetB    = 'E:\主图库\目标盘B'

# 1) 解锁并配置手动源、分盘、热分盘；先不配置自动配对
& $exe disk-split --prefix $prefix --unlock --enable --keep-source `
  --source-root $root `
  --add-source $A --add-source $B `
  --add-target $targetMain --add-target $targetB `
  --hot-target $targetMain --json

# 2) 配置自动配对：B -> $targetB
#    GUI 做法：自动索引目录左侧默认表选 B，右侧默认表选 $targetB，点「加入索引表（配对）」。
#    无头环境：直接编辑 <prefix 所在目录>\disk_split.json（保留其它字段）。
$cfgPath = Join-Path (Split-Path $prefix) 'disk_split.json'
$cfg = Get-Content -LiteralPath $cfgPath -Raw -Encoding UTF8 | ConvertFrom-Json
$cfg | Add-Member -NotePropertyName active_sources -NotePropertyValue @($B) -Force
$cfg | Add-Member -NotePropertyName index_targets -NotePropertyValue @($targetB) -Force
$json = $cfg | ConvertTo-Json -Depth 10
# UTF-8 无 BOM，避免 Python json.load 失败
[System.IO.File]::WriteAllText($cfgPath, $json,
  (New-Object System.Text.UTF8Encoding -ArgumentList $false))

# 3) 确认配对（status.active_sources / index_targets）
& $exe disk-split --prefix $prefix --json

# 4) 全量构建并全量分发（自动复制到全部 targets）
& $exe build $root --prefix $prefix --backend auto --no-progress
if ($LASTEXITCODE -ne 0) { throw "build failed: $LASTEXITCODE" }

# 5) 增量：扫描全部手动图源；B -> $targetB，A（默认表）-> $targetMain
& $exe add --prefix $prefix --use-auto-sources --backend auto --no-progress
if ($LASTEXITCODE -ne 0) { throw "add failed: $LASTEXITCODE" }

# 5b) 兼容旧流水线：只扫热图源；目标路由规则不变
# & $exe add --prefix $prefix --use-hot-sources --backend auto --no-progress

# 6) 锁定配置；流水线后续只能 --unlock 后编辑
& $exe disk-split --prefix $prefix --lock --json

# 7) 机读验收
& $exe stats --prefix $prefix --json
& $exe disk-split --prefix $prefix --json
```

说明：

- 若只想用 legacy 热图源方案：在步骤 1 额外 `--add-hot-source $A`，把步骤 5 换成
  `add --use-hot-sources`；不会涉及自动配对。
- 自动配对字段建议保持等长、同序号；某一行只有一侧时该行会被跳过。
- 直接编辑 `disk_split.json` 前先 `--unlock` 并确保没有正在运行的建库/同步；编辑后建议立刻用
  `disk-split --json` 回读确认。
- GUI 的「手动图源目录」优先级最高：某个源被设为热图源后，它会从活页表行中清空并走 `hot_target`。

全量补同步/只补热盘：

```powershell
& $exe disk-split --prefix $prefix --unlock --sync --full --json
& $exe disk-split --prefix $prefix --unlock --sync --incremental --json
```

配置已锁定、只想执行同步而不改配置：

```powershell
& $exe disk-split --prefix $prefix --sync --force --json
```

删除原图的安全边界：

- `--delete-source` 只有在每个目标文件存在且 MD5 与索引一致时才会删除；
- 目标缺失/冲突/复制失败时输出 `delete_aborted=true`，保留原文件；
- 索引文件始终留在主盘；增量自动路由时新路径写到该路径对应目标，全量/无配对时写到热分盘。

## 6. 自动化 JSON 协议

`disk-split --json` 顶层：

```json
{
  "status": {
    "prefix": "C:/.../.gallery_index/gallery",
    "enabled": true,
    "locked": true,
    "delete_source": false,
    "source_root": "C:/.../视频",
    "sources": ["C:/.../A", "C:/.../B"],
    "hot_sources": ["C:/.../A"],
    "targets": ["D:/.../磁盘"],
    "hot_target": "D:/.../磁盘",
    "active_sources": ["C:/.../B"],
    "index_targets": ["E:/.../索引"],
    "index_exists": true,
    "index_count": 89728,
    "last_scan": "2026-12-20 21:00:00",
    "last_sync": "2026-12-20 21:01:00",
    "copied": 0,
    "skipped": 89728,
    "deleted": 0
  },
  "sync": {
    "total": 89728,
    "copied": 0,
    "skipped": 89728,
    "missing": 0,
    "conflict": 0,
    "deleted": 0,
    "rewritten": 0,
    "delete_aborted": false,
    "targets": ["D:/..."],
    "all_targets": ["D:/..."],
    "hot_target": "D:/...",
    "incremental": true,
    "auto_routed": true,
    "unmapped": 0,
    "used_targets": ["D:/...", "E:/..."],
    "locked": true
  }
}
```

- 只有 `--scan` 时额外包含：

```json
{
  "scan": {
    "count": 89728,
    "paths": ["C:/.../a.jpg", "..."]
  }
}
```

- `--json` 时日志仍写 stderr；请只读取 stdout。`--scan --json` 含全部路径，输出可能很大。
- 同步报告新增：`auto_routed`（本次增量是否走自动配对）、`unmapped`（缺目标/无法路由而跳过的张数）、`used_targets`（本次实际写入的目标目录）。`unmapped > 0` 或 `delete_aborted=true` 时不要忽略。
- `status.active_sources` / `status.index_targets` 为自动配对表；数组元素为空字符串表示该行等待补源/补目标，缺一侧的行不会执行。
- `stats --json` 的结构由 `HybridEngine.stats()` 返回，包含 `prefix/n/features/fine/files`。
- `search --json result.json` 的结果文件含 `results[]`（rank/path/fine_score/coarse_score/d_hu/d_fp/box/match_kind）。

## 7. 常见错误与退出码

| 情况 | 行为 |
|---|---|
| 锁定时修改配置 | 退出 2，提示先 `--unlock` |
| 锁定时 `--sync` 未加 `--unlock/--force` | 退出 2 |
| `--add-hot-source` 不在 `sources` | 退出 2 |
| `--hot-target` 不在 `targets` | 退出 2 |
| 图源不在 `source_root` 下 | 退出 2 |
| 分盘与主图库根重叠 | 退出 2 |
| `add --use-hot-sources` 但未启用/无热图源 | 退出 2 |
| `add --use-auto-sources` 但未启用/无手动图源 | 退出 2 |
| 热图源/自动图源目录不存在或离线 | 退出 2，不扫描整个主库 |
| 自动配对的某行缺源或缺目标 | 该行跳过并计入同步报告 `unmapped`；不猜目标 |
| 自动配对行目标不在 `targets` / 目标与主库重叠 | 加载配置时清空该侧单元格，缺一侧的行不执行 |
| 目标 MD5 不一致/复制失败 | 同步报告 `conflict`，`delete_source=true` 时 `delete_aborted=true`，保留原文件 |
| 索引硬参数与 meta 不一致 | 退出 2，按建库参数传参或重建 |

## 8. 与 GUI 的边界

- 分盘配置存在主盘 `<prefix 所在目录>/disk_split.json`，CLI/GUI 共用。
- GUI 独有的功能：自动列出 `source_root` 直接子目录、右键多选切换热图源、拖拽置顶、自动索引目录配对表、实时可视化、性能图 UI。
- **当前 CLI 没有自动配对的增删参数**（如 `--add-pair`）；配对请用 GUI「自动索引目录」，或无头编辑 `disk_split.json`。CLI 的其余配置命令和 JSON 状态会保留配对字段。
- GUI 增量默认扫描全部手动图源；CLI 默认 `add <img_dir>` 只扫指定目录，流水线用 `--use-auto-sources` 扫描全部手动源，`--use-hot-sources` 只扫热图源。
- CLI 不自动扫描/发现图源，不自动右键/拖拽；流水线应显式维护 `sources/hot_sources`。
- `ingest` 交接流水线仍按其既有 request JSON 协议运行；分盘同步由 `build`/`add` 钩子触发。
