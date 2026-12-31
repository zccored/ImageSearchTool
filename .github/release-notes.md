# ImageSearchTool · Windows x64 (CUDA) 打包版

> 本包由 **GitHub Actions 自动构建**（`build-release-win64-cuda.yml`），
> 从对应的 tag 源码打包，非本地手工产物。
>
> **分支说明**：本版本来自 `bugfix/v3.5.2-beta-zccored-2027.01.01`，
> 属于 **bugfix / 稳定性预发行**，不是已验证的性能优化版，不建议在没有回退方案时直接替换生产环境。

## 下载与安装

1. 下载本页的**全部**分卷（`...zip.001` / `...zip.002`）；
2. 合并成一个 zip：
   ```bat
   copy /b ImageSearchTool-<tag>-win64-cuda.zip.001 + ImageSearchTool-<tag>-win64-cuda.zip.002 ImageSearchTool-<tag>-win64-cuda.zip
   ```
3. 解压得到 `ImageSearch/`，双击 `ImageSearchGUI.exe`。

- 目标机**无需安装 Python / 依赖**（运行时已内置）
- 三个入口：`ImageSearchGUI.exe`（图形界面）、`ImageSearchCLI.exe`（命令行）、
  `ImageSearchWeb.exe`（Web 界面，需系统 WebView2 运行时）
- 各分卷 SHA256 见本页附件 `SHA256SUMS.txt`

---

# 本次更新（v3.5.2-beta）

## 本版定位

本版是 `v3.5.1-beta` 之后的 bugfix 预发行，重点是：

1. P0 正确性问题修复；
2. 全量/增量建库的内存防崩；
3. 跨后端归一化、检查点/缓存签名闭环；
4. 分盘插件的多热图源、锁定、MD5 安全校验与完整 CLI；
5. 一些长期需要但此前未收口的兼容性修复。

**明确说明：本版不宣称整体建库提速。** 前一轮尝试的纯性能实验
（无序解码/双通道队列、独立 GPU 预处理流、PNG RGB/SIMD 旁路、
异步检查点写线程、同大小预去重、`Config.prep` 默认改为 `torch`）
均未通过同条件全库 A/B 验收，已回退，不在本版中作为性能卖点。
libdeflate/zlib inflate 本体、JPEG 解码本体、粗筛高斯模糊仍属于后续攻坚项。

## P0 正确性与内存安全

- **P0-1 混合批次检查点**：特征缓存命中、原始 RGB、预处理张量、完整特征混在同一批次时，
  不再因后续重新分配 `rows` 而丢失已命中行；输出前统一校验特征维度并 L2 归一化。
- **P0-2 `extract_batch` 归一化**：不再绕过 `_forward()` 的内联前向；
  CUDA / CPU / OpenVINO 下与 `_forward` 使用同一归一化口径。
- **P0-3 归一化与 OpenVINO 兼容**：
  - `prep="torch"` 统一输出未归一化 `[0,1]`，在各后端 `_forward()` 中恰好归一化一次；
  - 修复 OpenVINO 将 `device="openvino"` 误传给 PyTorch 的问题；
  - OpenVINO 支持独立 `forward_rgb`、单线程查询只解码一次；
  - OpenVINO 与 `tile_mp` 多进程调度不再混用，自动回退线程路径；
  - 保留 `Config.prep` 默认值 `"cpu"`，不静默改变已有索引语义。
- **P0-4 多进程瓦片槽位**：槽位尺寸按 `max(tile+overlap+2, min_side)` 分配，
  修复 643~767px 图片在多进程瓦片中丢失/越界的问题。
- **P0-5 瓦片前向故障处理**：`forward_gpu` 返回 `None` 或行数不匹配时显式失败；
  失败重试覆盖同一 `(img, tile)`，不再追加重复/残留行。
- **P0-6 PNG 边界保护**：`png_fast` 增加解压预期值上限保护，异常尺寸回退到安全解码路径。
- **内存防崩**：
  - `stream_decode` 增加字节预算与在途内存上限；
  - 及时释放解码后的 `data`、原始 RGB、张量和中间结果；
  - 流式 `forward_rgb` / `forward_gpu` 逐张释放；
  - 保留队首防死锁路径，避免大图密集区 OOM。

## 检查点与缓存签名

- `FeatureCheckpoint` 增加并严格校验：
  - `norm_contract`；
  - `norm_on_gpu`；
  - 旧版本缺少归一化契约的 manifest 自动失效，不再冒险复用。
- `TorchPrepCache` 升级到 v3 签名，旧 v2 缓存自动 miss，不静默混用。
- `db_root` 修复为真实图库根，不再误写 `.gallery_index`。
- CLI `--tile-decode-slots` 默认值漂移修复；`tile_mp._spawn_safe` 增加 Windows 多进程入口保护。

## 分盘插件与 CLI

- 分盘插件保持可插拔、默认关闭；主盘保留总索引，分盘只保存图片副本。
- 支持：
  - 多个热图源；
  - 有且只有一个热图盘；
  - 全量构建复制到全部目标；
  - 增量只扫描热图源、只写入热分盘；
  - 索引锁定/解锁；
  - 图源目录与分盘目录双表；
  - 右键多选设置/取消热图源；
  - 分盘复制阶段的进度与状态日志。
- 删除原图必须具备：
  - 目标文件存在；
  - 目标 MD5 与索引一致；
  - 全部分盘校验成功；
  - 任一缺失/冲突/复制失败都会中止删除并保留源文件。
- 新增/补全 CLI：
  - `disk-split`（别名 `split`）查询、配置、扫描、锁定/解锁、同步；
  - `add --use-hot-sources` 只扫描热图源并增量入库；
  - `stats --json`；
  - JSON 输出与退出码说明。
- BMP 格式继续使用文件头探测、OpenCV 快速路径和 Pillow 兜底。

## 本轮未包含的内容

- 未修改 libdeflate / zlib 的 inflate 算法本体；
- 未修改 JPEG 解码/IDCT/YCbCr 转换本体；
- 未修改粗筛 `2~8 MP` GaussianBlur；
- 未完成全库性能 A/B，不提供“整体提速”数据；
- 未对 PSD/PSB/CLIP/GIF/AVIF/HEIC 等额外图片格式做适配；
  默认图片扩展名仍为 `.bmp/.jpeg/.jpg/.png/.tif/.tiff/.webp`。

## 验证状态

本轮在 Windows 环境执行并通过：

- `python -E -m compileall -q hybrid_search devtools main.py`
- `python -E devtools/verify_p0_rework.py`：7 项测试通过
- `python -E devtools/verify_cli_defaults.py`：0/14 漂移
- `python -E devtools/verify_phase_events.py`
- `python -E devtools/verify_web_gui.py --no-window`

GitHub Actions 构建前还会在 runner 上现场生成：

- `frontend/dist`（Vue/Vite Web 界面资产）；
- `hybrid_search/native/_pngfast.cp312-win_amd64.pyd`（原生 PNG 模块）。

打包后的自检会检查三个 exe、resnet18 权重、原生 PNG 模块和 Web 前端资产；
任一缺失都会让工作流失败，不再发布缺少界面或缺少原生模块的包。

已知历史遗留（未在本版中伪装为通过）：

- `verify_service.py`：`PARAM_FIELDS` 仍缺部分 v3.5 配置字段；
- `verify_fused_rollback.py`：4 个旧瓦片 mock 与当前主动抛错语义不匹配；
- `verify_tile_flush_clock.py`：历史异步 mock 失配；
- `verify_store.py` 第 8 步：本机旧 `prep=torch` 瓦片索引与默认 `prep=cpu` 配置不匹配；
- 18 个依赖交互窗口、外部基线或长跑的 `verify_*.py` 未在本轮运行。

详细审计与实验记录保存在开发工作区（不随 Release 安装包分发）。

## 升级与迁移提示

- 本版对“检查点/预处理缓存签名”更严格，旧缓存和旧检查点可能自动失效，这是预期行为。
- 若已有索引的 `meta.prep` 与当前默认值不同，CLI 需显式指定
  `--prep cpu` 或 `--prep torch`，否则会被兼容性校验拒绝。
- 修改索引/特征/路径参数后，建议先备份索引和配置，再重建。
- 本版是预发行；生产环境升级前请保留旧版本与索引备份。
