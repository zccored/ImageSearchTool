# 图像格式支持与缺口（2026-12-18）

## 已支持

| 格式 | 默认扩展名 | 解码路径 | 优化状态 |
|---|---|---|---|
| JPEG | `.jpg` `.jpeg` | OpenCV 域缩放 → Pillow 兜底 | 大图域缩放；EXIF 方向 |
| PNG | `.png` | libdeflate + 原生反滤波 → OpenCV/Pillow 兜底 | 快速路径；普通 PNG 跳过二次像素解码 |
| WebP | `.webp` | OpenCV → Pillow 兜底 | 域缩放 |
| BMP | `.bmp` | 文件头探测 + OpenCV（全尺寸/域缩放）→ Pillow 兜底 | **已加快速路径；1/24/32-bit/调色板实测可用** |
| TIFF | `.tif` `.tiff` | Pillow | 无 OpenCV 快速路径/域缩放；多页只取首帧 |

## 仍缺

- **GIF**：不在默认扩展名；加入后可走 Pillow，但动画只取首帧，未验证。
- **AVIF / HEIC**：默认不支持；HEIC 通常需要 `pillow-heif`，当前包未保证包含。
- **JPEG XL / ICO / 其他**：不在默认列表，未做解码验证。
- **视频**：`.mp4/.webm` 不是图片索引格式，不会入库。
- **TIFF 优化**：仍走 Pillow 全尺寸，缺 OpenCV 快速路径/域缩放。
- **16-bit/RLE/OS2 BMP**：依赖 OpenCV 失败后的 Pillow 兜底，未作为快速路径保证。
- **BMP 透明度**：索引按 RGB 处理，alpha 丢弃（与其他格式一致）。
- **解码器版本记录**：索引 meta 没有记录 BMP/缩放策略；大 BMP 域缩放会改变特征，旧 BMP 索引领取前应重建或验证。
- **分盘分发**：分发器只按索引路径复制；未入索引的格式（GIF/AVIF/HEIC/视频）仍不会出现在分盘。
