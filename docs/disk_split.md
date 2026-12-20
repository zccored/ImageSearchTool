# 分盘同步插件（可插拔，默认关闭）

## 行为

- **主盘**：构建索引、保存总索引（`<gallery>/.gallery_index/gallery.*`），也保留主图库文件。
- **分盘**：只保存图片副本，不保存索引。
- 主盘构建/增量完成后，插件按索引路径把文件 **复制** 到分盘目录：
  - 不移动主盘文件；
  - 不重写 `paths.npy` / `fine_paths.npy`；
  - 不建立硬链接/符号链接；
  - 目标已存在且 MD5 相同 → 跳过；
  - 目标同名但内容不同 → 跳过并告警，不覆盖；
  - MD5 直接使用索引里的 `gallery.md5s.npy`，沿用原建库的 MD5/去重逻辑。
- 分盘配置保存在主盘 `.gallery_index/disk_split.json`：
  ```json
  {
    "version": 1,
    "enabled": true,
    "locked": true,
    "targets": ["D:\\kemono", "E:\\bilibili"],
    "source_root": "F:\\视频"
  }
  ```
- 扫描分盘/主图库时，若插件已启用且总索引存在，扫描直接读取 `gallery.paths.npy`（主盘路径缺失时回退到分盘相对路径），**不递归遍历图库目录**；扫描完成后 `locked=true`。
- 锁定后 GUI 禁止增删分盘目录；需要改目录先点“解锁索引”。构建/增量由主流程显式触发，完成后插件会重新复制并锁定。
- 插件模块 `hybrid_search/disk_split.py` 可以删除：GUI/CLI/Service 对它的引用都是可选 import，删除后等价于没有分盘功能。

## GUI

左侧参数 Notebook 新增 **「分盘」** 页：

1. 勾选「启用分盘复制（默认关闭）」；
2. 点「添加目录…」选择分盘目录（可以不同文件夹/盘符）；
3. 下方列表显示分盘目录与状态；无目录或未启用时整表灰色；
4. 列表带横向/纵向滚动条，避免超出左栏；
5. 支持移除、立即同步、锁定/解锁索引。

## 打包

`image-search.spec` 已包含 `hybrid_search.disk_split` hidden import。






