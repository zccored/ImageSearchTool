# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# ImageSearchTool · 图库检索管理器 — CLI 子命令与参数：build/add/build-fine/build-tiles/add-tiles/search/eval/ingest/bench/stats/compact
# Copyright (C) 2026 zccored
#
# 本程序是自由软件：你可以再发布和/或修改它，但必须遵守 GNU Affero 通用公共
# 许可证 v3.0（AGPL-3.0-only）的条款；本程序不提供任何担保。完整条款见根目录 LICENSE。
# This program is free software under the GNU Affero General Public License
# v3.0 (AGPL-3.0-only), WITHOUT ANY WARRANTY. See the LICENSE file for terms.
# ---------------------------------------------------------------------------

"""
命令行入口：python main.py <子命令> [参数]

子命令：
  build      从零构建索引（粗筛 + 可选 ResNet 全库索引）
  add        增量入库（只处理新路径/新内容）
  build-fine 对已有粗筛索引补建 ResNet 全库索引
  search     以图搜图（二值法粗筛 + ResNet 精排两级流水线）
  eval       批量召回率评估（配合 make_test_dataset.py 生成的分组数据）
  stats      索引统计

所有命令都支持 --prefix 指定索引前缀（默认 ./gallery）。
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import sys
import time
from typing import List, Optional

from .config import Config
from .engine import Hit, HybridEngine, Outcome
from .io_utils import LOGGER, collect_images, drain_stderr_noise, setup_logging
from .visuals import save_contact_sheet


def _flag(a: argparse.Namespace, name: str, dflt=False):
    """Namespace 里可能没有的属性安全读取（不同子命令参数集不同）。"""
    return getattr(a, name, dflt)


def _val(a: argparse.Namespace, name: str, dflt=None):
    return getattr(a, name, dflt)


# ---------------------------------------------------------------------------
# 参数：每个子命令都注册 --prefix；建库/检索相关开关只在需要时注册
# ---------------------------------------------------------------------------
def _add_prefix(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--prefix", default="./gallery",
                    help="索引文件前缀（生成 <前缀>.meta.json/.coarse.npz/.fine.npz）")


def _add_feature_args(sp: argparse.ArgumentParser) -> None:
    """粗筛特征与精排模型相关的可调参数。"""
    sp.add_argument("--coarse-size", type=int, default=64, help="二值指纹边长")
    sp.add_argument("--blur", type=int, default=5, help="二值化前高斯模糊核（奇数）")
    sp.add_argument("--no-hu", action="store_true", help="关闭 Hu 矩特征")
    sp.add_argument("--no-fp", action="store_true", help="关闭二值指纹特征")
    sp.add_argument("--hu-weight", type=float, default=0.35, help="Hu 矩融合权重")
    sp.add_argument("--fp-weight", type=float, default=0.65, help="指纹融合权重")
    sp.add_argument("--invert-binary", action="store_true",
                    help="白像素过半时取反二值图")
    sp.add_argument("--binarize-norm", choices=["none", "eq", "quantile"],
                    default=None,
                    help="二值化前的亮度/对比度归一化（不指定用 Config 默认，现为 none）；"
                         "eq=直方图均衡（实测把调色/裁切漏筛降到 0%%）；"
                         "改动会改变指纹，必须重建索引")
    sp.add_argument("--model", default="resnet18",
                    help="ResNet 型号：resnet18/34/50/101/152")
    sp.add_argument("--device", default="auto", help="auto / cuda / cpu")
    sp.add_argument("--backend", choices=["auto", "torch", "openvino"], default=None,
                    help="推理后端；auto=有 CUDA 先 torch，否则 OpenVINO iGPU/CPU")
    sp.add_argument("--openvino-device", default=None,
                    help="auto/GPU/GPU.0/CPU（仅 backend=openvino）")
    sp.add_argument("--openvino-model", default=None,
                    help="OpenVINO IR 路径（默认包内 model/resnet18.xml）")
    sp.add_argument("--no-fp16", action="store_true", help="GPU 上禁用 FP16")
    sp.add_argument("--batch", type=int, default=0, help="精排批大小（0=自动）")
    sp.add_argument("--prep", choices=["cpu", "torch"], default=None,
                    help="预处理实现：cpu=PIL；torch=同源 torch 算子（GPU/CPU 同一套数学）")
    sp.add_argument("--prep-batch", type=int, default=None,
                    help="GPU 批量预处理张数（0=逐张；建议 8~64，配合 --batch）")
    sp.add_argument("--no-store-fine", action="store_true",
                    help="不预构建 ResNet 全库索引（查询时对候选实时抽特征）")
    sp.add_argument("--no-dedup", action="store_true", help="不做 MD5 内容去重")
    sp.add_argument("--workers", type=int, default=0,
                    help="粗筛特征提取并行线程数（0=自动<=8，1=串行）")
    sp.add_argument("--decode-workers", type=int, default=0,
                    help="精排解码/预处理并行线程数（0=自动<=8，CPU 解码与"
                         "GPU 前向重叠）")
    sp.add_argument("--torch-threads", type=int, default=0,
                    help="torch 推理线程数（0=保持默认）")
    sp.add_argument("--opencv-threads", type=int, default=None,
                    help="OpenCV 内部线程数（0=保留外部设置；不传用 Config 默认）；"
                         "进程首次任务前生效，修改需重启；外层解码仍并行")
    # ⚠️ 默认 None = **不覆盖** Config（见 _apply_feature_args）：
    # 各子命令的 argparse 默认值必须与 config.py 对齐，否则会出现
    # “build 写进 meta 的参数 ≠ stats/compact 读到的一致性基准” → 索引被拒绝打开。
    sp.add_argument("--png-decoder", choices=["cv2", "imagecodecs", "pillow", "libdeflate", "libdeflate_compat"],
                    default=None,
                    help="PNG 解码器（不指定时用 Config 默认值，现为 libdeflate）；"
                         "cv2=OpenCV/libpng；imagecodecs="
                         "libpng 1.6.58+zlib-ng（实测大 PNG 快 21%%、小 PNG 快 11%%，"
                         "输出逐位一致，需 pip install imagecodecs，缺库自动回退）；"
                         "pillow=安静但慢（0.70~0.74x）；libdeflate=libdeflate 解 IDAT + "
                         "原生反滤波（纯 inflate 实测 1526 MB/s vs cv2 全解码 365 MB/s，"
                         "只覆盖 8bit 非交错 RGB/RGBA，其余与缺库情况自动回退 cv2）")
    sp.add_argument("--png-fast-scratch-mb", type=float, default=32.0,
                    help="libdeflate 路径每线程 scratch 缓冲上限 MB（默认 32；0=不复用）")
    sp.add_argument("--big-decode-conc", type=int, default=16,
                    help="大图(>12MP)解码并发上限（受内存约束，14核/16GB 建议 "
                         "16~20；1=串行）")
    sp.add_argument("--tile-decode-slots", type=int, default=None,
                    help="瓦片建库同时解码的原图数上限（配合上面并发门；不指定时取 Config 默认 24）")
    sp.add_argument("--tile-flush-ms", type=int, default=20,
                    help="瓦片建库 GPU 批最长等待毫秒（小=批碎，大=批整）")
    sp.add_argument("--fast-load", action="store_true",
                    help="新索引用侧车 .npy 存储（可 mmap：加载更快、常驻内存"
                         "更省；**不指定时用 Config 默认**，现为开；"
                         "已有索引可用 compact 就地转换）")
    sp.add_argument("--no-prep-cache", action="store_true",
                    help="关闭预处理缓存（默认开启：重复建库跳过读盘与解码）")
    sp.add_argument("--no-silence-png", action="store_true",
                    help="不屏蔽 libpng 的 iCCP/cHRM stderr 噪音"
                         "（默认屏蔽：终端不刷屏、不淹没真实错误）")
    sp.add_argument("--ext", action="append", default=None,
                    help="额外支持的图片扩展名（可多次，如 .gif）")
    sp.add_argument("--coarse-k", type=int, default=300,
                    help="粗筛保留候选数")
    sp.add_argument("--fine-whiten", action="store_true",
                    help="检索时使用精排白化侧车（需先运行 whiten 生成；"
                         "各向异性下可把 0.85 阈值带拉回可用区间）")
    sp.add_argument("--no-exclude-self", action="store_true",
                    help="不剔除“查询图自身”这个结果")
    sp.add_argument("--no-progress", action="store_true",
                    help="关闭实时进度输出（默认开启：阶段/计数/百分比/吞吐/ETA）")


def _apply_feature_args(cfg: Config, a: argparse.Namespace) -> None:
    """把命令行值应用到 Config（仅设置本子命令出现过的参数）。"""
    cfg.coarse_size = _val(a, "coarse_size", cfg.coarse_size)
    cfg.coarse_blur = _val(a, "blur", cfg.coarse_blur)
    cfg.use_hu = not _flag(a, "no_hu")
    cfg.use_fp = not _flag(a, "no_fp")
    cfg.hu_weight = float(_val(a, "hu_weight", cfg.hu_weight))
    cfg.fp_weight = float(_val(a, "fp_weight", cfg.fp_weight))
    cfg.invert_binary = _flag(a, "invert_binary")
    if _val(a, "binarize_norm", None):
        cfg.binarize_norm = str(a.binarize_norm)
    cfg.model = _val(a, "model", cfg.model)
    cfg.device = _val(a, "device", cfg.device)
    if getattr(a, "backend", None):
        cfg.backend = str(a.backend)
    if getattr(a, "openvino_device", None):
        cfg.openvino_device = str(a.openvino_device)
    if getattr(a, "openvino_model", None):
        cfg.openvino_model = str(a.openvino_model)
    cfg.fp16 = not _flag(a, "no_fp16")
    cfg.batch = int(_val(a, "batch", cfg.batch))
    if _val(a, "prep", None) is not None:
        cfg.prep = str(a.prep)
    if _val(a, "prep_batch", None) is not None:
        cfg.prep_batch = int(a.prep_batch)
    cfg.store_fine = not _flag(a, "no_store_fine")
    cfg.dedup = not _flag(a, "no_dedup")
    if _flag(a, "fine_whiten", False):
        cfg.fine_whiten = True
    cfg.workers = int(_val(a, "workers", cfg.workers))
    cfg.decode_workers = int(_val(a, "decode_workers", cfg.decode_workers))
    cfg.torch_threads = int(_val(a, "torch_threads", cfg.torch_threads))
    if _val(a, "opencv_threads", None) is not None:
        cfg.opencv_threads = int(a.opencv_threads)
    if _val(a, "png_decoder", None):         # CLI 显式指定时才覆盖 Config 默认
        cfg.png_decoder = a.png_decoder
    cfg.png_fast_scratch_mb = float(_val(a, "png_fast_scratch_mb",
                                         getattr(cfg, "png_fast_scratch_mb", 32.0)))
    cfg.big_decode_conc = int(_val(a, "big_decode_conc", cfg.big_decode_conc))
    if _val(a, "tile_decode_slots", None) is not None:
        cfg.tile_decode_slots = int(a.tile_decode_slots)
    cfg.tile_flush_ms = int(_val(a, "tile_flush_ms", cfg.tile_flush_ms))
    if _flag(a, "fast_load", False):          # store_true：只在显式传参时覆盖 Config
        cfg.fast_load = True
    cfg.silence_png_warnings = not _flag(a, "no_silence_png")
    cfg.prep_cache = not _flag(a, "no_prep_cache")
    cfg.coarse_k = int(_val(a, "coarse_k", cfg.coarse_k))
    cfg.exclude_self = not _flag(a, "no_exclude_self")
    ext = _val(a, "ext")
    if ext:
        cfg.extensions = tuple(sorted(
            set(cfg.extensions)
            | {e if e.startswith(".") else "." + e for e in ext}))


# ---------------------------------------------------------------------------
# build / add / build-fine（带双阶段实时进度：粗筛 → ResNet）
# ---------------------------------------------------------------------------
def _mk_progress(a: argparse.Namespace, total_phases: int):
    """按 --no-progress 与终端情况创建渲染器；禁用时返回 None。"""
    if _flag(a, "no_progress"):
        return None
    from .progress import CliPhaseProgress
    return CliPhaseProgress(total_phases=total_phases)


def _sync_disk_split(prefix: str, incremental: bool = False) -> None:
    """可选分盘插件：构建/增量后复制文件；模块缺失时无动作。"""
    try:
        from .disk_split import sync_after_index
        rep = sync_after_index(prefix, force=True, incremental=incremental)
        if rep:
            LOGGER.info("分盘同步：%r", rep)
    except ImportError:
        pass
    except Exception as e:                                  # noqa: BLE001
        LOGGER.warning("分盘同步失败（索引已保留）：%r", e)


def _split_status(prefix: str) -> dict:
    """磁盘插件状态，CLI 输出与 JSON 的共同数据源。"""
    from . import disk_split
    c = disk_split.load_config(prefix)
    n = 0
    meta = os.path.abspath(prefix) + ".meta.json"
    try:
        with open(meta, "r", encoding="utf-8") as fh:
            n = int(json.load(fh).get("n") or 0)
    except Exception:
        pass
    return {
        "prefix": os.path.abspath(prefix),
        "enabled": bool(c.get("enabled")),
        "locked": bool(c.get("locked")),
        "delete_source": bool(c.get("delete_source")),
        "source_root": c.get("source_root") or "",
        "sources": list(c.get("sources") or []),
        "hot_sources": list(c.get("hot_sources") or []),
        "targets": list(c.get("targets") or []),
        "hot_target": c.get("hot_target") or "",
        "active_sources": list(c.get("active_sources") or []),
        "index_targets": list(c.get("index_targets") or []),
        "index_exists": disk_split.index_exists(prefix),
        "index_count": n,
        "last_scan": c.get("last_scan") or "",
        "last_sync": c.get("last_sync") or "",
        "copied": int(c.get("copied") or 0),
        "skipped": int(c.get("skipped") or 0),
        "deleted": int(c.get("deleted") or 0),
    }


def _print_split_status(st: dict) -> None:
    print("分盘插件: " + ("启用" if st["enabled"] else "关闭"))
    print("索引前缀: " + st["prefix"])
    print("索引: " + ("存在" if st["index_exists"] else "不存在") +
          " / %d 条" % st["index_count"])
    print("锁定: " + ("是" if st["locked"] else "否") +
          "  删除原图: " + ("开" if st["delete_source"] else "关"))
    print("主库根: " + st["source_root"])
    print("图源(%d):" % len(st["sources"]))
    for x in st["sources"]:
        print("  - " + x + ("  [热图源]" if x in st["hot_sources"] else ""))
    print("热图源(%d):" % len(st["hot_sources"]))
    for x in st["hot_sources"]:
        print("  - " + x)
    print("自动索引配对(%d):" % len(st.get("index_targets") or []))
    for i, (s, t) in enumerate(zip(st.get("active_sources") or [],
                                  st.get("index_targets") or []), 1):
        if s or t:
            print("  %d. %s -> %s" % (i, s or "（缺源）", t or "（缺目标）"))
    print("分盘(%d):" % len(st["targets"]))
    for x in st["targets"]:
        print("  - " + x + ("  [热索引]" if x == st["hot_target"] else ""))
    print("上次扫描: %s  上次同步: %s" %
          (st["last_scan"] or "-", st["last_sync"] or "-"))


def cmd_disk_split(cfg: Config, a: argparse.Namespace) -> int:
    """disk-split：配置控制/多热图源/同步/扫描，适合无 GUI 流水线。"""
    from . import disk_split
    prefix = a.prefix
    c = disk_split.load_config(prefix)
    # 判断是否改了配置字段
    add_edit = bool(
        a.clear_sources or a.add_source or a.remove_source
        or a.clear_hot_sources or a.add_hot_source or a.remove_hot_source
        or a.clear_targets or a.add_target or a.remove_target
        or a.hot_target is not None or a.source_root is not None
        or a.split_enabled is not None or a.split_delete_source is not None)
    unlocked = (a.split_lock is False)
    if c.get("locked") and add_edit and not unlocked:
        raise ValueError("索引已锁定：请先 --unlock 或 --lock 之后再做状态修改")
    if a.split_lock is False:
        c["locked"] = False
    if add_edit:
        if a.source_root is not None:
            c["source_root"] = os.path.abspath(a.source_root)
        root = c.get("source_root") or disk_split.source_root(prefix)
        sources = list(c.get("sources") or [])
        if a.clear_sources:
            sources = []
        for x in (a.add_source or []):
            p = os.path.abspath(x)
            if os.path.normcase(p) != os.path.normcase(os.path.abspath(root))                     and disk_split._safe_rel(p, root) is None:
                raise ValueError("图源必须在主图库根目录下: " + p)
            if p not in sources:
                sources.append(p)
        for x in (a.remove_source or []):
            p = os.path.abspath(x)
            sources = [s for s in sources if os.path.normcase(s) != os.path.normcase(p)]
        if any(os.path.normcase(s) != os.path.normcase(os.path.abspath(root))
               and disk_split._safe_rel(s, root) is None for s in sources):
            raise ValueError("图源必须在主图库根目录下")
        # targets
        targets = list(c.get("targets") or [])
        if a.clear_targets:
            targets = []
        for x in (a.add_target or []):
            p = os.path.abspath(x)
            if disk_split._overlaps(p, root):
                raise ValueError("分盘目录不能与主图库根重叠: " + p)
            if p not in targets:
                targets.append(p)
        for x in (a.remove_target or []):
            p = os.path.abspath(x)
            targets = [t for t in targets if os.path.normcase(t) != os.path.normcase(p)]
        # hot sources
        hs = list(c.get("hot_sources") or [])
        if a.clear_hot_sources:
            hs = []
        for x in (a.add_hot_source or []):
            p = os.path.abspath(x)
            if p not in sources:
                raise ValueError("热图源不在 sources 中（先 --add-source）: " + p)
            if p not in hs:
                hs.append(p)
        for x in (a.remove_hot_source or []):
            p = os.path.abspath(x)
            hs = [t for t in hs if os.path.normcase(t) != os.path.normcase(p)]
        hs = [x for x in hs if x in sources]
        # target hot
        hot_target = c.get("hot_target") or ""
        if a.hot_target is not None:
            hot_target = os.path.abspath(a.hot_target) if str(a.hot_target).strip() else ""
            if hot_target and hot_target not in targets:
                raise ValueError("hot-target 不在分盘目录列表中: " + hot_target)
        if hot_target not in targets:
            hot_target = targets[0] if targets else ""
        c["sources"] = sources
        c["hot_sources"] = hs
        c["hot_source"] = hs[0] if hs else ""
        c["targets"] = targets
        c["hot_target"] = hot_target
        if a.split_enabled is not None:
            c["enabled"] = bool(a.split_enabled)
        if a.split_delete_source is not None:
            c["delete_source"] = bool(a.split_delete_source)
    if a.split_lock is True:
        c["locked"] = True
    if add_edit or a.split_lock is not None:
        c = disk_split.reconcile_auto(c)
        disk_split.save_config(prefix, c)

    out = {"status": _split_status(prefix)}
    if a.scan:
        paths = disk_split.scan_index_paths(prefix)
        out["scan"] = {"count": len(paths), "paths": list(paths)}
        out["status"] = _split_status(prefix)
    if a.sync:
        if c.get("locked") and not a.force:
            raise ValueError("索引已锁定：请先 --unlock 或加 --force 后同步")
        inc = bool(a.incremental)
        rep = disk_split.sync_after_index(prefix, force=bool(a.force),
                                          incremental=inc)
        out["sync"] = rep
        out["status"] = _split_status(prefix)
    if a.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        _print_split_status(out["status"])
        if "scan" in out:
            print("索引扫描: %d 张" % out["scan"]["count"])
        if "sync" in out:
            print("同步: " + json.dumps(out["sync"], ensure_ascii=False))
    return 0


def cmd_build(cfg: Config, a: argparse.Namespace) -> int:
    eng = HybridEngine(cfg)
    # 需 ResNet 时融合建库（fused），否则纯粗筛 —— 均为单阶段进度
    phases = 1
    p = _mk_progress(a, phases)
    try:
        n = eng.build(a.prefix, a.img_dir, limit=_val(a, "limit"),
                      force=a.force, progress=p)
        _sync_disk_split(a.prefix, incremental=False)
    except FileExistsError as e:
        LOGGER.error("%s", e)
        if p:
            p.finish()
        return 2
    except Exception as e:                                  # noqa: BLE001
        LOGGER.error("build 失败：%r", e)
        if p:
            p.finish()
        return 1
    finally:
        if p:
            p.finish()
    LOGGER.info("build 完成：%d 张 -> %s.*", n, a.prefix)
    return 0


def cmd_add(cfg: Config, a: argparse.Namespace) -> int:
    eng = HybridEngine(cfg)
    # 需要 ResNet 精排时走“融合单遍解码”；仅粗筛时也是单阶段
    phases = 1
    p = _mk_progress(a, phases)
    try:
        use_auto = _flag(a, "use_auto_sources", False)
        if use_auto or _flag(a, "use_hot_sources", False):
            if a.img_dir:
                raise ValueError("--use-auto-sources / --use-hot-sources 不能同时指定 img_dir")
            from . import disk_split
            scfg = disk_split.load_config(a.prefix)
            if not scfg.get("enabled"):
                raise ValueError("分盘插件未启用：先 disk-split --enable")
            if use_auto:
                srcs = disk_split.incremental_sources(a.prefix)
                if not srcs:
                    raise ValueError("自动索引没有可扫描源目录：先配置 sources / 自动索引配对")
            else:
                hot = disk_split.hot_sources(a.prefix)
                if not hot:
                    raise ValueError("没有热图源：先 disk-split --add-hot-source")
                srcs = hot
            paths = []
            seen = set()
            for d in srcs:
                if not os.path.isdir(d):
                    raise FileNotFoundError("图源不存在: " + d)
                for pth in collect_images(d, cfg.extensions):
                    k = os.path.normcase(os.path.abspath(pth))
                    if k not in seen:
                        seen.add(k)
                        paths.append(pth)
            if a.limit is not None and a.limit > 0:
                paths = paths[:a.limit]
            eng.add(a.prefix, paths=paths, progress=p)
        else:
            if not a.img_dir:
                raise ValueError("add 需要 img_dir 或 --use-hot-sources")
            eng.add(a.prefix, a.img_dir, limit=_val(a, "limit"), progress=p)
        _sync_disk_split(a.prefix, incremental=True)
    finally:
        if p:
            p.finish()
    return 0


def cmd_build_fine(cfg: Config, a: argparse.Namespace) -> int:
    eng = HybridEngine(cfg)
    eng.open(a.prefix)
    p = _mk_progress(a, 1)
    try:
        n = eng.build_fine(a.prefix, progress=p)
    finally:
        if p:
            p.finish()
    LOGGER.info("build-fine 完成：%d 张 -> %s.fine.npz", n, a.prefix)
    return 0


def cmd_whiten(cfg: Config, a: argparse.Namespace) -> int:
    """为已有精排索引生成白化侧车（不重建索引、不改粗筛）。

    产物：<prefix>.whiten.npz（mu + W）与 <prefix>.fine_white.npy（白化后特征）。
    检索端加 --fine-whiten 即启用；删除侧车即回退。
    """
    import numpy as np

    from . import whiten
    from .store import IndexFiles

    prefix = os.path.abspath(a.prefix)
    files = IndexFiles(prefix)
    if not files.meta_exists():
        LOGGER.error("索引不存在：%s.*（先 build / build-fine）", prefix)
        return 2
    if whiten.exists(prefix) and not bool(_flag(a, "force", False)):
        LOGGER.error("白化侧车已存在：%s（加 --force 覆盖）",
                     whiten.transform_path(prefix))
        return 3
    storage = files.storage_of()
    if not files.fine_exists(sidecar=storage == "sidecar"):
        LOGGER.error("该索引没有精排特征（fine），无法白化；先 build-fine")
        return 4

    t0 = time.time()
    fine = files.load_fine(mmap=True, sidecar=storage == "sidecar")
    feats = np.asarray(fine["features"], dtype=np.float32)
    n, d = feats.shape
    mode = str(_val(a, "mode", "zca"))
    dims = int(_val(a, "dims", 0) or 0)
    LOGGER.info("拟合白化：%d × %d（mode=%s, dims=%s）", n, d, mode, dims or "全部")
    fitted = whiten.fit_and_write(prefix, feats, mode=mode, dims=dims,
                                  eps=float(_val(a, "eps", 1e-6)))
    meta = fitted["meta"]
    LOGGER.info("完成：%d → %d 维，用时 %.1f s；侧车 %s / %s",
                meta["dims_in"], meta["dims_out"], time.time() - t0,
                os.path.basename(whiten.transform_path(prefix)),
                os.path.basename(whiten.whitened_path(prefix)))
    LOGGER.info("启用：search --fine-whiten（或 Config.fine_whiten=True）")
    return 0


# ---------------------------------------------------------------------------
# build-tiles / add-tiles：瓦片（局部）索引
# ---------------------------------------------------------------------------
def cmd_build_tiles(cfg: Config, a: argparse.Namespace) -> int:
    from .tile_index import build_tiles

    eng = HybridEngine(cfg)
    p = _mk_progress(a, 1)
    prog = (lambda d, t: p(d, t, "tiles")) if p else None
    try:
        from .io_utils import collect_images
        paths = collect_images(os.path.abspath(a.img_dir), cfg.extensions,
                               limit=_val(a, "limit", None))
        n = build_tiles(eng, os.path.abspath(a.prefix), paths=paths,
                        force=a.force, progress=prog,
                        tile=int(_val(a, "tile", 512)),
                        overlap=float(_val(a, "overlap", 0.25)),
                        min_side=int(_val(a, "min_side", 768)))
    except FileExistsError as e:
        LOGGER.error("%s", e)
        if p:
            p.finish()
        return 2
    finally:
        if p:
            p.finish()
    LOGGER.info("build-tiles 完成：%d 个瓦片 -> %s.*", n, a.prefix)
    return 0


def cmd_add_tiles(cfg: Config, a: argparse.Namespace) -> int:
    from .tile_index import add_tiles

    eng = HybridEngine(cfg)
    p = _mk_progress(a, 1)
    prog = (lambda d, t: p(d, t, "tiles")) if p else None
    try:
        prefix = os.path.abspath(a.prefix)
        eng.open(prefix)
        n = add_tiles(eng, prefix, img_dir=os.path.abspath(a.img_dir),
                      progress=prog)
    finally:
        if p:
            p.finish()
    LOGGER.info("add-tiles 完成：+%d 个瓦片 -> %s.*", n, a.prefix)
    return 0


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------
def cmd_search(cfg: Config, a: argparse.Namespace) -> int:
    if not os.path.exists(a.query):
        LOGGER.error("查询图不存在: %s", a.query)
        return 2
    mode = _val(a, "mode", "full")
    if mode == "full":
        eng = HybridEngine(cfg)
        eng.open(a.prefix)
        out = eng.search(a.query, coarse_k=a.coarse_k, top_k=a.top_k)
        _print_outcome(out)
        _dump_json(out, a.json) if a.json else None
        return 0
    from .tile_index import tiles_prefix_of
    tiles_prefix = os.path.abspath(_val(a, "tiles_prefix") or tiles_prefix_of(a.prefix))
    cand = "exact"  # 历史 --cand 名称兼容，生产瓦片入口统一全覆盖评分。
    if mode == "tiles":
        eng = HybridEngine(cfg)
        eng.open(tiles_prefix)
        out = _search_tiles_mode(eng, a, tiles_prefix)
        _print_tiles_outcome(out, cand)
    else:  # hybrid：全图 + 瓦片两套检索，按原图去重取最高分
        from .tile_index import merge_hybrid

        eng_full = HybridEngine(cfg)
        eng_full.open(a.prefix)
        eng_t = HybridEngine(cfg)
        eng_t.open(tiles_prefix)
        # 与 service 同一条守卫：两侧都真带白化才允许混合比较
        if getattr(cfg, "fine_whiten", False) and (
                getattr(eng_full, "_whiten", None) is None
                or getattr(eng_t, "_whiten", None) is None):
            LOGGER.warning("混合检索：白化侧车不完整（stale 或行数不符），两路统一回退原空间")
            cfg = dataclasses.replace(cfg, fine_whiten=False)
            eng_full = HybridEngine(cfg)
            eng_full.open(a.prefix)
            eng_t = HybridEngine(cfg)
            eng_t.open(tiles_prefix)
        out_full = eng_full.search(a.query, coarse_k=a.coarse_k,
                                   top_k=a.top_k)
        ex = getattr(eng_full, "_extractor", None)
        if ex is not None:
            eng_t._extractor = ex
        out_t = _search_tiles_mode(eng_t, a, tiles_prefix)
        out = merge_hybrid(out_full, out_t, a.query, top_k=a.top_k)
        _print_outcome(out)
        for h in out.hits:
            tag = "局部命中" if h.match_kind == "tile" else (
                "双命中" if h.match_kind == "both" else "整图命中")
            box = "" if h.box is None else \
                f" 框=({int(h.box[0])},{int(h.box[1])})-({int(h.box[2])},{int(h.box[3])})"
            print(f"    [{tag}]{box}")
    if a.save and out.hits:
        save_contact_sheet([h.path for h in out.hits], a.save)
    if a.json:
        _dump_json(out, a.json)
    return 0


def _search_tiles_mode(eng, a: argparse.Namespace, tiles_prefix: str) -> Outcome:
    """在瓦片索引上检索（tiles 模式 / hybrid 的一路）：
    查询图自动按瓦片协议切块(大局部图可命中原图)，小图回退单块。"""
    from .tile_index import search_tiles_tiled

    return search_tiles_tiled(
        eng, a.query, top_k=a.top_k, coarse_k=a.coarse_k,
        method=_val(a, "cand") or "exact",
        lsh_bits=int(_val(a, "lsh_bits", 12)),
        lsh_tables=int(_val(a, "lsh_tables", 8)))


def _print_tiles_outcome(out: Outcome, cand: str) -> None:
    print(f"\n查询图: {out.query}")
    print(f"瓦片库规模: {out.db_size} 块 | 复核候选: {out.coarse_kept} 块"
          + ("（已剔除查询图自身）" if out.self_excluded else ""))
    parts = []
    for k, v in out.times.items():
        if k != "total":
            parts.append(f"{k} {v * 1000:.1f} ms")
    print("耗时: " + " | ".join(parts) + f" | 合计 {out.times.get('total', 0) * 1000:.1f} ms"
          if parts else f"耗时: 合计 {out.times.get('total', 0) * 1000:.1f} ms")
    if not out.hits:
        print("（无结果）")
        return
    print(f"{'#':>3} {'ResNet相似度':>12} {'候选法':>6}  原图文件           命中框")
    for h in out.hits:
        fine = "        n/a" if h.fine_score != h.fine_score \
            else f"{h.fine_score:12.4f}"
        box = "" if h.box is None else \
            f"({int(h.box[0])},{int(h.box[1])})-({int(h.box[2])},{int(h.box[3])})"
        print(f"{h.rank:>3} {fine} {cand:>6}  {os.path.basename(h.path):<24} {box}"
              f"   {h.path}")


def _print_outcome(out: Outcome) -> None:
    print(f"\n查询图: {out.query}")
    print(f"库规模: {out.db_size} 张 | 粗筛候选: {out.coarse_kept} 张"
          + ("（已剔除查询图自身）" if out.self_excluded else ""))
    ms = lambda k: f"{out.times.get(k, 0.0) * 1000:.1f} ms"
    if out.coarse_only:
        print(f"耗时: 合计 {ms('total')}（本次未做 ResNet 精排）")
    else:
        print(f"耗时: 粗筛 {ms('粗筛(特征+扫描)')} | "
              f"精排 {ms('精排(查询特征+打分)')} | 合计 {ms('total')}")
    if not out.hits:
        print("（无结果）")
        return
    print(f"{'#':>3} {'ResNet相似度':>12} {'粗筛分':>7} {'d_hu':>7} {'d_fp':>7}  文件")
    for h in out.hits:
        fine = "        n/a" if h.fine_score != h.fine_score \
            else f"{h.fine_score:12.4f}"
        print(f"{h.rank:>3} {fine} {h.coarse_score:7.3f} {h.d_hu:7.4f} "
              f"{h.d_fp:7.4f}  {h.path}")


def _dump_json(out: Outcome, path: str) -> None:
    payload = {
        "query": out.query,
        "db_size": out.db_size,
        "coarse_kept": out.coarse_kept,
        "coarse_only": out.coarse_only,
        "self_excluded": out.self_excluded,
        "times": {k: round(v, 4) for k, v in out.times.items()},
        "results": [
            {"rank": h.rank, "path": h.path, "fine_score": h.fine_score,
             "coarse_score": h.coarse_score, "d_hu": h.d_hu, "d_fp": h.d_fp,
             "box": list(h.box) if h.box is not None else None,
             "match_kind": h.match_kind}
            for h in out.hits
        ],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    LOGGER.info("结果已写: %s", path)


# ---------------------------------------------------------------------------
# eval：批量召回率（配合 make_test_dataset.py 的分组数据）
# ---------------------------------------------------------------------------
def cmd_eval(cfg: Config, a: argparse.Namespace) -> int:
    """
    数据目录约定（由 make_test_dataset.py 生成）：
      <dataset>/db/      图库，文件名带 g<编号> 分组标记
      <dataset>/queries/ 查询集，文件名带 g<编号>，与 db 中同组为“命中”
    指标：
      粗筛窗口命中率：同组图是否进入粗筛 top coarse_k
      最终 Recall@1/5/10：同组图是否进入最终结果对应名次
    """
    from .io_utils import collect_images

    eng = HybridEngine(cfg)
    eng.open(a.prefix)
    db_group = _groups_of(eng.coarse.paths, a.tag_pattern)
    queries = collect_images(a.queries_dir, cfg.extensions, limit=_val(a, "limit"))
    if not queries:
        LOGGER.error("查询目录无图片: %s", a.queries_dir)
        return 2

    ev = 0
    coarse_window_hit = 0
    recalls = {1: 0, 5: 0, 10: 0}
    fine_used = 0
    t_tot = 0.0
    topk = max(recalls)

    for i, q in enumerate(queries, 1):
        m = re.search(a.tag_pattern, os.path.basename(q))
        if not m:
            LOGGER.warning("跳过无法解析分组名的查询: %s", q)
            continue
        g = int(m.group(1))
        t0 = time.time()
        out = eng.search(q, coarse_k=a.coarse_k, top_k=topk)
        t_tot += time.time() - t0
        ev += 1
        if not out.coarse_only:
            fine_used += 1
        # 粗筛窗口命中：候选路径里是否出现同组图
        cand_paths = [c[1] for c in eng.coarse.coarse_search(q, a.coarse_k)]
        if any(db_group.get(p) == g for p in cand_paths):
            coarse_window_hit += 1
        # 最终结果 Recall@k
        for k in recalls:
            if any(h.rank <= k and db_group.get(h.path) == g for h in out.hits):
                recalls[k] += 1
        if i % 20 == 0:
            LOGGER.info("eval 进度 %d/%d", i, len(queries))

    if ev == 0:
        LOGGER.error("没有可评估的查询")
        return 2
    print("\n===== 召回率评估 =====")
    print(f"查询数: {ev}（ResNet 精排可用: {fine_used}）| 图库: {eng.coarse.size} 张")
    print(f"粗筛窗口命中率(top {a.coarse_k}): "
          f"{coarse_window_hit / ev * 100:.1f}%")
    for k in recalls:
        print(f"最终 Recall@{k:>2}: {recalls[k] / ev * 100:.1f}%")
    print(f"平均单次查询: {t_tot / ev * 1000:.1f} ms")
    return 0


def _groups_of(paths: List[str], pattern: str) -> dict:
    out = {}
    for p in paths:
        m = re.search(pattern, os.path.basename(p))
        if m:
            out[p] = int(m.group(1))
    return out


# ---------------------------------------------------------------------------
# bench：硬件吞吐基准（展示机器实际能跑多快）
# ---------------------------------------------------------------------------
def cmd_bench(cfg: Config, a: argparse.Namespace) -> int:
    from dataclasses import replace

    import numpy as np

    from .engine import HybridEngine
    from .io_utils import collect_images

    paths = collect_images(a.img_dir, cfg.extensions, limit=_val(a, "limit"))
    if not paths:
        LOGGER.error("目录中没有图片: %s", a.img_dir)
        return 2
    print("\n================ 硬件基准 ================")
    print(f"样本: {len(paths)} 张（{a.img_dir}）")
    try:
        import torch
        cuda = torch.cuda.is_available()
        gpu = torch.cuda.get_device_name(0) if cuda else "无 CUDA 设备"
        print(f"torch {torch.__version__} | CPU 线程(推理默认) {torch.get_num_threads()} | {gpu}")
    except Exception:  # noqa: BLE001
        print("torch 未安装：精排相关项不可用")

    import tempfile
    tmp = tempfile.mkdtemp(prefix="hyb_bench_")
    try:
        prefix = os.path.join(tmp, "b")
        cfg_b = replace(cfg, store_fine=False)
        eng = HybridEngine(cfg_b)
        t0 = time.time()
        n = eng.build(prefix, paths=paths)
        t_build = time.time() - t0
        eng.open(prefix)  # build 后重新装载，使本实例可检索
        print(f"\n[粗筛索引] {n} 张 耗时 {t_build:.2f}s → "
              f"{n / t_build:.1f} 张/秒（含 MD5+解码+二值化，线程={cfg_b.workers or '自动'}）")

        # 检索延迟（用库内前 5 张做查询，含“剔除自身”）
        qs = paths[:5]
        lat = []
        for q in qs:
            out = eng.search(q, coarse_k=cfg_b.coarse_k, top_k=cfg_b.top_k)
            lat.append(out.times.get("total", 0) * 1000)
        print(f"[检索延迟] 平均 {np.mean(lat):.1f} ms/查询 "
              f"（库 {n} 张，coarse_k={cfg_b.coarse_k}）")

        # ResNet 精排吞吐（GPU 场景=解码流水线与前向重叠后的真实吞吐）
        try:
            sample = paths[: int(_val(a, "fine_sample", 64))]
            extractor = eng._get_extractor()
            t0 = time.time()
            ok, feats = extractor.extract_batch(sample)
            t_f = time.time() - t0
            if ok:
                print(f"[ResNet精排] 设备={extractor.device} 模型={cfg.model} "
                      f"解码线程={extractor.decode_workers} 批={extractor.batch}")
                print(f"            {len(ok)} 张 耗时 {t_f:.2f}s → "
                      f"{len(ok) / t_f:.1f} 张/秒（{feats.shape[1]} 维）")
        except Exception as e:  # noqa: BLE001
            print(f"[ResNet精排] 不可用: {e}")
        print("==========================================")
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


# ---------------------------------------------------------------------------
# stats
# ---------------------------------------------------------------------------
def cmd_stats(cfg: Config, a: argparse.Namespace) -> int:
    eng = HybridEngine(cfg)
    eng.open(a.prefix)
    s = eng.stats()
    if getattr(a, "json", False):
        print(json.dumps(s, ensure_ascii=False, indent=2, default=str))
        return 0
    print("\n===== 索引统计 =====")
    print(f"前缀   : {s['prefix']}.*")
    print(f"图片数 : {s['n']} 张")
    print(f"粗筛特征: Hu矩={'开' if s['features']['hu'] else '关'} | "
          f"二值指纹={'开' if s['features']['fingerprint'] else '关'} "
          f"({s['features']['fp_bytes_per_image']} B/张)")
    f = s["fine"]
    if f["exists"]:
        print(f"精排   : 有全库索引（{f['rows']} 张 × {f['dim']} 维）")
    else:
        print("精排   : 无全库索引（查询时对候选实时抽特征）")
    print(f"meta   : {s['files']['meta']}")
    print(f"coarse : {s['files']['coarse_size']}")
    print(f"fine   : {s['files']['fine_size']}")
    return 0


def cmd_compact(cfg: Config, a: argparse.Namespace) -> int:
    """旧 npz 索引 -> 侧车 .npy（可 mmap）快载格式。"""
    from .store import compact

    def prog(done, total, phase):
        print(f"  [{done}/{total}] {phase}", flush=True)

    r = compact(a.prefix, delete_legacy=bool(a.delete_legacy), progress=prog)
    if r.get("already"):
        print(f"已是侧车格式，无需转换：{r['prefix']}.*（{r['n']} 行）")
        return 0
    freed = (f"，已删除旧 npz {r['deleted_bytes'] / 2**20:.0f} MB"
             if r.get("deleted_bytes") else "（旧 npz 保留，可手动删除）")
    print(f"转换完成：{r['prefix']}.* {r['n']} 行"
          f"{'（含精排 ' + str(r['fine_rows']) + ' 行）' if r['has_fine'] else ''}"
          f"，耗时 {r['sec']:.1f}s{freed}")
    return 0


# ---------------------------------------------------------------------------
# ingest：跨进程交接（img_server 按钮 → request JSON → 增量建库）
# ---------------------------------------------------------------------------
def cmd_ingest(cfg: Config, a: argparse.Namespace) -> int:
    from .handoff import process_request_file

    req_path = os.path.abspath(a.request)
    if not os.path.isfile(req_path):
        LOGGER.error("交接文件不存在: %s", req_path)
        return 2

    # --modes 覆盖请求里的方案（缺省用 request.modes；老请求 = 整图+子图都做）
    modes = getattr(a, "modes", None)
    if modes:
        modes = [m.strip() for m in str(modes).replace("，", ",").split(",")
                 if m.strip()]

    def prog(done, total, phase):
        LOGGER.info("ingest %s：%d/%d", phase, done, total)

    print(f"[ingest] 处理交接: {req_path}"
          + (f"（命令行覆盖方案: {'+'.join(modes)}）" if modes else ""), flush=True)
    result = process_request_file(req_path, progress=prog, modes=modes)
    print(f"[ingest] ok={result.get('ok')}"
          f" | 方案 {'+'.join(result.get('modes') or [])}"
          f" | 整图新增 {result.get('total_added', 0)} 张"
          f" | 子图新增 {result.get('total_tiles_added', 0)} 块"
          f" | 耗时 {result.get('total_secs', 0)}s | 前缀 {result.get('prefix')}",
          flush=True)
    for st in result.get("steps", []):
        where = st.get("gallery_root") or st.get("root", "")
        locate = ("" if st.get("located")
                  else "（该根自身即图库位置）" if where == st.get("root")
                  else "")
        print(f"    [根] {st.get('root')}  新增 {st.get('added', 0)} 张 / "
              f"{st.get('tiles_added', 0)} 瓦片 ({st.get('secs', 0)}s)"
              f" -> {where}{locate}", flush=True)
        for sg in st.get("stages", []):
            flag = "OK " if "error" not in sg else "ERR"
            print(f"        [{flag}] {sg.get('label')}"
                  f"（{sg.get('build_mode') or '-'}）"
                  f" +{sg.get('added', 0)} ({sg.get('secs', 0)}s)"
                  f" -> {sg.get('prefix')}"
                  + (f"  {sg['error']}" if "error" in sg else ""), flush=True)
        if "error" in st and not st.get("stages"):   # 兼容无 stages 的旧结果
            print(f"        [ERR] {st.get('error')}", flush=True)
    for nt in result.get("notices", []):
        print(f"    [提示] {nt}", flush=True)
    if result.get("errors"):
        return 1
    return 0


# ---------------------------------------------------------------------------
# argparse 组装
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="hybrid_search",
        description="二值法粗筛 + ResNet 精排的混合图库检索系统",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("-v", "--verbose", action="store_true", help="调试日志")
    sub = p.add_subparsers(dest="cmd", required=True)

    # ---- build
    sp = sub.add_parser("build", help="从零构建索引（粗筛 + 可选精排全库）")
    _add_prefix(sp)
    _add_feature_args(sp)
    sp.add_argument("img_dir", help="图库目录（递归扫描）")
    sp.add_argument("--force", action="store_true", help="索引已存在时覆盖重建")
    sp.add_argument("--limit", type=int, default=None, help="只处理前 N 张（测试）")
    sp.set_defaults(func=cmd_build)

    # ---- add
    sp = sub.add_parser("add", help="增量入库（按路径 + MD5 去重）")
    _add_prefix(sp)
    _add_feature_args(sp)
    sp.add_argument("img_dir", nargs="?", default=None,
                    help="新增图片目录（与 --use-hot-sources 二选一）")
    g = sp.add_mutually_exclusive_group()
    g.add_argument("--use-hot-sources", action="store_true",
                   help="不使用 img_dir，改为合并扫描 disk-split 的全部热图源")
    g.add_argument("--use-auto-sources", action="store_true",
                   help="不使用 img_dir，扫描自动索引配对涉及的源目录（启用配对后为全部手动图源）")
    sp.add_argument("--limit", type=int, default=None)
    sp.set_defaults(func=cmd_add)

    # ---- build-fine
    sp = sub.add_parser("build-fine", help="为已有粗筛索引补建 ResNet 全库索引")
    _add_prefix(sp)
    _add_feature_args(sp)
    sp.set_defaults(func=cmd_build_fine)

    # ---- whiten（精排白化侧车）
    sp = sub.add_parser("whiten",
                        help="为已有精排索引生成白化侧车（ZCA/PCA，免重建、可回退）")
    _add_prefix(sp)
    sp.add_argument("--mode", choices=["zca", "pca"], default="zca",
                    help="zca=完整白化（维度不变）；pca=白化+降维")
    sp.add_argument("--dims", type=int, default=0,
                    help="pca 模式的目标维度（0=全部）")
    sp.add_argument("--eps", type=float, default=1e-6,
                    help="协方差特征值下限（防止除零）")
    sp.add_argument("--force", action="store_true",
                    help="覆盖已存在的白化侧车")
    sp.set_defaults(func=cmd_whiten)

    # ---- build-tiles（瓦片局部索引）
    sp = sub.add_parser("build-tiles",
                        help="从零构建瓦片(局部)索引：大图按 512px+25%% 重叠切块"
                             "（小图整块入库）")
    sp.add_argument("img_dir", help="图库目录（递归扫描）")
    sp.add_argument("--prefix", default="./gallery_tiles",
                    help="瓦片索引前缀（建议 <图库根>/.gallery_index/gallery_tiles）")
    _add_feature_args(sp)
    sp.add_argument("--tile", type=int, default=512, help="瓦片边长")
    sp.add_argument("--overlap", type=float, default=0.25,
                    help="相邻瓦片重叠比例")
    sp.add_argument("--min-side", type=int, default=768,
                    help="较短边低于该值的图不切块（整图 1 块）")
    sp.add_argument("--force", action="store_true",
                    help="索引已存在时覆盖重建")
    sp.add_argument("--limit", type=int, default=None, help="只处理前 N 张")
    sp.set_defaults(func=cmd_build_tiles)

    # ---- add-tiles（瓦片索引增量）
    sp = sub.add_parser("add-tiles", help="瓦片(局部)索引增量入库（参数从 meta 恢复）")
    sp.add_argument("img_dir", help="新增图片目录")
    sp.add_argument("--prefix", default="./gallery_tiles",
                    help="瓦片索引前缀")
    _add_feature_args(sp)
    sp.add_argument("--limit", type=int, default=None)
    sp.set_defaults(func=cmd_add_tiles)

    # ---- search
    sp = sub.add_parser("search", help="以图搜图")
    _add_prefix(sp)
    _add_feature_args(sp)
    sp.add_argument("query", help="查询图片路径")
    sp.add_argument("--top-k", type=int, default=10, help="返回结果数")
    sp.add_argument("--save", default=None, help="把 Top-K 总览图存为 PNG")
    sp.add_argument("--json", default=None, help="把结果存为 JSON")
    sp.add_argument("--mode", choices=["full", "tiles", "hybrid"],
                    default="full",
                    help="full=整图索引；tiles=局部(瓦片)索引；hybrid=两者并搜"
                         "（按原图去重取最高分）")
    sp.add_argument("--tiles-prefix", default=None,
                    help="瓦片索引前缀；缺省由 --prefix 推导同目录 gallery_tiles")
    sp.add_argument("--cand", choices=["exact", "lsh", "coarse"], default=None,
                    help="tiles 使用全库分块余弦；lsh/coarse 为兼容别名，不再截断候选")
    sp.add_argument("--lsh-bits", type=int, default=12, help="旧参数兼容，不再影响瓦片召回")
    sp.add_argument("--lsh-tables", type=int, default=8, help="旧参数兼容，不再影响瓦片召回")
    sp.set_defaults(func=cmd_search)

    # ---- eval
    sp = sub.add_parser("eval", help="批量召回率评估")
    _add_prefix(sp)
    _add_feature_args(sp)
    sp.add_argument("queries_dir", help="查询图片目录")
    sp.add_argument("--tag-pattern", default=r"g(\d+)",
                    help="从文件名解析分组号的正则（默认 g<数字>）")
    sp.add_argument("--limit", type=int, default=None, help="最多评估 N 个查询")
    sp.set_defaults(func=cmd_eval)

    # ---- ingest（跨进程交接自动增量入库）
    sp = sub.add_parser(
        "ingest", help="处理 img_server 交接 request JSON，自动增量建库")
    sp.add_argument("request", help="交接文件路径（request_*.json / working_*.json）")
    sp.add_argument("--modes", default=None,
                    help="覆盖请求里的交接方案：full=整图 / tiles=子图，"
                         "逗号分隔（如 full,tiles；缺省用 request.modes，"
                         "老请求等于两个都做）")
    sp.set_defaults(func=cmd_ingest)

    # ---- bench
    sp = sub.add_parser("bench", help="硬件吞吐基准（粗筛/精排/检索延迟实测）")
    _add_feature_args(sp)
    sp.add_argument("img_dir", help="用于基准的图片目录")
    sp.add_argument("--limit", type=int, default=300,
                    help="粗筛基准用前 N 张（默认 300）")
    sp.add_argument("--fine-sample", type=int, default=64,
                    help="精排吞吐抽样张数（默认 64）")
    sp.set_defaults(func=cmd_bench)

    # ---- stats
    sp = sub.add_parser("stats", help="索引统计")
    _add_prefix(sp)
    sp.add_argument("--json", action="store_true", help="输出 JSON（供自动化解析）")
    # 只读命令也要注册 feature 参数：否则对「用非默认解码器建的索引」无法显式声明基准
    # （例如 meta 记 png_decoder=cv2 的老索引），打开时一致性校验会直接拒绝（rc=2）。
    # 这些参数的默认值全部与 config.py 对齐，不传即等于用 Config 默认 → 行为与以前一致
    # （回归见 devtools/verify_cli_defaults.py）。
    _add_feature_args(sp)
    sp.set_defaults(func=cmd_stats)

    # ---- compact（旧 npz -> 侧车 .npy 快载格式）
    # 注意：compact 走 store.compact(prefix)，**完全不读 Config**、也不做参数一致性校验，
    # 因此它不需要 feature 参数（加了也不会被使用）。
    sp = sub.add_parser(
        "compact", help="把旧 npz 索引转成侧车 .npy 快载格式（可 mmap）")
    _add_prefix(sp)
    sp.add_argument("--delete-legacy", action="store_true",
                    help="转换成功后删除旧 .npz（默认保留，可回退）")
    sp.set_defaults(func=cmd_compact)

    # ---- disk-split（分盘插件：配置/状态/同步/扫描）
    sp = sub.add_parser(
        "disk-split", aliases=["split"],
        help="分盘插件：状态、配置多热图源/热分盘、同步、索引扫描")
    _add_prefix(sp)
    g = sp.add_mutually_exclusive_group()
    g.add_argument("--enable", dest="split_enabled", action="store_true",
                   default=None, help="启用分盘插件")
    g.add_argument("--disable", dest="split_enabled", action="store_false",
                   default=None, help="关闭分盘插件")
    g = sp.add_mutually_exclusive_group()
    g.add_argument("--delete-source", dest="split_delete_source",
                   action="store_true", default=None,
                   help="构建/增量后删除原文件（必须 MD5 一致）")
    g.add_argument("--keep-source", dest="split_delete_source",
                   action="store_false", default=None, help="保留原文件")
    g = sp.add_mutually_exclusive_group()
    g.add_argument("--lock", dest="split_lock", action="store_true",
                   default=None, help="锁定配置（编辑前需 --unlock）")
    g.add_argument("--unlock", dest="split_lock", action="store_false",
                   default=None, help="解锁配置")
    sp.add_argument("--source-root", default=None, help="主图库根目录（默认由前缀推导）")
    sp.add_argument("--clear-sources", action="store_true", help="清空全部图源")
    sp.add_argument("--add-source", action="append", default=[],
                    help="添加图源（可重复）")
    sp.add_argument("--remove-source", action="append", default=[],
                    help="移除图源（可重复）")
    sp.add_argument("--clear-hot-sources", action="store_true", help="清空全部热图源")
    sp.add_argument("--add-hot-source", action="append", default=[],
                    help="添加热图源（可重复，可多个）")
    sp.add_argument("--remove-hot-source", action="append", default=[],
                    help="移除热图源（可重复）")
    sp.add_argument("--clear-targets", action="store_true", help="清空全部热分盘目标")
    sp.add_argument("--add-target", action="append", default=[],
                    help="添加分盘目录（可重复）")
    sp.add_argument("--remove-target", action="append", default=[],
                    help="移除分盘目录（可重复）")
    sp.add_argument("--hot-target", default=None, help="设置唯一热索引分盘目录")
    g = sp.add_mutually_exclusive_group()
    g.add_argument("--scan", action="store_true",
                   help="按总索引 paths 扫描并锁定（--json 返回路径）")
    g.add_argument("--sync", action="store_true", help="立即执行分盘同步")
    sp.add_argument("--force", action="store_true", help="同步时允许已锁定配置")
    g = sp.add_mutually_exclusive_group()
    g.add_argument("--full", action="store_true", help="--sync 复制到全部分盘（默认）")
    g.add_argument("--incremental", action="store_true",
                   help="--sync 增量：自动配对时按源目录路由，否则只复制到热分盘")
    sp.add_argument("--json", action="store_true", help="状态/扫描/同步输出 JSON")
    sp.set_defaults(func=cmd_disk_split)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.verbose)
    # Windows 终端兜底：强制 UTF-8 输出避免中文乱码
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                pass

    cfg = Config()
    _apply_feature_args(cfg, args)
    try:
        from .runtime import configure_opencv_threads
        configure_opencv_threads(cfg.opencv_threads)
        return int(args.func(cfg, args))
    except KeyboardInterrupt:
        LOGGER.error("已中断")
        return 130
    except (FileNotFoundError, RuntimeError, ValueError) as e:
        LOGGER.error("%s", e)
        return 2
    finally:
        # 退出前把还压在 C 层 stderr 管道里的内容转发完（否则最后几行会随进程消失）
        drain_stderr_noise()


if __name__ == "__main__":
    sys.exit(main())
