# -*- coding: utf-8 -*-
"""可插拔分盘同步插件。

设计目标：
  * 主盘负责建索引；其他盘只保存图库图片；
  * 构建/增量完成后按索引路径把文件复制到各分盘目录；
  * 不移动主盘文件，不重写索引路径，不建立硬链接；
  * 分盘配置存在主盘索引目录的 disk_split.json；
  * 扫描分盘时直接读取总索引 paths.npy，不递归遍历图库；
  * 文件复制前后用索引中的 MD5 做已有校验（沿用原索引去重结果）；
  * 本模块可以删除：GUI/服务层对它的引用全部是可选 import。

配置示例（<prefix 所在目录>/disk_split.json）：
    {"version": 1, "enabled": true, "locked": false,
     "targets": ["D:\\kemono", "E:\\bilibili"], "source_root": "C:\\...\\temp"}
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .io_utils import LOGGER

VERSION = 1
MANIFEST = "disk_split.json"


# ------------------------------------------------------------------ 基础
def manifest_path(prefix: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(prefix)), MANIFEST)


def _default_config(prefix: str = "") -> dict:
    return {"version": VERSION, "enabled": False, "locked": False,
            "targets": [], "source_root": source_root(prefix) if prefix else "",
            "sources": [], "hot_sources": [], "hot_source": "",
            "hot_target": "",
            "active_sources": [], "index_targets": [],
            "delete_source": False,
            "last_scan": "", "last_sync": "", "copied": 0, "skipped": 0}


def source_root(prefix: str) -> str:
    """标准布局 <root>/.gallery_index/gallery -> <root>。"""
    idx = os.path.dirname(os.path.abspath(prefix))
    if os.path.basename(idx).lower() == ".gallery_index":
        return os.path.dirname(idx)
    try:
        paths = _index_paths(prefix)
        if paths:
            return os.path.commonpath([os.path.abspath(p) for p in paths])
    except Exception:
        pass
    return os.path.dirname(idx)


def hot_sources(prefix: str) -> list:
    """返回下一次增量要扫描的全部热图源目录；不检查存在性。"""
    cfg = load_config(prefix)
    out = list(cfg.get("hot_sources") or [])
    if not out and cfg.get("hot_source"):
        out = [cfg["hot_source"]]
    return out


def hot_source(prefix: str) -> str:
    """兼容旧调用：返回第一个热图源；未配置返回空串。"""
    hs = hot_sources(prefix)
    return hs[0] if hs else ""


def incremental_sources(prefix: str) -> list:
    """增量扫描源：扫描全部手动图源。

    新的自动索引目录语义要求“默认表”也参与增量并跟随置顶主索引；
    仍保留 CLI 的 --use-hot-sources 作为仅热图源的 legacy 入口。
    """
    cfg = load_config(prefix)
    return list(cfg.get("sources") or [])


def _abs_paths(values) -> list:
    """把目录数组规范成绝对路径；空项保留为空字符串（配对表中可占位）。"""
    if isinstance(values, str):
        values = [values]
    out = []
    for x in (values or []):
        s = str(x).strip()
        out.append(os.path.abspath(s) if s else "")
    return out


def auto_enabled(cfg: dict) -> bool:
    """是否已配置自动索引配对。

    有任意一条非空 active_sources / index_targets 即视为启用；启用后增量扫描
    会覆盖全部手动图源目录，而不再仅扫描 legacy 的 hot_sources。
    """
    return any(str(x).strip() for x in (cfg.get("active_sources") or [])) or \
        any(str(x).strip() for x in (cfg.get("index_targets") or []))


def default_sources(cfg: dict) -> list:
    """左侧默认表：未进入活页表的全部手动图源（含手动热图源）。"""
    active = {str(x) for x in (cfg.get("active_sources") or []) if str(x).strip()}
    return [s for s in (cfg.get("sources") or []) if s not in active]


def default_targets(cfg: dict) -> list:
    """右侧默认表：未进入索引表的全部分盘目录。"""
    index = {str(x) for x in (cfg.get("index_targets") or []) if str(x).strip()}
    return [t for t in (cfg.get("targets") or []) if t not in index]


def reconcile_auto(cfg: dict) -> dict:
    """按手动图源目录/分盘目录收口自动索引配对。

    规则：
      * 手动源列表（sources）是权威；不在 sources、或已手动置顶为热图源的行，
        左侧单元格清空（保留右侧目标行，等待重新补源）；
      * 目标必须仍在 targets、不能与主图库根重叠；无效目标清空；
      * 左右同序号一一对应，重复源/重复目标只保留第一项；
      * 两边都为空的占位行直接删除；缺一边的行保留但不参与同步；
      * hot_target 失效时自动回落到首个有效索引目标/分盘目标。
    """
    sources = list(cfg.get("sources") or [])
    targets = list(cfg.get("targets") or [])
    hot = {str(x) for x in (cfg.get("hot_sources") or []) if str(x).strip()}
    root = str(cfg.get("source_root") or "")
    active = _abs_paths(cfg.get("active_sources") or [])
    index = _abs_paths(cfg.get("index_targets") or [])
    n = max(len(active), len(index))
    active += [""] * (n - len(active))
    index += [""] * (n - len(index))
    out_a, out_i = [], []
    seen_s, seen_t = set(), set()
    for s, t in zip(active, index):
        if s:
            if s not in sources or s in hot or s in seen_s:
                s = ""
            else:
                seen_s.add(s)
        if t:
            if t not in targets or t in seen_t or (root and _overlaps(t, root)):
                t = ""
            else:
                seen_t.add(t)
        if s or t:
            out_a.append(s)
            out_i.append(t)
    cfg["active_sources"] = out_a
    cfg["index_targets"] = out_i
    ht = str(cfg.get("hot_target") or "")
    if ht not in targets:
        ht = next((t for t in out_i if t), "") or (targets[0] if targets else "")
    cfg["hot_target"] = ht
    return cfg


def _valid_route_target(target: str, targets_all: Sequence[str]) -> bool:
    return bool(target) and target in targets_all


def target_for_path(prefix: str, path: str, cfg: Optional[dict] = None) -> Optional[str]:
    """按自动索引配对给单个索引路径选择分盘目标。

    优先级：
      1. 手动热图源 -> hot_target（手动优先）；
      2. 活页表配对（按行）-> index_targets 对应项；
      3. 默认表源 -> 置顶主索引（hot_target）；
      4. 无法匹配源目录 -> 置顶主索引（兼容根目录散图）。

    活页表里缺目标的那一行返回 None（调用方跳过该行，不猜目标）。
    """
    cfg = cfg or load_config(prefix)
    root = cfg.get("source_root") or source_root(prefix)
    targets = [t for t in (cfg.get("targets") or [])
               if t and not _overlaps(t, root)]
    allowed = set(targets)
    pinned = str(cfg.get("hot_target") or "")
    if pinned not in allowed:
        pinned = targets[0] if targets else ""

    active = list(cfg.get("active_sources") or [])
    index = list(cfg.get("index_targets") or [])
    hot = {x for x in (cfg.get("hot_sources") or []) if x}
    rules = []
    # 3=手动热图源（最高）
    for s in cfg.get("hot_sources") or []:
        rules.append((s, pinned or None, 3))
    active_set = set()
    n = max(len(active), len(index))
    for i in range(n):
        s = active[i] if i < len(active) else ""
        t = index[i] if i < len(index) else ""
        if not s:
            continue
        active_set.add(s)
        rules.append((s, t if t in allowed else None, 2))
    # 默认表：未进活页表、也不是手动热源
    for s in cfg.get("sources") or []:
        if s in active_set or s in hot:
            continue
        rules.append((s, pinned or None, 1))
    # 最长源目录优先；同长度时手动热源优先
    rules.sort(key=lambda item: (-len(str(item[0])), -item[2]))
    for source, target, _pri in rules:
        if source and _safe_rel(path, source) is not None:
            return target if target in allowed else None
    return pinned if pinned in allowed else None


def load_config(prefix: str) -> dict:
    cfg = _default_config(prefix)
    p = manifest_path(prefix)
    try:
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                cfg.update(data)
    except Exception as e:                                  # noqa: BLE001
        LOGGER.warning("分盘配置读取失败：%r", e)
    cfg["targets"] = [os.path.abspath(str(x)) for x in
                      (cfg.get("targets") or []) if str(x).strip()]
    cfg["sources"] = [os.path.abspath(str(x)) for x in
                      (cfg.get("sources") or []) if str(x).strip()]
    raw_hot = cfg.get("hot_sources")
    if isinstance(raw_hot, str):
        raw_hot = [raw_hot]
    if not raw_hot and cfg.get("hot_source"):
        raw_hot = [cfg.get("hot_source")]          # 兼容旧单热图源
    hot_sources = []
    for x in (raw_hot or []):
        p = os.path.abspath(str(x)) if str(x).strip() else ""
        if p and p in cfg["sources"] and p not in hot_sources:
            hot_sources.append(p)
    cfg["hot_sources"] = hot_sources
    cfg["hot_source"] = hot_sources[0] if hot_sources else ""  # 旧字段兼容
    hot = os.path.abspath(str(cfg.get("hot_target") or "")) if cfg.get("hot_target") else ""
    if hot not in cfg["targets"]:
        hot = cfg["targets"][0] if cfg["targets"] else ""
    cfg["hot_target"] = hot
    if not cfg.get("source_root"):
        cfg["source_root"] = source_root(prefix)
    cfg["active_sources"] = _abs_paths(cfg.get("active_sources") or [])
    cfg["index_targets"] = _abs_paths(cfg.get("index_targets") or [])
    reconcile_auto(cfg)
    return cfg


def save_config(prefix: str, cfg: dict) -> None:
    p = manifest_path(prefix)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    cfg = dict(cfg)
    cfg["version"] = VERSION
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, p)


def index_exists(prefix: str) -> bool:
    return os.path.isfile(os.path.abspath(prefix) + ".paths.npy")


def scan_available(prefix: str) -> bool:
    """分盘启用且总索引存在时，扫描直接走索引内容。"""
    if not prefix or not index_exists(prefix):
        return False
    return bool(load_config(prefix).get("enabled"))


def _index_paths(prefix: str) -> List[str]:
    p = os.path.abspath(prefix) + ".paths.npy"
    if not os.path.isfile(p):
        return []
    return [str(x) for x in np.load(p, allow_pickle=True)]


def _index_md5s(prefix: str) -> List[str]:
    p = os.path.abspath(prefix) + ".md5s.npy"
    if not os.path.isfile(p):
        return []
    out = []
    for x in np.load(p, allow_pickle=True):
        if isinstance(x, bytes):
            out.append(x.decode("ascii", "replace"))
        else:
            out.append(str(x))
    return out


def _md5_file(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1024 * 1024 * 4), b""):
            h.update(b)
    return h.hexdigest()


def _safe_rel(path: str, root: str) -> Optional[str]:
    try:
        rel = os.path.relpath(os.path.abspath(path), os.path.abspath(root))
    except ValueError:
        return None
    if rel == "." or rel.startswith("..") or os.path.isabs(rel):
        return None
    return rel


def _overlaps(a: str, b: str) -> bool:
    a = os.path.normcase(os.path.abspath(a))
    b = os.path.normcase(os.path.abspath(b))
    return a == b or a.startswith(b + os.sep) or b.startswith(a + os.sep)


# ------------------------------------------------------------------ 扫描索引
def scan_index_paths(prefix: str, lock: bool = True) -> List[str]:
    """只读总索引 paths.npy；主盘文件缺失时回退到分盘里的相对路径。

    @return 实际存在的图片路径列表（扫描结果）；并锁定分盘配置。
    """
    cfg = load_config(prefix)
    if not cfg.get("enabled"):
        raise RuntimeError("分盘未启用")
    if not index_exists(prefix):
        raise FileNotFoundError("总索引 paths.npy 不存在")
    root = cfg.get("source_root") or source_root(prefix)
    targets = cfg.get("targets") or []
    out: List[str] = []
    seen = set()
    for p in _index_paths(prefix):
        chosen = p
        if not os.path.exists(chosen):
            rel = _safe_rel(p, root)
            if rel:
                for t in targets:
                    q = os.path.join(t, rel)
                    if os.path.exists(q):
                        chosen = q
                        break
        if os.path.exists(chosen):
            k = os.path.normcase(os.path.abspath(chosen))
            if k not in seen:
                seen.add(k)
                out.append(chosen)
    if lock:
        cfg["locked"] = True
        cfg["last_scan"] = time.strftime("%Y-%m-%d %H:%M:%S")
        save_config(prefix, cfg)
    return out


def _rewrite_path_arrays(prefix: str, mapping: dict) -> int:
    """把索引中的主盘路径替换为分盘路径；返回改写的文件数。"""
    changed = 0
    for suffix in (".paths.npy", ".fine_paths.npy"):
        p = os.path.abspath(prefix) + suffix
        if not os.path.isfile(p):
            continue
        arr = list(np.load(p, allow_pickle=True))
        out = []
        dirty = False
        for x in arr:
            old = str(x)
            new = mapping.get(os.path.abspath(old))
            if new:
                out.append(new)
                dirty = True
            else:
                out.append(old)
        if dirty:
            tmp = p + ".tmp.npy"
            np.save(tmp, np.array(out, dtype=object), allow_pickle=True)
            os.replace(tmp, p)
            changed += 1
    return changed


# ------------------------------------------------------------------ 复制同步
def sync_after_index(prefix: str, progress: Optional[Callable[[int, int], None]] = None,
                     force: bool = False, incremental: bool = False) -> Optional[dict]:
    """把索引引用的主盘文件复制到分盘目录。

    incremental=False（全量构建）：复制到全部分盘；
    incremental=True（增量）：新图片只写入热索引（列表第一项）；
    默认只复制；delete_source=True 时，只有本次目标复制/校验成功才删除原图，
    并把 paths/fine_paths 指向热分盘。索引文件本身始终留在主盘。
    """
    cfg = load_config(prefix)
    if not cfg.get("enabled"):
        return None
    targets = cfg.get("targets") or []
    if not targets:
        return None
    if cfg.get("locked") and not force:
        LOGGER.info("分盘同步跳过：索引已锁定（先解锁）")
        return None
    paths = _index_paths(prefix)
    md5s = _index_md5s(prefix)
    root = cfg.get("source_root") or source_root(prefix)
    if not paths:
        return {"copied": 0, "skipped": 0, "total": 0}
    targets_all = [t for t in targets if not _overlaps(t, root)]
    if not targets_all:
        LOGGER.warning("分盘目标与主图库重叠，已全部忽略")
        return None
    hot = cfg.get("hot_target") or targets_all[0]
    if hot not in targets_all:
        hot = targets_all[0]
    auto_inc = bool(incremental and auto_enabled(cfg))
    # 增量只写热盘；全量仍复制到全部分盘
    targets = targets_all if auto_inc else ([hot] if incremental else targets_all)
    for t in targets:
        os.makedirs(t, exist_ok=True)
    LOGGER.info("分盘复制开始：%d 张 -> %s%s", len(paths),
                ("自动索引路由" if auto_inc else
                 ("热盘 " + hot if incremental else "全部分盘")),
                "（只复制/校验，在后台线程执行）")
    copied = skipped = missing = conflict = unmapped = 0
    total = len(paths)
    delete_candidates = []
    bad_sources = 0
    used_targets = set()
    for i, src in enumerate(paths, 1):
        src = str(src)
        src_abs = os.path.abspath(src)
        rel = _safe_rel(src, root)
        # 已经位于分盘（上次删除原图后重写过的索引）→ 视为已分发
        if not rel:
            on_target = any(_safe_rel(src, t) for t in targets_all)
            if on_target:
                route = target_for_path(prefix, src_abs, cfg) if auto_inc else hot
                skipped += 1 if auto_inc else len(targets)
                if auto_inc and route:
                    used_targets.add(route)
                continue
            LOGGER.warning("分盘跳过：路径不在主图库或分盘根下 %s", src)
            missing += 1
            bad_sources += 1
            continue
        if not os.path.isfile(src):
            LOGGER.warning("分盘跳过：主盘文件缺失 %s", src)
            missing += 1
            bad_sources += 1
            continue
        md5 = md5s[i - 1] if i - 1 < len(md5s) else ""
        if incremental:
            if auto_inc:
                route = target_for_path(prefix, src_abs, cfg)
                if not route or route not in targets_all:
                    LOGGER.warning("分盘跳过：无有效自动索引路由 %s", src)
                    unmapped += 1
                    bad_sources += 1
                    continue
                targets_for_path = [route]
            else:
                targets_for_path = [hot]
        else:
            targets_for_path = list(targets_all)
        source_ok = True
        for t in targets_for_path:
            dst = os.path.join(t, rel)
            try:
                if os.path.isfile(dst):
                    if md5 and _md5_file(dst) == md5:
                        skipped += 1
                        continue
                    # 同名但内容不同：不覆盖，避免破坏已有图库
                    LOGGER.warning("分盘目标已有不同内容，跳过：%s", dst)
                    conflict += 1
                    source_ok = False
                    continue
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst)
                if os.path.getsize(dst) != os.path.getsize(src):
                    raise IOError("复制大小不一致")
                if md5 and _md5_file(dst) != md5:
                    raise IOError("复制后 MD5 不一致")
                copied += 1
            except Exception as e:                          # noqa: BLE001
                LOGGER.warning("分盘复制失败 %s -> %s: %r", src, dst, e)
                conflict += 1
                source_ok = False
        if source_ok:
            # 全量保持旧行为：删除后回写到热盘；自动增量则回写到本行路由目标
            delete_target = (targets_for_path[0] if incremental else hot)
            delete_candidates.append((src, rel, delete_target))
            used_targets.update(targets_for_path)
        else:
            bad_sources += 1
        if progress and (i % 32 == 0 or i == total):
            try:
                progress(i, total)
            except Exception:
                pass
        if i % 128 == 0:
            LOGGER.info("分盘复制 %d/%d（复制 %d / 跳过 %d / 冲突 %d）",
                        i, total, copied, skipped, conflict)
    deleted = 0
    rewritten = 0
    delete_aborted = False
    if cfg.get("delete_source"):
        if delete_candidates and bad_sources == 0 and missing == 0 and conflict == 0:
            mapping = {os.path.abspath(src): os.path.join(t, rel)
                       for src, rel, t in delete_candidates}
            try:
                rewritten = _rewrite_path_arrays(prefix, mapping)
                if rewritten < 1:
                    raise IOError("索引路径数组未改写")
                for src, _rel, _t in delete_candidates:
                    try:
                        os.remove(src)
                        deleted += 1
                    except Exception as e:                  # noqa: BLE001
                        LOGGER.warning("删除原文件失败 %s: %r", src, e)
                LOGGER.info("分盘完成后删除原文件：%d 张；索引改写 %d 个数组",
                            deleted, rewritten)
            except Exception as e:                          # noqa: BLE001
                delete_aborted = True
                LOGGER.warning("删除原文件中止（索引未改写）：%r", e)
        else:
            delete_aborted = True
            LOGGER.warning("删除原文件中止：复制/校验未全部成功（缺失 %d / 冲突 %d）",
                           missing, conflict)
    if progress:
        try:
            progress(total, total)
        except Exception:
            pass
    cfg["locked"] = True
    cfg["last_sync"] = time.strftime("%Y-%m-%d %H:%M:%S")
    cfg["copied"] = int(copied)
    cfg["skipped"] = int(skipped)
    cfg["deleted"] = int(deleted)
    save_config(prefix, cfg)
    rep = {"total": total, "copied": copied, "skipped": skipped,
           "missing": missing, "conflict": conflict,
           "deleted": deleted, "rewritten": rewritten,
           "delete_aborted": delete_aborted,
            "targets": targets, "all_targets": targets_all,
            "hot_target": hot, "incremental": bool(incremental),
            "auto_routed": auto_inc, "unmapped": unmapped,
            "used_targets": sorted(used_targets),
            "locked": True}
    LOGGER.info("分盘同步完成：复制 %d / 跳过 %d / 缺失 %d / 冲突 %d / 删除 %d",
                copied, skipped, missing, conflict, deleted)
    return rep


# ------------------------------------------------------------------ GUI 插件
def attach_ui(app, notebook) -> None:
    """在左侧参数 Notebook 增加「分盘」页；不修改主界面其它布局。"""
    import tkinter as tk
    from tkinter import ttk

    frame = ttk.Frame(notebook, padding=6)
    notebook.add(frame, text="分盘")

    top = ttk.Frame(frame)
    top.pack(fill="x")
    app.disk_split_enabled = tk.BooleanVar(value=False)
    cb = ttk.Checkbutton(top, text="启用分盘复制（默认关闭）",
                         variable=app.disk_split_enabled,
                         command=lambda: _on_toggle(app))
    cb.pack(side="left")
    app.disk_split_delete_var = tk.BooleanVar(value=False)
    app.disk_split_delete_cb = ttk.Checkbutton(
        frame, text="构建索引完成后删除原文件。",
        variable=app.disk_split_delete_var,
        command=lambda: _on_toggle_delete(app))
    app.disk_split_delete_cb.pack(anchor="w", pady=(4, 0))

    # 上方：手动图源目录（权威清单，热图源优先）
    src_box = ttk.LabelFrame(frame, text="手动图源目录", padding=(4, 2))
    src_box.pack(fill="x", pady=(6, 2))
    src_row = ttk.Frame(src_box)
    src_row.pack(fill="x", pady=(0, 2))
    ttk.Label(src_row, text="选择图源目录：").pack(side="left")
    app.disk_split_source_pick_btn = ttk.Button(
        src_row, text="添加图源…", width=9,
        command=lambda: _on_add_source(app))
    app.disk_split_source_pick_btn.pack(side="left", padx=(4, 0))
    app.disk_split_source_del_btn = ttk.Button(
        src_row, text="移除", width=5, command=lambda: _on_remove_source(app))
    app.disk_split_source_del_btn.pack(side="left", padx=(4, 0))
    app.disk_split_source_hot_btn = ttk.Button(
        src_row, text="置顶", width=5,
        command=lambda: _on_set_hot_source(app))
    app.disk_split_source_hot_btn.pack(side="left", padx=(4, 0))
    src_wrap = ttk.Frame(src_box)
    src_wrap.pack(fill="x", pady=(2, 0))
    src_tv = ttk.Treeview(src_wrap, columns=("path", "state"),
                          show="headings", height=2, selectmode="extended")
    src_tv.heading("path", text="图源路径")
    src_tv.heading("state", text="状态")
    src_tv.column("path", width=270, minwidth=120, anchor="w", stretch=True)
    src_tv.column("state", width=60, minwidth=50, anchor="center", stretch=False)
    src_vsb = ttk.Scrollbar(src_wrap, orient="vertical", command=src_tv.yview)
    src_hsb = ttk.Scrollbar(src_wrap, orient="horizontal", command=src_tv.xview)
    src_tv.configure(yscrollcommand=src_vsb.set, xscrollcommand=src_hsb.set)
    src_tv.grid(row=0, column=0, sticky="nsew")
    src_vsb.grid(row=0, column=1, sticky="ns")
    src_hsb.grid(row=1, column=0, sticky="ew")
    src_wrap.columnconfigure(0, weight=1)
    src_wrap.rowconfigure(0, weight=1)
    src_tv.tag_configure("gray", foreground="#888888")
    src_tv.tag_configure("hot_source", background="#173247", foreground="#7ad0ff")
    src_tv.bind("<ButtonPress-1>", lambda e: _drag_start(app, e, "source"))
    src_tv.bind("<ButtonRelease-1>", lambda e: _drag_drop(app, e, "source"))
    src_tv.bind("<Button-3>", lambda e: _on_source_menu(app, e))
    app.disk_split_source_tree = src_tv

    # 下方：自动索引目录（左右两表；活页表按行与索引表配对）
    auto_box = ttk.LabelFrame(frame, text="自动索引目录", padding=(4, 2))
    auto_box.pack(fill="x", pady=(6, 2))

    main_row = ttk.Frame(auto_box)
    main_row.pack(fill="x", pady=(0, 2))
    ttk.Label(main_row, text="主索引：").pack(side="left")
    app.disk_split_main_index_var = tk.StringVar(value="未设置")
    ttk.Label(main_row, textvariable=app.disk_split_main_index_var,
              foreground="#3d8fd1").pack(side="left", fill="x", expand=True)
    ttk.Label(main_row, text="（手动热索引优先）",
              foreground="#888888").pack(side="left")

    # 分盘目录操作放在自动索引目录框内
    tgt_row = ttk.Frame(auto_box)
    tgt_row.pack(fill="x", pady=(0, 2))
    ttk.Label(tgt_row, text="选择分盘目录：").pack(side="left")
    btn_pick = ttk.Button(tgt_row, text="添加目录…", width=9,
                          command=lambda: _on_add(app))
    btn_pick.pack(side="left", padx=(4, 0))
    btn_del = ttk.Button(tgt_row, text="移除", width=5,
                         command=lambda: _on_remove(app))
    btn_del.pack(side="left", padx=(4, 0))
    btn_hot = ttk.Button(tgt_row, text="置顶主索引", width=9,
                         command=lambda: _on_set_hot(app))
    btn_hot.pack(side="left", padx=(4, 0))

    hint = ttk.Label(
        auto_box,
        text="活页表与索引表按行一一对应；缺任一侧的行直接跳过。"
             "手动热图源优先；其余源默认跟随主索引。",
        foreground="#888888", wraplength=330, justify="left")
    hint.pack(anchor="w", pady=(2, 2))

    auto_tables = ttk.Frame(auto_box)
    auto_tables.pack(fill="x")
    auto_tables.columnconfigure(0, weight=1)
    auto_tables.columnconfigure(1, weight=1)
    left_side = ttk.Frame(auto_tables)
    right_side = ttk.Frame(auto_tables)
    left_side.grid(row=0, column=0, sticky="nsew", padx=(0, 3))
    right_side.grid(row=0, column=1, sticky="nsew", padx=(3, 0))
    try:
        auto_tables.columnconfigure(0, uniform="auto")
        auto_tables.columnconfigure(1, uniform="auto")
    except Exception:
        pass

    def _auto_tree(parent, height=2):
        wrap = ttk.Frame(parent)
        wrap.pack(fill="x", pady=(0, 2))
        tv = ttk.Treeview(wrap, columns=("path", "state"), show="headings",
                          height=height, selectmode="extended")
        tv.heading("path", text="路径")
        tv.heading("state", text="状态")
        tv.column("path", width=125, minwidth=60, anchor="w", stretch=True)
        tv.column("state", width=48, minwidth=42, anchor="center", stretch=False)
        vsb = ttk.Scrollbar(wrap, orient="vertical", command=tv.yview)
        hsb = ttk.Scrollbar(wrap, orient="horizontal", command=tv.xview)
        tv.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        tv.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        wrap.columnconfigure(0, weight=1)
        wrap.rowconfigure(0, weight=1)
        tv.tag_configure("gray", foreground="#888888")
        tv.tag_configure("hot", background="#3b2f16", foreground="#ffd166")
        tv.tag_configure("manual", background="#173247", foreground="#7ad0ff")
        tv.tag_configure("blank", foreground="#888888")
        return tv

    ttk.Label(left_side, text="图源目录表",
              font=("Microsoft YaHei UI", 9, "bold")).pack(anchor="w")
    ttk.Label(left_side, text="活页表", foreground="#3d8fd1").pack(anchor="w")
    active_tv = _auto_tree(left_side, height=2)
    ttk.Label(left_side, text="默认表", foreground="#888888").pack(
        anchor="w", pady=(4, 0))
    default_src_tv = _auto_tree(left_side, height=3)

    ttk.Label(right_side, text="分盘目录表",
              font=("Microsoft YaHei UI", 9, "bold")).pack(anchor="w")
    ttk.Label(right_side, text="索引表", foreground="#3d8fd1").pack(anchor="w")
    index_tv = _auto_tree(right_side, height=2)
    ttk.Label(right_side, text="默认表", foreground="#888888").pack(
        anchor="w", pady=(4, 0))
    default_tgt_tv = _auto_tree(right_side, height=3)

    pair_row = ttk.Frame(auto_box)
    pair_row.pack(fill="x", pady=(4, 0))
    pair_btn = ttk.Button(pair_row, text="加入索引表（配对）",
                          command=lambda: _on_pair(app))
    pair_btn.pack(side="left")
    unpair_btn = ttk.Button(pair_row, text="移除配对",
                            command=lambda: _on_unpair(app))
    unpair_btn.pack(side="left", padx=(4, 0))

    index_tv.bind("<Button-3>", lambda e: _on_target_menu(app, e, index_tv))
    default_tgt_tv.bind("<Button-3>", lambda e: _on_target_menu(app, e, default_tgt_tv))
    index_tv.bind("<ButtonPress-1>", lambda e: _drag_start(app, e, "target"))
    index_tv.bind("<ButtonRelease-1>", lambda e: _drag_drop(app, e, "target"))
    default_tgt_tv.bind("<ButtonPress-1>", lambda e: _drag_start(app, e, "target_default"))
    default_tgt_tv.bind("<ButtonRelease-1>", lambda e: _drag_drop(app, e, "target_default"))
    active_tv.bind("<ButtonPress-1>", lambda e: _drag_start(app, e, "auto_source"))
    active_tv.bind("<ButtonRelease-1>", lambda e: _drag_drop(app, e, "auto_source"))
    default_src_tv.bind("<ButtonPress-1>", lambda e: _drag_start(app, e, "pair_source"))
    default_src_tv.bind("<ButtonRelease-1>", lambda e: _drag_drop(app, e, "pair_source"))
    app.disk_split_source_active_tree = active_tv
    app.disk_split_source_default_tree = default_src_tv
    app.disk_split_tree = index_tv
    app.disk_split_target_default_tree = default_tgt_tv

    app.disk_split_status = tk.StringVar(value="分盘：未启用")
    ttk.Label(frame, textvariable=app.disk_split_status,
              foreground="#888888").pack(anchor="w", pady=(2, 4))

    bottom = ttk.Frame(frame)
    bottom.pack(fill="x")
    app.disk_split_sync_btn = ttk.Button(bottom, text="立即同步",
                                         command=lambda: _on_sync(app))
    app.disk_split_sync_btn.pack(side="left")
    app.disk_split_lock_btn = ttk.Button(bottom, text="解锁索引",
                                         command=lambda: _on_unlock(app))
    app.disk_split_lock_btn.pack(side="left", padx=(6, 0))
    app.disk_split_source_buttons = (
        app.disk_split_source_pick_btn, app.disk_split_source_del_btn,
        app.disk_split_source_hot_btn)
    app.disk_split_target_buttons = (btn_pick, btn_del, btn_hot)
    app.disk_split_pair_buttons = (pair_btn, unpair_btn)
    app.disk_split_buttons = (app.disk_split_source_buttons +
                              app.disk_split_target_buttons +
                              app.disk_split_pair_buttons +
                              (app.disk_split_sync_btn,
                               app.disk_split_lock_btn))
    app.disk_split_sources = []
    app.disk_split_hot_sources = []
    app.disk_split_hot_source = ""
    app.disk_split_targets = []
    app.disk_split_hot_target = ""
    app.disk_split_active_sources = []
    app.disk_split_index_targets = []
    app.disk_split_locked = False
    refresh_ui(app)


def refresh_ui(app) -> None:
    """由主 GUI 在 prefix 变化/扫描/建库后调用。"""
    tv = getattr(app, "disk_split_tree", None)
    if tv is None:
        return
    prefix = getattr(app, "prefix", "") or ""
    cfg = load_config(prefix) if prefix else _default_config("")
    try:
        app.disk_split_enabled.set(bool(cfg.get("enabled")))
        app.disk_split_delete_var.set(bool(cfg.get("delete_source")))
    except Exception:
        pass
    cfg_sources = list(cfg.get("sources") or [])
    if not cfg_sources and prefix:
        # 首次没有显式图源时，列出主图库根下的直接子目录作为候选批次。
        try:
            root = source_root(prefix)
            cfg_sources = sorted(
                [e.path for e in os.scandir(root)
                 if e.is_dir() and not e.name.startswith(".")],
                key=lambda x: os.path.basename(x).lower())
        except Exception:
            cfg_sources = []
    app.disk_split_sources = cfg_sources
    hlist = list(cfg.get("hot_sources") or [])
    if not hlist and cfg.get("hot_source"):
        hlist = [cfg.get("hot_source")]
    hlist = [x for x in hlist if x in app.disk_split_sources]
    app.disk_split_hot_sources = hlist
    app.disk_split_hot_source = hlist[0] if hlist else ""
    app.disk_split_targets = list(cfg.get("targets") or [])
    hot = cfg.get("hot_target") or (app.disk_split_targets[0]
                                    if app.disk_split_targets else "")
    if hot not in app.disk_split_targets:
        hot = app.disk_split_targets[0] if app.disk_split_targets else ""
    app.disk_split_hot_target = hot
    active = list(cfg.get("active_sources") or [])
    index = list(cfg.get("index_targets") or [])
    n = max(len(active), len(index))
    active += [""] * (n - len(active))
    index += [""] * (n - len(index))
    app.disk_split_active_sources = active
    app.disk_split_index_targets = index
    app.disk_split_locked = bool(cfg.get("locked"))
    enabled = bool(cfg.get("enabled"))

    try:
        app.disk_split_source_tree.delete(
            *app.disk_split_source_tree.get_children())
        if not app.disk_split_sources:
            app.disk_split_source_tree.insert(
                "", "end", values=("（无图源目录）", ""), tags=("gray",))
        else:
            for t in app.disk_split_sources:
                is_hot = (t in app.disk_split_hot_sources)
                state = "热图源" if is_hot else (
                    "正常" if os.path.isdir(t) else "缺失")
                tags = ("hot_source",) if (is_hot and enabled) else (
                    () if (enabled and state == "正常") else ("gray",))
                app.disk_split_source_tree.insert(
                    "", "end", values=(t, state), tags=tags)

        active_tv = app.disk_split_source_active_tree
        default_src_tv = app.disk_split_source_default_tree
        default_tgt_tv = app.disk_split_target_default_tree
        index_tv = tv
        for tree in (active_tv, index_tv, default_src_tv, default_tgt_tv):
            tree.delete(*tree.get_children())

        # 活页表 + 索引表：严格同序号一一对应
        for i in range(n):
            s = str(active[i] or "")
            t = str(index[i] or "")
            if not s and not t:
                continue
            state = ("定向" if (s and t) else
                     ("缺目标" if s else "缺源"))
            tags = ("manual",) if (s in app.disk_split_hot_sources) else (
                ("hot",) if (s and t and enabled) else (("blank",) if not s else ()))
            active_tv.insert("", "end", iid="row%d" % i,
                             values=(s, state), tags=tags)
            index_tv.insert("", "end", iid="row%d" % i,
                            values=(t, state), tags=tags)
        if not active_tv.get_children():
            active_tv.insert("", "end", values=("（无活页配对）", ""),
                             tags=("gray",))
        if not index_tv.get_children():
            index_tv.insert("", "end", values=("（无索引目标）", ""),
                            tags=("gray",))

        active_set = {s for s in active if s}
        for s in app.disk_split_sources:
            if s in active_set:
                continue
            is_hot = (s in app.disk_split_hot_sources)
            state = "手动优先" if is_hot else (
                "默认" if os.path.isdir(s) else "缺失")
            tags = ("manual",) if is_hot else (
                ("gray",) if (not enabled or not os.path.isdir(s)) else ())
            default_src_tv.insert("", "end", values=(s, state), tags=tags)
        if not default_src_tv.get_children():
            default_src_tv.insert("", "end", values=("（无默认图源）", ""),
                                  tags=("gray",))

        index_set = {t for t in index if t}
        for t in app.disk_split_targets:
            if t in index_set:
                continue
            state = "展示" if os.path.isdir(t) else "缺失"
            tags = ("gray",) if (not enabled or state == "缺失") else ()
            default_tgt_tv.insert("", "end", values=(t, state), tags=tags)
        if not default_tgt_tv.get_children():
            default_tgt_tv.insert("", "end", values=("（无默认分盘）", ""),
                                  tags=("gray",))
    except Exception:
        return

    try:
        app.disk_split_main_index_var.set(hot or "未设置")
    except Exception:
        pass

    if not enabled:
        status = "分盘：未启用"
    elif app.disk_split_locked:
        status = ("分盘：已启用 / 索引已锁定（%d 图源 / %d 分盘）" %
                  (len(app.disk_split_sources), len(app.disk_split_targets)))
    else:
        status = ("分盘：已启用 / 未锁定（%d 图源 / %d 分盘）" %
                  (len(app.disk_split_sources), len(app.disk_split_targets)))
    if auto_enabled(cfg):
        status += " / 自动路由:%d 配对" % sum(
            1 for s, t in zip(active, index) if s and t)
    app.disk_split_status.set(status)

    # 所有可编辑控件在未启用/锁定后统一禁用；同步按钮单独允许（由 _on_sync 拦截锁定）
    for b in (getattr(app, "disk_split_source_buttons", ()) +
              getattr(app, "disk_split_target_buttons", ()) +
              getattr(app, "disk_split_pair_buttons", ())):
        try:
            b.configure(state=("normal" if (enabled and not app.disk_split_locked)
                               else "disabled"))
        except Exception:
            pass
    app.disk_split_sync_btn.configure(state=("normal" if enabled else "disabled"))
    app.disk_split_lock_btn.configure(
        text="解锁索引" if app.disk_split_locked else "锁定索引",
        state=("normal" if enabled else "disabled"))
    if getattr(app, "disk_split_delete_cb", None) is not None:
        app.disk_split_delete_cb.configure(
            state=("normal" if (enabled and not app.disk_split_locked)
                   else "disabled"))
    if enabled and getattr(app, "disk_split_delete_var", None) is not None:
        status = app.disk_split_status.get()
        hot_name = os.path.basename(app.disk_split_hot_target.rstrip("\\/"))
        hs = getattr(app, "disk_split_hot_sources", [])
        src_name = ""
        if hs:
            src_name = os.path.basename(hs[0].rstrip("\\/"))
            if len(hs) > 1:
                src_name += "+%d" % (len(hs) - 1)
        elif app.disk_split_sources:
            src_name = "未置顶"
        app.disk_split_status.set(
            status +
            (" / 图源:" + src_name if src_name else "") +
            (" / 主索引:" + hot_name if hot_name else "") +
            (" / 删除原图:开" if app.disk_split_delete_var.get()
             else " / 删除原图:关"))


def _prefix_or_warn(app):
    p = getattr(app, "prefix", "") or ""
    if not p:
        from tkinter import messagebox
        messagebox.showwarning("分盘", "请先选择图库/确定索引前缀")
        return ""
    return p


def _save(app):
    p = _prefix_or_warn(app)
    if not p:
        return False
    cfg = load_config(p)
    cfg["enabled"] = bool(app.disk_split_enabled.get())
    cfg["sources"] = list(app.disk_split_sources)
    hlist = [x for x in getattr(app, "disk_split_hot_sources", [])
             if x in app.disk_split_sources]
    # 去重保序
    seen = set()
    hlist = [x for x in hlist if not (x in seen or seen.add(x))]
    cfg["hot_sources"] = hlist
    cfg["hot_source"] = hlist[0] if hlist else ""
    cfg["targets"] = list(app.disk_split_targets)
    hot = getattr(app, "disk_split_hot_target", "")
    if hot not in app.disk_split_targets:
        hot = app.disk_split_targets[0] if app.disk_split_targets else ""
    cfg["hot_target"] = hot
    cfg["active_sources"] = list(getattr(app, "disk_split_active_sources", []))
    cfg["index_targets"] = list(getattr(app, "disk_split_index_targets", []))
    cfg["delete_source"] = bool(app.disk_split_delete_var.get())
    cfg["locked"] = bool(app.disk_split_locked)
    try:
        main_root = (app.dir_var.get() or "").strip()
    except Exception:
        main_root = ""
    if main_root:
        cfg["source_root"] = os.path.abspath(main_root)
    elif not cfg.get("source_root"):
        cfg["source_root"] = source_root(p)
    reconcile_auto(cfg)
    save_config(p, cfg)
    # _save 之后 UI 以磁盘配置为准；回写内存，避免在 refresh 前继续使用旧配对
    app.disk_split_active_sources = list(cfg.get("active_sources") or [])
    app.disk_split_index_targets = list(cfg.get("index_targets") or [])
    app.disk_split_hot_target = cfg.get("hot_target", "")
    return True


def _on_toggle(app):
    p = _prefix_or_warn(app)
    if not p:
        app.disk_split_enabled.set(False)
        return
    if app.disk_split_enabled.get() and not app.disk_split_targets:
        # 允许先勾选再添加目录
        pass
    if _save(app):
        refresh_ui(app)
        app._log("分盘复制：" + ("已启用" if app.disk_split_enabled.get()
                                 else "已关闭"))


def _selected_values(tree) -> list:
    if tree is None:
        return []
    out = []
    for iid in tree.selection():
        try:
            v = str(tree.item(iid, "values")[0])
        except Exception:
            continue
        if v and not v.startswith("（"):
            out.append(v)
    return out


def _target_trees(app):
    return (getattr(app, "disk_split_tree", None),
            getattr(app, "disk_split_target_default_tree", None))


def _on_set_hot(app, target=None):
    """把指定分盘置顶并设为热索引；仅解锁后可改。"""
    if not app.disk_split_enabled.get() or app.disk_split_locked:
        return
    if target is None:
        for tree in _target_trees(app):
            vals = _selected_values(tree)
            if vals:
                target = vals[0]
                break
        if not target:
            return
    if target not in app.disk_split_targets:
        return
    app.disk_split_targets = [target] + [
        t for t in app.disk_split_targets if t != target]
    app.disk_split_hot_target = target
    _save(app)
    refresh_ui(app)
    app._log("分盘热索引：" + target)


def _drag_start(app, event, which="target"):
    tv = (app.disk_split_source_tree if which == "source" else
          app.disk_split_source_active_tree if which == "auto_source" else
          app.disk_split_source_default_tree if which == "pair_source" else
          app.disk_split_target_default_tree if which == "target_default" else
          app.disk_split_tree)
    app._disk_split_drag = (which, tv.identify_row(event.y), event.y)


def _drag_drop(app, event, which="target"):
    tv = (app.disk_split_source_tree if which == "source" else
          app.disk_split_source_active_tree if which == "auto_source" else
          app.disk_split_source_default_tree if which == "pair_source" else
          app.disk_split_target_default_tree if which == "target_default" else
          app.disk_split_tree)
    state = getattr(app, "_disk_split_drag", None)
    app._disk_split_drag = None
    if not state or not app.disk_split_enabled.get() or app.disk_split_locked:
        return
    dwhich, iid, y0 = state
    if dwhich != which or not iid:
        return
    if which == "pair_source":
        # 从左侧默认表把源目录拖到右侧默认表某一行，直接建立配对
        tt = app.disk_split_target_default_tree
        try:
            tx = event.x_root - tt.winfo_rootx()
            ty = event.y_root - tt.winfo_rooty()
            if 0 <= tx < tt.winfo_width() and 0 <= ty < tt.winfo_height():
                tiid = tt.identify_row(ty)
                if tiid:
                    src = str(tv.item(iid, "values")[0])
                    tgt = str(tt.item(tiid, "values")[0])
                    _pair_values(app, src, tgt)
        except Exception:
            pass
        return
    if abs(event.y - y0) < 4:
        return
    first = (tv.get_children() or [None])[0]
    if not first or iid == first:
        return
    # 松开在列表顶部附近才置顶，避免普通点击误触
    top = tv.bbox(first)
    if top and event.y <= top[1] + top[3] + 2:
        target = str(tv.item(iid, "values")[0])
        if which == "source":
            _on_set_hot_source(app, target)
        elif which == "auto_source":
            # 拖到顶部：调整活页表/索引表同一行的顺序
            try:
                idx = int(str(iid).replace("row", ""))
                active = list(app.disk_split_active_sources)
                index = list(app.disk_split_index_targets)
                n = max(len(active), len(index))
                active += [""] * (n - len(active))
                index += [""] * (n - len(index))
                pair = (active.pop(idx), index.pop(idx))
                active.insert(0, pair[0])
                index.insert(0, pair[1])
                app.disk_split_active_sources = active
                app.disk_split_index_targets = index
                _save(app)
                refresh_ui(app)
            except (ValueError, IndexError):
                pass
        else:
            _on_set_hot(app, target)


def _on_toggle_delete(app):
    p = _prefix_or_warn(app)
    if not p or not app.disk_split_enabled.get() or app.disk_split_locked:
        return
    if _save(app):
        refresh_ui(app)
        app._log("分盘：构建索引完成后删除原文件 = " +
                 ("开" if app.disk_split_delete_var.get() else "关"))


def _on_set_hot_source(app, target=None):
    """设为热图源（不取消其他热图源）；仅解锁后可改。"""
    if not app.disk_split_enabled.get() or app.disk_split_locked:
        return
    if target is None:
        tree = app.disk_split_source_tree
        sel = tree.selection()
        if not sel:
            return
        target = str(tree.item(sel[0], "values")[0])
    if target not in app.disk_split_sources:
        return
    hot = list(getattr(app, "disk_split_hot_sources", []))
    if target not in hot:
        hot.append(target)
    # 按钮/拖拽“置顶”同时把该源移到最上面，热源集合保留其他项
    app.disk_split_sources = [target] + [
        t for t in app.disk_split_sources if t != target]
    app.disk_split_hot_sources = [target] + [
        t for t in hot if t != target]
    app.disk_split_hot_source = app.disk_split_hot_sources[0] if app.disk_split_hot_sources else ""
    _save(app)
    refresh_ui(app)
    app._log("热图源：" + target)


def _toggle_hot_source(app, target):
    """右键切换热图源：未选则设为热，已选则取消。"""
    if not app.disk_split_enabled.get() or app.disk_split_locked:
        return
    if target not in app.disk_split_sources:
        return
    hot = list(getattr(app, "disk_split_hot_sources", []))
    if target in hot:
        hot.remove(target)
    else:
        hot.append(target)
    app.disk_split_hot_sources = [x for x in app.disk_split_sources if x in hot]
    app.disk_split_hot_source = app.disk_split_hot_sources[0] if app.disk_split_hot_sources else ""
    _save(app)
    refresh_ui(app)
    app._log(("取消热图源：" if target not in app.disk_split_hot_sources
              else "热图源：") + target)


def _selected_row_values(app, tree, event):
    """右键作用于选中行：点在未选中行先选中；点在空白/选中区沿用多选。"""
    iid = tree.identify_row(event.y)
    if iid:
        sel = tree.selection()
        if iid not in sel:
            tree.selection_set(iid)
            sel = (iid,)
    else:
        sel = tree.selection()
    return [str(tree.item(i, "values")[0]) for i in sel
            if tree.exists(i) and tree.item(i, "values")]


def _context_menu(app, tv, event, entries):
    """显示右键菜单；entries = [(label, command, state)]。"""
    import tkinter as tk
    menu = tk.Menu(tv, tearoff=0)
    for label, command, state in entries:
        menu.add_command(label=label, command=command, state=state)
    try:
        menu.tk_popup(event.x_root, event.y_root)
    finally:
        menu.grab_release()


def _set_hot_sources(app, targets):
    """批量设为热图源，保留已有其他热源。"""
    if not app.disk_split_enabled.get() or app.disk_split_locked:
        return
    hot = list(getattr(app, "disk_split_hot_sources", []))
    for t in targets:
        if t in app.disk_split_sources and t not in hot:
            hot.append(t)
    app.disk_split_hot_sources = [x for x in app.disk_split_sources if x in hot]
    app.disk_split_hot_source = (
        app.disk_split_hot_sources[0] if app.disk_split_hot_sources else "")
    _save(app)
    refresh_ui(app)
    app._log("设为热图源：" + ", ".join(targets))


def _unset_hot_sources(app, targets):
    """批量取消热图源。"""
    if not app.disk_split_enabled.get() or app.disk_split_locked:
        return
    drop = set(targets)
    hot = [x for x in getattr(app, "disk_split_hot_sources", [])
           if x not in drop]
    app.disk_split_hot_sources = [x for x in app.disk_split_sources if x in hot]
    app.disk_split_hot_source = (
        app.disk_split_hot_sources[0] if app.disk_split_hot_sources else "")
    _save(app)
    refresh_ui(app)
    app._log("取消热图源：" + ", ".join(targets))


def _on_source_menu(app, event):
    """图源表右键：支持多选批量设为/取消热图源。"""
    if not app.disk_split_enabled.get():
        return
    tv = app.disk_split_source_tree
    if app.disk_split_locked:
        _context_menu(app, tv, event, [("索引已锁定，请先解锁", None, "disabled")])
        return
    targets = [t for t in _selected_row_values(app, tv, event)
               if t in app.disk_split_sources]
    if not targets:
        return
    hs = set(getattr(app, "disk_split_hot_sources", []))
    entries = []
    if any(t not in hs for t in targets):
        entries.append(("设为热图源", lambda: _set_hot_sources(app, targets), "normal"))
    if any(t in hs for t in targets):
        entries.append(("取消热图源", lambda: _unset_hot_sources(app, targets), "normal"))
    if entries:
        _context_menu(app, tv, event, entries)


def _on_target_menu(app, event, tree=None):
    """分盘表右键：设为热索引（仍然只有一个）。"""
    if not app.disk_split_enabled.get():
        return
    tv = tree or app.disk_split_tree
    if app.disk_split_locked:
        _context_menu(app, tv, event, [("索引已锁定，请先解锁", None, "disabled")])
        return
    targets = [t for t in _selected_row_values(app, tv, event)
               if t in app.disk_split_targets]
    if not targets:
        return
    target = targets[0]
    _context_menu(app, tv, event, [("设为置顶主索引",
                                    lambda: _on_set_hot(app, target), "normal")])


def _pair_values(app, src: str, tgt: str) -> bool:
    from tkinter import messagebox
    if not app.disk_split_enabled.get() or app.disk_split_locked:
        return False
    if not src or not tgt:
        return False
    if src not in app.disk_split_sources or tgt not in app.disk_split_targets:
        return False
    if src in app.disk_split_hot_sources:
        messagebox.showwarning(
            "自动索引目录",
            "手动热图源优先级更高；请先在手动图源目录取消置顶后再配对")
        return False
    if src in app.disk_split_active_sources:
        messagebox.showinfo("自动索引目录", "该图源已经在活页表中")
        return False
    if tgt in app.disk_split_index_targets:
        messagebox.showinfo("自动索引目录", "该分盘目录已经在索引表中")
        return False
    app.disk_split_active_sources.append(src)
    app.disk_split_index_targets.append(tgt)
    _save(app)
    refresh_ui(app)
    app._log("自动索引配对：" + src + " -> " + tgt)
    return True


def _on_pair(app):
    """把默认表选中的源目录与默认表选中的分盘目录配成一行。"""
    from tkinter import messagebox
    if not app.disk_split_enabled.get() or app.disk_split_locked:
        return
    srcs = _selected_values(getattr(app, "disk_split_source_default_tree", None))
    if not srcs:
        srcs = _selected_values(getattr(app, "disk_split_source_tree", None))
    tgts = _selected_values(getattr(app, "disk_split_target_default_tree", None))
    if not srcs or not tgts:
        messagebox.showinfo("自动索引目录",
                            "请分别在左侧默认表和右侧默认表选中一个目录")
        return
    _pair_values(app, srcs[0], tgts[0])


def _on_unpair(app):
    """删除选中的活页表/索引表配对行（两侧一起删）。"""
    if not app.disk_split_enabled.get() or app.disk_split_locked:
        return
    rows = set()
    for tree in (getattr(app, "disk_split_source_active_tree", None),
                 getattr(app, "disk_split_tree", None)):
        if tree is None:
            continue
        for iid in tree.selection():
            s = str(iid)
            if s.startswith("row") and s[3:].isdigit():
                rows.add(int(s[3:]))
    if not rows:
        return
    active = list(app.disk_split_active_sources)
    index = list(app.disk_split_index_targets)
    n = max(len(active), len(index))
    active += [""] * (n - len(active))
    index += [""] * (n - len(index))
    keep = [i for i in range(n) if i not in rows]
    app.disk_split_active_sources = [active[i] for i in keep]
    app.disk_split_index_targets = [index[i] for i in keep]
    _save(app)
    refresh_ui(app)


def _on_add_source(app):
    from tkinter import filedialog, messagebox
    p = _prefix_or_warn(app)
    if not p or not app.disk_split_enabled.get() or app.disk_split_locked:
        return
    d = filedialog.askdirectory(title="选择图源目录（下次增量扫描）")
    if not d:
        return
    d = os.path.abspath(d)
    root = os.path.abspath(source_root(p))
    if (os.path.normcase(d) != os.path.normcase(root)
            and _safe_rel(d, root) is None):
        messagebox.showwarning("图源目录", "图源目录必须在主图库根目录下")
        return
    if any(_overlaps(d, t) for t in app.disk_split_targets):
        messagebox.showwarning("图源目录", "图源目录不能与分盘目录重叠")
        return
    if d in app.disk_split_sources:
        messagebox.showinfo("图源目录", "该目录已经在列表中")
        return
    app.disk_split_sources.append(d)
    _save(app)
    refresh_ui(app)


def _on_remove_source(app):
    if app.disk_split_locked:
        return
    tree = app.disk_split_source_tree
    sel = tree.selection()
    if not sel:
        return
    drop = {str(tree.item(i, "values")[0]) for i in sel}
    app.disk_split_sources = [t for t in app.disk_split_sources if t not in drop]
    app.disk_split_hot_sources = [
        x for x in getattr(app, "disk_split_hot_sources", [])
        if x not in drop and x in app.disk_split_sources]
    app.disk_split_hot_source = (app.disk_split_hot_sources[0]
                                 if app.disk_split_hot_sources else "")
    _save(app)
    refresh_ui(app)


def _on_add(app):
    from tkinter import filedialog, messagebox
    p = _prefix_or_warn(app)
    if not p or not app.disk_split_enabled.get() or app.disk_split_locked:
        return
    d = filedialog.askdirectory(title="选择分盘目录（图库副本）")
    if not d:
        return
    d = os.path.abspath(d)
    root = source_root(p)
    if _overlaps(d, root):
        messagebox.showwarning("分盘", "分盘目录不能与主图库目录重叠")
        return
    if d in app.disk_split_targets:
        messagebox.showinfo("分盘", "该目录已经在列表中")
        return
    if not app.disk_split_targets:
        app.disk_split_hot_target = d
    app.disk_split_targets.append(d)
    _save(app)
    refresh_ui(app)


def _on_remove(app):
    if app.disk_split_locked:
        return
    drop = set()
    for tree in _target_trees(app):
        drop.update(_selected_values(tree))
    if not drop:
        return
    app.disk_split_targets = [t for t in app.disk_split_targets if t not in drop]
    if app.disk_split_hot_target in drop or app.disk_split_hot_target not in app.disk_split_targets:
        app.disk_split_hot_target = (app.disk_split_targets[0]
                                     if app.disk_split_targets else "")
    _save(app)
    refresh_ui(app)


def _on_unlock(app):
    p = _prefix_or_warn(app)
    if not p or not app.disk_split_enabled.get():
        return
    app.disk_split_locked = not app.disk_split_locked
    _save(app)
    refresh_ui(app)


def _on_sync(app):
    p = _prefix_or_warn(app)
    if not p or not app.disk_split_enabled.get():
        return
    if app.disk_split_locked:
        from tkinter import messagebox
        messagebox.showinfo("分盘", "索引已锁定，请先解锁后再同步")
        return
    if not app.disk_split_targets:
        from tkinter import messagebox
        messagebox.showwarning("分盘", "还没有分盘目录")
        return
    app._set_busy(True, "分盘复制中…")

    def worker():
        try:
            rep = sync_after_index(p, force=True)
            app.q.put(("log", "分盘同步完成：%r" % (rep,)))
            app.q.put(("disk_split_done", rep))
        except Exception as e:                                  # noqa: BLE001
            app.q.put(("error", (str(e), "", "分盘同步失败")))

    threading.Thread(target=worker, daemon=True).start()
