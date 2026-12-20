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
    # 增量只写热盘；全量仍复制到全部分盘
    targets = [hot] if incremental else targets_all
    for t in targets:
        os.makedirs(t, exist_ok=True)
    LOGGER.info("分盘复制开始：%d 张 -> %s%s", len(paths),
                "热盘 " + hot if incremental else "全部分盘",
                "（只复制/校验，在后台线程执行）")
    copied = skipped = missing = conflict = 0
    total = len(paths)
    delete_candidates = []
    bad_sources = 0
    for i, src in enumerate(paths, 1):
        src = str(src)
        src_abs = os.path.abspath(src)
        rel = _safe_rel(src, root)
        # 已经位于分盘（上次删除原图后重写过的索引）→ 视为已分发
        if not rel:
            on_target = any(_safe_rel(src, t) for t in targets_all)
            if on_target:
                skipped += len(targets)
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
        source_ok = True
        for t in targets:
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
            delete_candidates.append((src, rel))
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
            mapping = {os.path.abspath(src): os.path.join(hot, rel)
                       for src, rel in delete_candidates}
            try:
                rewritten = _rewrite_path_arrays(prefix, mapping)
                if rewritten < 1:
                    raise IOError("索引路径数组未改写")
                for src, _rel in delete_candidates:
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
           "locked": True}
    LOGGER.info("分盘同步完成：复制 %d / 跳过 %d / 缺失 %d / 冲突 %d / 删除 %d",
                copied, skipped, missing, conflict, deleted)
    return rep


# ------------------------------------------------------------------ GUI 插件
def attach_ui(app, notebook) -> None:
    """在左侧参数 Notebook 增加「分盘」页；不修改主界面其它布局。"""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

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

    # 上方：图源目录（热图源决定下一次增量扫描哪个源目录）
    src_box = ttk.LabelFrame(frame, text="图源目录", padding=(4, 2))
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
                          show="headings", height=4, selectmode="extended")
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

    # 选择分盘目录
    row = ttk.Frame(frame)
    row.pack(fill="x", pady=(4, 2))
    ttk.Label(row, text="选择分盘目录：").pack(side="left")
    btn_pick = ttk.Button(row, text="添加目录…", width=9,
                          command=lambda: _on_add(app))
    btn_pick.pack(side="left", padx=(4, 0))
    btn_del = ttk.Button(row, text="移除", width=5,
                         command=lambda: _on_remove(app))
    btn_del.pack(side="left", padx=(4, 0))
    btn_hot = ttk.Button(row, text="置顶", width=5,
                         command=lambda: _on_set_hot(app))
    btn_hot.pack(side="left", padx=(4, 0))

    # 下方分盘列表（带横纵滚动条；无目录/未启用时整表灰色）
    wrap = ttk.Frame(frame)
    wrap.pack(fill="both", expand=True, pady=(4, 2))
    tv = ttk.Treeview(wrap, columns=("path", "state"), show="headings",
                      height=4, selectmode="extended")
    tv.heading("path", text="分盘目录")
    tv.heading("state", text="状态")
    tv.column("path", width=270, minwidth=120, anchor="w", stretch=True)
    tv.column("state", width=60, minwidth=50, anchor="center", stretch=False)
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
    tv.bind("<ButtonPress-1>", lambda e: _drag_start(app, e, "target"))
    tv.bind("<ButtonRelease-1>", lambda e: _drag_drop(app, e, "target"))
    tv.bind("<Button-3>", lambda e: _on_target_menu(app, e))
    app.disk_split_tree = tv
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
    app.disk_split_buttons = (app.disk_split_source_buttons +
                              app.disk_split_target_buttons +
                              (app.disk_split_sync_btn,
                               app.disk_split_lock_btn))
    app.disk_split_sources = []
    app.disk_split_hot_sources = []
    app.disk_split_hot_source = ""
    app.disk_split_targets = []
    app.disk_split_hot_target = ""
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
        # 首次没有显式图源时，列出主图库根下的直接子目录作为候选批次；
        # 不自动置顶任何一个热图源，避免误扫/误删非热批次。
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
    if hot in app.disk_split_targets:
        # 热索引始终置顶显示
        app.disk_split_targets = [hot] + [
            x for x in app.disk_split_targets if x != hot]
    app.disk_split_hot_target = hot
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
        app.disk_split_tree.delete(*app.disk_split_tree.get_children())
    except Exception:
        return
    if not app.disk_split_targets:
        app.disk_split_tree.insert("", "end", values=("（无分盘目录）", ""),
                                   tags=("gray",))
    else:
        for idx, t in enumerate(app.disk_split_targets):
            state = "热索引" if idx == 0 else (
                "正常" if os.path.isdir(t) else "缺失")
            tags = ("hot",) if (idx == 0 and enabled) else (
                () if (enabled and state == "正常") else ("gray",))
            app.disk_split_tree.insert("", "end", values=(t, state),
                                       tags=tags)
    if not enabled:
        status = "分盘：未启用"
    elif app.disk_split_locked:
        status = ("分盘：已启用 / 索引已锁定（%d 图源 / %d 分盘）" %
                  (len(app.disk_split_sources), len(app.disk_split_targets)))
    else:
        status = ("分盘：已启用 / 未锁定（%d 图源 / %d 分盘）" %
                  (len(app.disk_split_sources), len(app.disk_split_targets)))
    app.disk_split_status.set(status)
    state = "normal" if enabled else "disabled"
    for b in getattr(app, "disk_split_buttons", ()):
        try:
            b.configure(state=state)
        except Exception:
            pass
    app.disk_split_lock_btn.configure(
        text="解锁索引" if app.disk_split_locked else "锁定索引",
        state=("normal" if enabled else "disabled"))
    if getattr(app, "disk_split_delete_cb", None) is not None:
        app.disk_split_delete_cb.configure(
            state=("normal" if (enabled and not app.disk_split_locked)
                   else "disabled"))
    if enabled and getattr(app, "disk_split_delete_var", None) is not None:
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
            app.disk_split_status.get() +
            (" / 图源:" + src_name if src_name else "") +
            (" / 热盘:" + hot_name if hot_name else "") +
            (" / 删除原图:开" if app.disk_split_delete_var.get()
             else " / 删除原图:关"))
    if app.disk_split_locked:
        # 锁定后禁止改图源/分盘，必须先解锁
        for b in (getattr(app, "disk_split_source_buttons", ()) +
                  getattr(app, "disk_split_target_buttons", ())):
            b.configure(state="disabled")
        app.disk_split_sync_btn.configure(state="normal")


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
    save_config(p, cfg)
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


def _on_set_hot(app, target=None):
    """把指定分盘置顶并设为热索引；仅解锁后可改。"""
    if not app.disk_split_enabled.get() or app.disk_split_locked:
        return
    if target is None:
        tree = app.disk_split_tree
        sel = tree.selection()
        if not sel:
            return
        target = str(tree.item(sel[0], "values")[0])
    if target not in app.disk_split_targets:
        return
    app.disk_split_targets = [target] + [
        t for t in app.disk_split_targets if t != target]
    app.disk_split_hot_target = target
    _save(app)
    refresh_ui(app)
    app._log("分盘热索引：" + target)


def _drag_start(app, event, which="target"):
    tv = (app.disk_split_source_tree if which == "source"
          else app.disk_split_tree)
    app._disk_split_drag = (which, tv.identify_row(event.y), event.y)


def _drag_drop(app, event, which="target"):
    tv = (app.disk_split_source_tree if which == "source"
          else app.disk_split_tree)
    state = getattr(app, "_disk_split_drag", None)
    app._disk_split_drag = None
    if not state or not app.disk_split_enabled.get() or app.disk_split_locked:
        return
    dwhich, iid, y0 = state
    if dwhich != which or not iid or abs(event.y - y0) < 4:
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


def _on_target_menu(app, event):
    """分盘表右键：设为热索引（仍然只有一个）。"""
    if not app.disk_split_enabled.get():
        return
    tv = app.disk_split_tree
    if app.disk_split_locked:
        _context_menu(app, tv, event, [("索引已锁定，请先解锁", None, "disabled")])
        return
    targets = [t for t in _selected_row_values(app, tv, event)
               if t in app.disk_split_targets]
    if not targets:
        return
    target = targets[0]
    _context_menu(app, tv, event, [("设为热索引",
                                    lambda: _on_set_hot(app, target), "normal")])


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
    tree = app.disk_split_tree
    sel = tree.selection()
    if not sel:
        return
    drop = {str(tree.item(i, "values")[0]) for i in sel}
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
