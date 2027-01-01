# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# ImageSearchTool · 图库检索管理器 — 混合检索引擎：融合建库（单遍解码）+ 两级漏斗检索 + 索引生命周期
# Copyright (C) 2026 zccored
#
# 本程序是自由软件：你可以再发布和/或修改它，但必须遵守 GNU Affero 通用公共
# 许可证 v3.0（AGPL-3.0-only）的条款；本程序不提供任何担保。完整条款见根目录 LICENSE。
# This program is free software under the GNU Affero General Public License
# v3.0 (AGPL-3.0-only), WITHOUT ANY WARRANTY. See the LICENSE file for terms.
# ---------------------------------------------------------------------------

"""
混合检索引擎：把“二值法粗筛”与“ResNet 精排”串成一条漏斗式流水线。

数据流：
  查询图
    ├─ [阶段1] 二值法粗筛（Hu 矩 + 二值指纹，纯 CPU 毫秒级）
    │        在全集上算距离 -> 取 top coarse_k 张候选（记录库内行号）
    ├─ [阶段2] ResNet 精排
    │        方式A（有全库索引）：按行号取特征，一次矩阵乘法出余弦分
    │        方式B（无全库索引）：只对候选实时批量抽特征再打分
    └─ 按精排分取 top_k（若无法加载 torch，退化为粗筛分排序并提示）

关键约定：粗筛路径列表与精排索引按“完全相同的顺序、相同的集合”追加，
_open 时做 O(N) 逐位校验，防止历史损坏导致按行取特征错位。
"""
from __future__ import annotations

import os
import threading

import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .coarse import CoarseIndex
from .config import Config
from .fine import ResNetExtractor
from .io_utils import LOGGER, collect_images, human_bytes
from .store import IndexFiles, meta_of
from . import whiten


def _resolve_db_root(prefix: str, img_dir: Optional[str] = None,
                     paths: Optional[List[str]] = None,
                     prev_root: str = "") -> str:
    """推导真实的图库根目录（修复旧实现把 .gallery_index 索引目录写入 meta['db_root'] 的问题）。"""
    if img_dir:
        return os.path.abspath(img_dir)
    if prev_root:
        norm_prev = os.path.normpath(str(prev_root))
        if os.path.basename(norm_prev).lower() != ".gallery_index":
            return norm_prev
    idx_dir = os.path.dirname(os.path.abspath(prefix))
    if os.path.basename(idx_dir).lower() == ".gallery_index":
        return os.path.dirname(idx_dir)
    if paths:
        try:
            sample_dirs = [os.path.dirname(os.path.abspath(p)) for p in paths[:256] if p]
            if sample_dirs:
                cp = os.path.commonpath(sample_dirs)
                if cp:
                    return cp
        except ValueError:
            pass
    return idx_dir


def _wrap_frame(frame_sink, phase: str):
    """给可视化帧回调绑阶段标记（None -> None）。"""
    if frame_sink is None:
        return None
    return lambda path, data: frame_sink(path, data, phase)


# ---------------------------------------------------------------------------
# 结果模型
# ---------------------------------------------------------------------------
@dataclass
class Hit:
    rank: int
    path: str
    fine_score: float               # ResNet 余弦相似度（NaN=未精排）
    coarse_score: float             # 粗筛综合分（1 - 融合距离，越大越相似）
    d_hu: float                     # 原始 Hu 标准化距离
    d_fp: float                     # 原始二值指纹汉明比例
    box: Optional[Tuple[float, float, float, float]] = None  # 瓦片命中框(原图像素)，整图命中为 None
    match_kind: str = "full"        # full / tile（命中类型，混合检索展示用）


@dataclass
class Outcome:
    query: str
    hits: List[Hit] = field(default_factory=list)
    db_size: int = 0
    coarse_kept: int = 0
    coarse_only: bool = False
    self_excluded: bool = False
    times: dict = field(default_factory=dict)   # 各阶段耗时（秒）
    method: str = "full"            # full / tiles / hybrid（检索模式）


# ---------------------------------------------------------------------------
# 阶段边界事件：进度回调除了“计数”，还会收到 save / done 两个明确边界，
#   让 GUI 能在“特征提取完成”与“落盘完成”分别打点（性能图需要确切结束状态）。
# ---------------------------------------------------------------------------
def _phase(progress, done: int, total: int, phase: str) -> None:
    if progress is None:
        return
    try:
        progress(int(done), int(max(total, 1)), phase)
    except Exception:                       # noqa: BLE001 —— 打点失败不影响建库
        pass


# ---------------------------------------------------------------------------
# 引擎
# ---------------------------------------------------------------------------
class HybridEngine:

    def __init__(self, cfg: Config):
        from .runtime import configure_opencv_threads
        self.opencv_threads = configure_opencv_threads(cfg.opencv_threads)
        self.cfg = cfg
        # 让解码层跟随配置的 PNG 解码器（cv2 全尺寸 / pillow）
        from .io_utils import (set_big_decode_limit, set_cv2_rgb_direct,
                               set_png_decoder, silence_png_noise)
        set_png_decoder(getattr(cfg, "png_decoder", "cv2"))
        set_cv2_rgb_direct(getattr(cfg, "cv2_rgb_direct", True))
        if getattr(cfg, "png_decoder", "cv2") == "libdeflate":
            try:                             # 让使用者一眼看到旁路是否真的生效
                from . import png_fast as _pf
                LOGGER.info("PNG 解码器：libdeflate 旁路（%s）", _pf.describe())
            except Exception:                # noqa: BLE001
                pass
            # libdeflate 路径的每线程 scratch 上限（内存与复用的折中，见 png_fast.py）
            try:
                from . import png_fast
                png_fast.set_scratch_cap_mb(getattr(cfg, "png_fast_scratch_mb", 32.0))
            except Exception as e:                 # noqa: BLE001
                LOGGER.debug("png_fast 初始化失败（将回退 cv2）: %r", e)
        if getattr(cfg, "silence_png_warnings", True):
            silence_png_noise(True)      # 屏蔽 libpng iCCP/cHRM stderr 噪音
        set_big_decode_limit(getattr(cfg, "big_decode_conc", 16))
        self.coarse = CoarseIndex(cfg)
        self.prefix: Optional[str] = None
        self.meta: dict = {}
        # 存储格式：npz（旧，整体读入）或 sidecar（可 mmap 的 .npy，快且省内存）。
        # 新建索引用 cfg.fast_load 决定；已有索引以 meta 标记为准（open 时覆盖）。
        self._storage: str = ("sidecar" if getattr(cfg, "fast_load", False)
                              else "npz")
        # 精排索引（懒加载 mmap）
        self._fine_feats = None          # (N,D) ndarray / memmap（L2 归一化）
        self._fine_npz = None
        # 精排白化（可选）：(mu, W, meta)；None=未启用/侧车缺失
        self._whiten = None
        # 精排特征提取器（懒加载）
        self._extractor: Optional[ResNetExtractor] = None

    # ==================================================================
    # 索引构建 / 增量 / 重建
    # ==================================================================
    def build(self, prefix: str, img_dir: Optional[str] = None,
              paths: Optional[List[str]] = None, limit: Optional[int] = None,
              force: bool = False, progress=None, frame_sink=None) -> int:
        """
        从零构建整套索引：粗筛必建，精排索引由 cfg.store_fine 决定。
        img_dir / paths 二选一（paths 供 GUI“勾选部分图片建索引”使用）。
        progress(done, total, phase)：phase ∈ {"fused", "coarse", "fine"}，
        需要 ResNet 全库索引时走“融合建库”（fused）：单遍解码同时产出
        粗筛指纹与 ResNet 特征，CPU 解码与 GPU 前向并行推进；
        只建粗筛时 phase="coarse"。
        frame_sink(path, data, phase)：可选可视化帧回调（phase 同上），
        粗筛帧 data=64×64 二值点阵，精排帧 data=16×16×3 RGB 采样象限；
        回调内异常不影响索引主流程。
        """
        files = IndexFiles(prefix)
        if files.meta_exists() and not force:
            raise FileExistsError(
                f"索引 {prefix}.* 已存在；请加 --force 重建，或用 add 增量入库")
        start = time.time()
        c_prof_on = (os.environ.get("IMAGE_SEARCH_C_PROF") == "1")
        c_prof_json = os.environ.get("IMAGE_SEARCH_PROF_JSON", "").strip()
        _pf_mod = None
        _t_build0 = time.perf_counter() if c_prof_on else 0.0
        _extract_init_s = 0.0
        _collect_s = 0.0
        if c_prof_on:
            from . import png_fast as _pf_mod
            _pf_mod.reset_stats()
            _pf_mod.prof_reset()
            _pf_mod.prof_configure(True)
        try:
            # 帧交错追踪：默认关闭（None）。开启时每张仅多几次 perf_counter，不改流水线。
            self._trace = [] if os.environ.get("HERMES_TRACE") == "1" else None
            self._trace_last_end = 0.0

            _tc0 = time.perf_counter() if c_prof_on else 0.0
            if paths is None:
                if not img_dir:
                    raise ValueError("需要 img_dir 或 paths 之一")
                paths = collect_images(img_dir, self.cfg.extensions, limit=limit)
            elif limit is not None and limit > 0:
                paths = paths[:limit]
            if c_prof_on:
                _collect_s = time.perf_counter() - _tc0
                _pf_mod.route_set("scanned_files", len(paths))

            self._active_prefix = prefix
            self._active_db_root = _resolve_db_root(prefix, img_dir, paths)
            self._prep_cache = self._make_prep_cache(prefix)
            has_fine = False
            feat_dim = None
            if self.cfg.store_fine:
                # 融合建库：单遍解码 + 解码线程并行产出两类特征
                _te0 = time.perf_counter() if c_prof_on else 0.0
                self._get_extractor()            # 提前初始化模型（错误尽早暴露）
                if c_prof_on:
                    _extract_init_s = time.perf_counter() - _te0
                fused_prog = self._fused_cb(progress)
                ok, feats = self._fused_ingest(paths, progress=fused_prog,
                                               frame_sink=frame_sink)
                if feats is None or len(ok) == 0:
                    raise RuntimeError(
                        "没有可入库的图片（检查目录、扩展名或图片完整性）")
                if ok != self.coarse.paths:
                    raise RuntimeError(
                        "融合建库内部顺序不一致（粗筛与精排结果集错位），请联系排查")
                n_done = len(ok)
                LOGGER.info("特征提取完成：%d 张（粗筛指纹 + ResNet 特征，单遍解码）",
                            n_done)
                _phase(progress, n_done, n_done, "save")   # 明确的阶段边界
                _ts0 = _pf_mod.prof_now() if c_prof_on else 0
                files.save_fine(self.coarse.paths, feats,
                                sidecar=self._storage == "sidecar")
                self._keep_fine(feats)
                has_fine = True
                feat_dim = feats.shape[1]
                n = self.coarse.size
                self._save_all(files, has_fine=has_fine, feature_dim=feat_dim)
                if c_prof_on:
                    _pf_mod.prof_record(_pf_mod.ST_DISK_SAVE, _pf_mod.prof_now() - _ts0,
                                        feats.nbytes, 0)
            else:
                n = self.coarse.add_paths(
                    paths, progress=self._coarse_cb(progress),
                    frame_sink=_wrap_frame(frame_sink, "coarse"))
                if n == 0:
                    raise RuntimeError(
                        "没有可入库的图片（检查目录、扩展名或图片完整性）")
                _phase(progress, n, n, "save")
                _ts0 = _pf_mod.prof_now() if c_prof_on else 0
                self._save_all(files, has_fine=has_fine, feature_dim=feat_dim)
                if c_prof_on:
                    _pf_mod.prof_record(_pf_mod.ST_DISK_SAVE, _pf_mod.prof_now() - _ts0, 0, 0)

            self._close_checkpoint()
            _phase(progress, self.coarse.size, self.coarse.size, "done")
            self._log_prep_cache()
            LOGGER.info("索引构建完成：%d 张，耗时 %.1f s，输出前缀 %s.*",
                        self.coarse.size, time.time() - start, prefix)
            self._dump_trace(prefix)
            return self.coarse.size
        finally:
            if c_prof_on and _pf_mod is not None:
                build_wall_s = time.perf_counter() - _t_build0
                snap = _pf_mod.prof_snapshot()
                rc = _pf_mod.route_stats()
                pstats = _pf_mod.stats()
                rc["indexed_ok"] = self.coarse.size
                _pf_mod.prof_configure(False)
                if c_prof_json:
                    import json as _json
                    os.makedirs(os.path.dirname(os.path.abspath(c_prof_json)), exist_ok=True)
                    rep = {
                        "build_wall_s": round(build_wall_s, 6),
                        "collect_images_s": round(_collect_s, 6),
                        "extractor_init_s": round(_extract_init_s, 6),
                        "init_and_overhead_s": round(_collect_s + _extract_init_s, 6),
                        "qpc_freq": snap.get("qpc_freq", 0),
                        "route_counts": rc,
                        "png_fast_stats": pstats,
                        "stages": snap.get("stages", {}),
                    }
                    with open(c_prof_json, "w", encoding="utf-8") as _fh:
                        _json.dump(rep, _fh, ensure_ascii=False, indent=2)

    def add(self, prefix: str, img_dir: Optional[str] = None,
            paths: Optional[List[str]] = None, limit: Optional[int] = None,
            progress=None, frame_sink=None) -> int:
        """增量入库：仅处理新路径/新内容（md5 去重）。img_dir / paths 二选一。
        progress / frame_sink 语义同 build（新图入库同样走融合单遍解码）。"""
        self.open(prefix)
        if paths is None:
            if not img_dir:
                raise ValueError("需要 img_dir 或 paths 之一")
            paths = collect_images(img_dir, self.cfg.extensions, limit=limit)
        elif limit is not None and limit > 0:
            paths = paths[:limit]
        self._active_prefix = prefix
        self._active_db_root = _resolve_db_root(
            prefix, img_dir, paths,
            prev_root=str((self.meta or {}).get("db_root", "")))
        self._prep_cache = self._make_prep_cache(prefix)
        old_n = self.coarse.size
        old_has_fine = self._fine_feats is not None
        start = time.time()

        if old_has_fine or self.cfg.store_fine:
            # 新图路径过滤（已在库的路径无需重新解码）
            existing = {os.path.normcase(os.path.abspath(x))
                        for x in self.coarse.paths}
            todo = [p for p in paths
                    if os.path.normcase(os.path.abspath(p)) not in existing]
            if not todo:
                LOGGER.info("无新增图片（路径与内容均重复）")
                return 0
            self._get_extractor()
            ok, new_feats = self._fused_ingest(
                todo, progress=self._fused_cb(progress),
                frame_sink=frame_sink)
            if new_feats is None or len(ok) == 0:
                LOGGER.info("无新增图片（内容均重复）")
                return 0
            added = len(ok)
            if self.coarse.paths[old_n:] != ok:
                raise RuntimeError("融合增量内部顺序不一致，请联系排查")
            LOGGER.info("特征提取完成：新增 %d 张", added)
            _phase(progress, added, added, "save")
            if old_has_fine:
                # 必须拷贝：np.asarray(memmap) 仍会持有旧 fine.npy 的映射；
                # 后面的 release_fine() 清掉引擎引用后，base 仍会让 Windows
                # 无法替换 gallery.fine.npy，导致增量保存 WinError 5。
                base = np.array(self._fine_feats, dtype=np.float32, copy=True)
                if getattr(self, "_whiten", None) is not None:
                    # 增量必须基于磁盘上的原始特征；否则会把白化旧行与原始新行
                    # 拼成混合空间。侧车随之作废，完成后再 whiten 重建。
                    from . import whiten as _W
                    _raw = IndexFiles(prefix).load_fine(
                        mmap=False, sidecar=self._storage == "sidecar")
                    base = np.array(_raw["features"], dtype=np.float32, copy=True)
                    self.release_fine()      # 先释放白化 mmap，Windows 才能删侧车
                    _W.remove(prefix)
                    self._whiten = None
                    LOGGER.warning("增量入库前已删除白化侧车（新旧行会混空间）；"
                                   "完成后再运行 whiten 重新生成")
                new_feats = np.concatenate([base, new_feats], axis=0)
            self.release_fine()            # 解除旧 mmap（Windows 无法替换被映射文件）
            self._keep_fine(new_feats)
            IndexFiles(prefix).save_fine(self.coarse.paths, new_feats,
                                         sidecar=self._storage == "sidecar")
            self._save_all(IndexFiles(prefix), has_fine=True,
                           feature_dim=new_feats.shape[1])
        else:
            added = self.coarse.add_paths(
                paths, progress=self._coarse_cb(progress),
                frame_sink=_wrap_frame(frame_sink, "coarse"))
            if added == 0:
                LOGGER.info("无新增图片（路径与内容均重复）")
                return 0
            _phase(progress, added, added, "save")
            self._save_all(IndexFiles(prefix), has_fine=False)
        self._close_checkpoint()
        _phase(progress, self.coarse.size, self.coarse.size, "done")
        self._log_prep_cache()
        LOGGER.info("增量入库完成：+%d 张（总计 %d），耗时 %.1f s",
                    added, self.coarse.size, time.time() - start)
        return added

    # ------------------------------------------------------------------
    # 预处理缓存（L2 内存 + L3 磁盘）
    # ------------------------------------------------------------------
    def _make_prep_cache(self, prefix: str):
        """按索引前缀创建/复用预处理缓存；关闭时返回 None。"""
        if not getattr(self.cfg, "prep_cache", True):
            try:
                from .fine import set_prep_cache
                set_prep_cache(None)
            except Exception:               # noqa: BLE001
                pass
            return None
        from .fine import _PRE_DOWNSCALE_SIDE, set_prep_cache
        from .prep_cache import PrepCache, default_cache_dir
        if str(getattr(self.cfg, "prep", "cpu")) == "torch":
            # torch 预处理缓存：独立目录/签名，存 fp16 张量 + 粗筛，避免与 PIL 缓存混用
            from .prep_cache_torch import TorchPrepCache
            cache = getattr(self, "_prep_cache", None)
            if not isinstance(cache, TorchPrepCache):
                cache = TorchPrepCache(prefix, model=self.cfg.model,
                                       side=256, crop=224, enabled=True,
                                       dtype=getattr(self.cfg, "prep_cache_dtype", "u16"))
            set_prep_cache(None)              # 查询路径仍用实时预处理，不读该缓存
            return cache
        root = default_cache_dir(prefix)
        if getattr(self.cfg, "prep", "cpu") != "cpu":
            # 换实现后旧缓存张量不可复用：直接禁用，避免按路径命中旧 PIL 结果
            set_prep_cache(None)
            return None
        cache = getattr(self, "_prep_cache", None)
        if cache is None or cache.root != root or not cache.enabled:
            cache = PrepCache(root, model=self.cfg.model,
                              pre_side=_PRE_DOWNSCALE_SIDE,
                              norm_on_gpu=getattr(self.cfg, "norm_on_gpu", True))
        set_prep_cache(cache)               # 让 build-fine / 查询路径也能命中
        return cache

    def _dump_trace(self, prefix: str) -> None:
        """把帧交错追踪落盘；未开启时零成本返回。"""
        tr = getattr(self, "_trace", None)
        if not tr:
            self._trace = None
            return
        try:
            import json as _json
            out_dir = "perf_reports"
            os.makedirs(out_dir, exist_ok=True)
            path = os.path.join(out_dir, "trace_%s_%d.json"
                                % (os.path.basename(prefix), int(time.time())))
            with open(path, "w", encoding="utf-8") as fh:
                _json.dump({"prefix": prefix, "n": len(tr), "events": tr}, fh)
            LOGGER.info("帧交错追踪已写出：%s（%d 条）", path, len(tr))
        except Exception:                                  # noqa: BLE001
            LOGGER.warning("帧交错追踪落盘失败", exc_info=True)
        finally:
            self._trace = None

    def _close_checkpoint(self) -> None:
        ck = getattr(self, "_checkpoint", None)
        if ck is not None:
            try:
                ck.close()
            except Exception:                            # noqa: BLE001
                pass
            self._checkpoint = None

    def _log_prep_cache(self) -> None:
        cache = getattr(self, "_prep_cache", None)
        if cache is not None:
            try:
                if hasattr(cache, "flush"):
                    cache.flush()
            except Exception:                            # noqa: BLE001
                pass
            LOGGER.info("%s", cache.summary())

    # ------------------------------------------------------------------
    # 融合建库（单遍解码：解码一次，同时出粗筛指纹 + ResNet 张量）
    # ------------------------------------------------------------------
    @staticmethod
    def _fused_cb(progress):
        if progress is None:
            return None
        return lambda done, total: progress(done, total, "fused")

    def _fused_ingest(self, paths: List[str], progress=None,
                      frame_sink=None):
        """
        核心融合流程：
          解码线程池（daemon，数量由 decode_workers 控制）逐张执行
          “读盘→解码 RGB→灰度→二值指纹(Hu+打包)→(可选帧回调)→中心窗口→
          torchvision 预处理张量”，每批解码完成后：
            1) 粗筛特征按序入库（路径+MD5 去重），返回接受掩码；
            2) 仅对“被接受”的张量批量 GPU 前向 → L2 归一化特征行；
        返回 (入库路径列表与粗筛一致顺序, 归一化特征矩阵|None)。
        期间 CPU 解码与 GPU 前向双缓冲并行，硬件不空等。
        """
        ex = self._get_extractor()
        self._checkpoint = None
        self._feature_cache = {}
        _active = getattr(self, "_active_prefix", "")
        if (getattr(self.cfg, "feature_checkpoint", False) and _active
                and getattr(self.cfg, "store_fine", True)):
            try:
                from .feature_checkpoint import FeatureCheckpoint
                ck = FeatureCheckpoint(_active, self.cfg, ex.feature_dim, enabled=True)
                loaded = ck.load(paths)
                if loaded is None:
                    ck.reset()
                else:
                    sem = ck.verify_semantic(
                        loaded, ex, getattr(self, "_prep_cache", None),
                        sample=int(getattr(self.cfg, "feature_checkpoint_sample", 64) or 64))
                    strict = bool(getattr(self.cfg, "feature_checkpoint_strict", False))
                    if (not sem.get("ok", False)) or (strict and int(sem.get("checked", 0)) <= 0):
                        LOGGER.warning("断点特征检查点语义校验失败，拒绝使用：%r", sem)
                        ck.reset()
                        self._feature_cache = {}
                    else:
                        self._feature_cache = {p: (e.feature, e.rec()) for p, e in loaded.items()}
                        LOGGER.info("断点特征检查点可用：%d 条（语义抽样 %d 条，cos_min=%s）",
                                    len(loaded), sem.get("checked", 0), sem.get("cos_min"))
                self._checkpoint = ck
            except Exception as e:                        # noqa: BLE001
                LOGGER.warning("断点特征检查点不可用：%r", e)
                self._checkpoint = None
        _cache = getattr(self, "_prep_cache", None)
        ex.capture_prep = bool(_cache is not None and hasattr(_cache, "put_async"))
        _cd = getattr(_cache, "dtype", "fp16") if _cache is not None else "fp16"
        ex.capture_dtype = "fp16" if _cd == "fp16" else "fp32"
        # 内容去重预过滤：同内容文件只处理第一张（其余跳过解码+指纹+预处理；
        # 与“照常处理后被 add_results 按 md5 丢弃”结果等价，索引内容不变）
        if self.cfg.dedup and getattr(self.cfg, "dedup_prefilter", True):
            _seen, _seen_lock = set(), threading.Lock()
        else:
            _seen, _seen_lock = None, None
        prep = self._make_fused_prep(ex, frame_sink, seen=_seen,
                                     seen_lock=_seen_lock)

        def on_batch(ok_paths, tensors, payloads):
            from . import png_fast as _pf
            _prof = _pf.prof_is_enabled()
            tr = getattr(self, "_trace", None)
            t_f0 = time.perf_counter() if tr is not None else 0.0
            wait = (t_f0 - getattr(self, "_trace_last_end", t_f0)) if tr is not None else 0.0
            with self.coarse.append_transaction():
                # 去重后仅对新增图前向；任何失败均撤回本批粗筛追加。
                _tcc0 = _pf.prof_now() if _prof else 0
                accepted = self.coarse.add_results(ok_paths, payloads)
                if _prof:
                    _pf.prof_record(_pf.ST_COARSE_COMMIT, _pf.prof_now() - _tcc0,
                                    len(ok_paths), 0)
                keep = [i for i, a in enumerate(accepted) if a]
                if not keep:
                    return [], None
                sub_ok = [ok_paths[i] for i in keep]
                sub_ts = [tensors[i] for i in keep]
                sub_pl = [payloads[i] for i in keep]
                feat_idx = [i for i, t in enumerate(sub_ts)
                            if isinstance(t, np.ndarray) and t.ndim == 1]
                raw_idx = [i for i, t in enumerate(sub_ts)
                           if isinstance(t, np.ndarray) and t.ndim >= 2]
                used_idx = set(feat_idx) | set(raw_idx)
                pre_idx = [i for i in range(len(sub_ts))
                           if i not in used_idx]
                parts = []
                if feat_idx:
                    fv = np.stack([np.asarray(sub_ts[i], dtype=np.float32) for i in feat_idx])
                    parts.append((feat_idx, fv))
                if raw_idx:
                    raw_ts = [sub_ts[i] for i in raw_idx]
                    fr = ex.forward_rgb(raw_ts)  # 批量 GPU 预处理 + 一次前向
                    del raw_ts
                    for i in raw_idx:
                        sub_ts[i] = None
                    if fr is None or len(fr) != len(raw_idx):
                        raise RuntimeError("融合精排返回空结果或行数不匹配")
                    parts.append((raw_idx, np.asarray(fr, dtype=np.float32)))
                    if tr is not None:
                        lt = getattr(ex, "last_times", (0.0, 0.0, 0.0))
                        tr.append(("batch", t_f0, lt[0], lt[-1], len(raw_idx)))
                    cache = getattr(self, "_prep_cache", None)
                    prep_cpu = getattr(ex, "last_prepared_cpu", None)
                    if (cache is not None and hasattr(cache, "put_async")
                            and prep_cpu is not None and len(prep_cpu) == len(raw_idx)):
                        for j, i in enumerate(raw_idx):
                            cache.put_async(sub_ok[i], prep_cpu[j], sub_pl[i])
                if pre_idx:
                    fp_ = ex._forward([sub_ts[i] for i in pre_idx])  # noqa: SLF001
                    if fp_ is None or len(fp_) != len(pre_idx):
                        raise RuntimeError("融合精排返回空结果或行数不匹配")
                    parts.append((pre_idx, np.asarray(fp_, dtype=np.float32)))
                if not parts:
                    return [], None
                dim = parts[0][1].shape[1]
                for _idxs, arr in parts:
                    if arr.ndim != 2 or arr.shape[1] != dim:
                        raise RuntimeError(
                            f"融合精排特征维度不一致：{arr.shape} vs dim={dim}")
                rows = np.empty((len(sub_ts), dim), dtype=np.float32)
                for idxs, arr in parts:
                    rows[idxs] = arr
                rows = rows.astype(np.float32)
                norms = np.linalg.norm(rows, axis=1, keepdims=True)
                norms[norms < 1e-8] = 1.0
                rows /= norms
                ck = getattr(self, "_checkpoint", None)
                if ck is not None:
                    try:
                        ck.append(sub_ok, rows, sub_pl)
                    except Exception as e:                # noqa: BLE001
                        LOGGER.warning("断点特征检查点追加失败：%r", e)
                if tr is not None:
                    tr.append(("fwd", t_f0, time.perf_counter() - t_f0, wait,
                               len(sub_ok)))
                return sub_ok, rows

        return ex.stream_decode(paths, prep=prep, progress=progress,
                                on_batch=on_batch)

    def _make_fused_prep(self, ex, frame_sink=None, seen=None,
                         seen_lock=None):
        """
        融合解码工作项：一次读盘 + 一次解码，产出 ResNet 张量与粗筛特征。
        返回 prep(path) -> (tensor|None, CoarseRecord|None)。
        """
        import cv2
        import hashlib

        from PIL import Image

        from .coarse import CoarseRecord, extract_binary_features
        from .fine import (_PRE_DOWNSCALE_PX, _PRE_DOWNSCALE_SIDE,
                           _center_quad_sample)
        from .io_utils import decode_rgb, read_bytes

        cfg = self.cfg
        # 预处理缓存（L2 内存 + L3 磁盘）：命中即跳过
        # “读原图(数 MB) + md5 + 解码(18~600ms) + 粗筛特征 + PIL 预处理”，
        # 只需 ~1.5ms 重建张量，且与全新建库**逐位一致**（PNG 无损）。
        cache = getattr(self, "_prep_cache", None)
        torch_cache = bool(cache is not None and hasattr(cache, "put_async"))

        def prep(path):
            from . import png_fast as _pf
            prof = _pf.prof_is_enabled()
            t_wt0 = _pf.prof_now() if prof else 0
            tr = getattr(self, "_trace", None)
            t_start = time.perf_counter() if tr is not None else 0.0
            fc = getattr(self, "_feature_cache", None)
            if fc:
                item = fc.get(path)
                if item is not None:
                    feat, rec = item
                    if rec is not None and rec.md5 and seen is not None:
                        with seen_lock:
                            if rec.md5 in seen:
                                if prof:
                                    _pf.route_bump("dedup_prefilter_skipped")
                                    _pf.prof_record(_pf.ST_WORKER_TOTAL, _pf.prof_now() - t_wt0, 0, 0)
                                return None, None
                            seen.add(rec.md5)
                    if prof:
                        _pf.prof_record(_pf.ST_WORKER_TOTAL, _pf.prof_now() - t_wt0, 0, 0)
                    return np.asarray(feat, dtype=np.float32), rec
            if cache is not None:
                hit = cache.get(path)
                if hit is not None:
                    _t, _rec = hit if isinstance(hit, tuple) else (hit, None)
                    if (_rec is not None and seen is not None and _rec.md5):
                        with seen_lock:
                            if _rec.md5 in seen:
                                if prof:
                                    _pf.route_bump("dedup_prefilter_skipped")
                                    _pf.prof_record(_pf.ST_WORKER_TOTAL, _pf.prof_now() - t_wt0, 0, 0)
                                return None, None
                            seen.add(_rec.md5)
                    if prof:
                        _pf.prof_record(_pf.ST_WORKER_TOTAL, _pf.prof_now() - t_wt0, 0, 0)
                    return hit
            data = read_bytes(path)
            if data is None:
                if prof:
                    _pf.route_bump("decode_failed")
                    _pf.prof_record(_pf.ST_WORKER_TOTAL, _pf.prof_now() - t_wt0, 0, 0)
                return None, None
            data_len = len(data)
            try:
                # 内容去重预过滤：整文件 md5 提前算（本来也要算，只是挪到解码前），
                # 同内容文件已成功入库过就直接返回，省掉解码+指纹+预处理整段。
                if cfg.dedup:
                    t_m0 = _pf.prof_now() if prof else 0
                    md5 = hashlib.md5(data).hexdigest()
                    if prof:
                        _pf.prof_record(_pf.ST_MD5, _pf.prof_now() - t_m0, data_len, 0)
                else:
                    md5 = ""
                if seen is not None and md5:
                    with seen_lock:
                        if md5 in seen:
                            if prof:
                                _pf.route_bump("dedup_prefilter_skipped")
                                _pf.prof_record(_pf.ST_WORKER_TOTAL, _pf.prof_now() - t_wt0, data_len, 0)
                            return None, None
                rgb = decode_rgb(data)
                del data
                t_dec = time.perf_counter() if tr is not None else 0.0
                if rgb is None:
                    if prof:
                        _pf.route_bump("decode_failed")
                        _pf.prof_record(_pf.ST_WORKER_TOTAL, _pf.prof_now() - t_wt0, data_len, 0)
                    return None, None
                # A2：先统一降采样到 ≤2048 边长（重型图）再做后续所有处理，
                # 避免对全尺寸像素分别做灰度转换/二值化/Resize：
                #   大 PNG 130MP 一次 resize 后，gray/指纹/quad/tensor 全部
                #   在 ~2048 空间进行（粗筛指纹与 ResNet 224 中心窗语义不变）
                if rgb.shape[0] * rgb.shape[1] > _PRE_DOWNSCALE_PX:
                    t_pd0 = _pf.prof_now() if prof else 0
                    in_nb = rgb.nbytes
                    scale = _PRE_DOWNSCALE_SIDE / max(rgb.shape[:2])
                    rgb = cv2.resize(
                        rgb, (max(1, int(rgb.shape[1] * scale)),
                              max(1, int(rgb.shape[0] * scale))),
                        interpolation=cv2.INTER_AREA)
                    if prof:
                        _pf.prof_record(_pf.ST_PRE_DOWNSCALE, _pf.prof_now() - t_pd0,
                                        in_nb, rgb.nbytes)
                t_cv0 = _pf.prof_now() if prof else 0
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                if prof:
                    _pf.prof_record(_pf.ST_CVTCOLOR, _pf.prof_now() - t_cv0,
                                    rgb.nbytes, gray.nbytes)
                binary, hu, fp = extract_binary_features(gray, cfg)
                t_crs = time.perf_counter() if tr is not None else 0.0
                if frame_sink is not None:
                    try:
                        frame_sink(path, binary, "coarse")
                    except Exception:  # noqa: BLE001 —— 可视化失败不影响任务
                        pass
                try:
                    batch_prep = (getattr(cfg, "prep", "cpu") == "torch"
                                  and int(getattr(cfg, "prep_batch", 0)) > 0)
                    if batch_prep:
                        tensor = rgb          # 交给 on_batch 在 GPU 上批量预处理
                    else:
                        if frame_sink is not None:
                            quad = _center_quad_sample(rgb)
                            try:
                                frame_sink(path, quad, "fine")
                            except Exception:  # noqa: BLE001
                                pass
                        tensor = ex.prep(rgb)
                except Exception:  # noqa: BLE001 —— 前向预处理失败仅丢该图
                    tensor = None
                t_end = time.perf_counter() if tr is not None else 0.0
                if tr is not None:
                    tr.append((threading.get_ident(), t_start,
                               t_dec - t_start, t_crs - t_dec, t_end - t_crs))
                    self._trace_last_end = t_end
                if tensor is None:
                    if prof:
                        _pf.prof_record(_pf.ST_WORKER_TOTAL, _pf.prof_now() - t_wt0, data_len, 0)
                    return None, None
                rec = CoarseRecord(path=path, md5=md5, hu=hu, fp=fp)
                if seen is not None and md5:
                    with seen_lock:
                        seen.add(md5)        # 成功产出后才登记，失败不污染
                if cache is not None and not torch_cache:
                    cache.put(path, tensor, rec, ex._mean, ex._std)
                elif torch_cache and not isinstance(tensor, np.ndarray):
                    # 逐张 torch 预处理路径：张量已是 [3,224,224]，直接入队
                    cache.put_async(path, tensor, rec)
                if prof:
                    _pf.prof_record(_pf.ST_WORKER_TOTAL, _pf.prof_now() - t_wt0, data_len, 0)
                return tensor, rec
            except Exception as e:  # noqa: BLE001 —— 单张失败不影响整体
                if prof:
                    _pf.route_bump("decode_failed")
                    _pf.prof_record(_pf.ST_WORKER_TOTAL, _pf.prof_now() - t_wt0, data_len, 0)
                LOGGER.debug("融合解码失败 %s: %r", path, e)
                return None, None

        return prep

    def build_fine(self, prefix: str, limit: Optional[int] = None,
                   progress=None, frame_sink=None) -> int:
        """对已存在的粗筛索引补建/重建精排全库索引。
        progress / frame_sink 语义同 build（本操作只含 phase="fine"）。"""
        self.open(prefix)
        subset = self.coarse.paths
        if limit is not None:
            subset = subset[:limit]
        ok, feats = self._extract_fine(subset, progress=self._fine_cb(progress),
                                       frame_sink=_wrap_frame(frame_sink,
                                                              "fine"))
        if len(ok) != len(subset):
            raise RuntimeError(f"精排只成功 {len(ok)}/{len(subset)} 张，中止写入")
        if limit is not None:
            # 只允许在“全量重建”语义下使用 limit（写回仍按全库顺序，只重建子集需谨慎）
            raise RuntimeError("build-fine 暂不支持 --limit（会破坏顺序一致性）")
        # 释放旧 fine 的 mmap（Windows 下被映射的 .npy 无法被替换）
        LOGGER.info("精排特征提取完成：%d 张", len(ok))
        _phase(progress, len(ok), len(ok), "save")
        self.release_fine()
        IndexFiles(prefix).save_fine(self.coarse.paths, feats,
                                     sidecar=self._storage == "sidecar")
        self._keep_fine(feats)
        meta = self.meta
        meta["fine"] = {"exists": True, "feature_dim": feats.shape[1]}
        meta["storage"] = self._storage
        IndexFiles(prefix).save_meta(meta)
        _phase(progress, len(ok), len(ok), "done")
        LOGGER.info("精排索引已保存：%d 张 × %d 维 -> %s",
                    feats.shape[0], feats.shape[1],
                    IndexFiles(prefix).fine_path)
        return feats.shape[0]

    # ------------------------------------------------------------------
    # 内部：进度回调包装 / 精排抽取
    # ------------------------------------------------------------------
    @staticmethod
    def _coarse_cb(progress):
        """把外部进度回调绑上 coarse 阶段标记（None -> None）。"""
        if progress is None:
            return None
        return lambda done, total: progress(done, total, "coarse")

    @staticmethod
    def _fine_cb(progress):
        if progress is None:
            return None
        return lambda done, total: progress(done, total, "fine")

    def _extract_fine(self, paths: List[str],
                      progress=None, frame_sink=None) -> Tuple[List[str], np.ndarray]:
        """抽取 ResNet 特征，返回 (成功的路径列表, 归一化特征矩阵)。"""
        extractor = self._get_extractor()
        return extractor.extract_batch(paths, progress=progress,
                                       frame_sink=frame_sink)

    def _keep_fine(self, feats: np.ndarray) -> None:
        self._fine_feats = feats
        self._fine_npz = None

    def release_fine(self) -> None:
        """解除精排特征的 mmap 引用（含 LSH 表缓存里的引用）。

        Windows 下被映射的 .npy 无法被替换/删除，落盘前必须调用；
        粗筛侧由 CoarseIndex.detach_memmaps() 负责。"""
        self._fine_feats = None
        self._fine_npz = None
        cache = getattr(self, "_lsh_cache", None)
        if cache:
            cache.clear()

    def _save_all(self, files: IndexFiles, has_fine: bool,
                  feature_dim: Optional[int] = None) -> None:
        st = self.coarse.export_state()
        side = self._storage == "sidecar"
        files.save_coarse(st["paths"], st["md5s"], st["hu"], st["fp"],
                          st["hu_mean"], st["hu_std"], boxes=st.get("boxes"),
                          sidecar=side)
        db_root = getattr(self, "_active_db_root", "") or _resolve_db_root(
            files.prefix, paths=st["paths"])
        meta = meta_of(self.cfg, self.coarse.size,
                       db_root, has_fine, feature_dim,
                       storage=self._storage)
        files.save_meta(meta)
        fine_txt = (f"，精排 {human_bytes(files.fine_size())}"
                    if has_fine and files.fine_exists() else "")
        LOGGER.info("索引落盘 %s.*（粗筛 %s%s）", files.prefix,
                    human_bytes(files.coarse_size() or 0), fine_txt)
        from .io_utils import stderr_noise_stats
        _st = stderr_noise_stats()
        if _st.get("suppressed"):
            LOGGER.info("已屏蔽 %d 条 libpng/iCCP stderr 噪音（不影响解码结果）",
                        _st["suppressed"])

    # ==================================================================
    # 打开索引
    # ==================================================================
    def open(self, prefix: str) -> None:
        files = IndexFiles(prefix)
        if not files.meta_exists():
            raise FileNotFoundError(f"索引 {prefix}.* 不存在，请先 build")
        self.prefix = prefix
        self.meta = files.load_meta()
        self._check_cfg_compat(self.meta.get("cfg", {}))
        # 存储格式以索引自身标记为准（旧 npz 索引照常可读）
        self._storage = files.storage_of(self.meta)

        st = files.load_coarse(sidecar=self._storage == "sidecar")
        n_paths = len(st["paths"])
        if (st["hu"] is not None and st["hu"].shape[0] != n_paths) or \
                (st["fp"] is not None and st["fp"].shape[0] != n_paths):
            raise RuntimeError(
                "粗筛索引文件损坏或来自旧版本（路径与特征行数不一致）；"
                "请重新 build")
        self.coarse.load_state(st["paths"], st["md5s"], st["hu"], st["fp"],
                               st["hu_mean"], st["hu_std"],
                               boxes=st.get("boxes"))
        self._fine_feats = None
        self._fine_npz = None
        if files.fine_exists(sidecar=self._storage == "sidecar"):
            fine = files.load_fine(mmap=True,
                                   sidecar=self._storage == "sidecar")
            feats = fine["features"]
            fine_paths = list(fine["paths"])
            if fine_paths != self.coarse.paths:
                raise RuntimeError(
                    "粗筛与精排索引路径不一致（历史损坏/被手动改动？），"
                    "请执行 build-fine 重建精排索引")
            if fine_paths and feats.shape[0] == 0:
                raise RuntimeError("精排索引为空文件，请执行 build-fine 重建")
            self._fine_feats = feats
        if self._fine_feats is not None and bool(getattr(self.cfg, "fine_whiten", False)):
            self._enable_whiten(prefix, self._fine_feats)
        LOGGER.info("索引已加载：%d 张 <- %s.*（存储 %s%s）",
                    self.coarse.size, prefix, self._storage,
                    "，精排白化已启用" if self._whiten is not None else "")

    def _enable_whiten(self, prefix: str, raw_feats) -> None:
        """按需加载白化侧车；缺失时保持原始特征（行为不变）。

        侧车 = <prefix>.whiten.npz（mu + W）+ <prefix>.fine_white.npy（已白化特征）。
        为避免"半套侧车"导致查询与库特征不在同一空间，两个文件必须同时存在、
        且白化特征行数与原特征一致；否则整体回退。
        """
        self._whiten = None
        if not whiten.exists(prefix):
            LOGGER.warning(
                "已请求精排白化（fine_whiten=True），但缺少侧车 %s / %s；"
                "本次使用原始特征。生成命令：python main.py whiten --prefix %s",
                whiten.transform_path(prefix), whiten.whitened_path(prefix), prefix)
            return
        loaded = whiten.load(prefix)
        if loaded is None:
            LOGGER.warning("白化侧车读取失败，回退原始特征：%s",
                           whiten.transform_path(prefix))
            return
        try:
            wfeats = np.load(whiten.whitened_path(prefix), mmap_mode="r")
        except Exception as exc:                       # noqa: BLE001
            LOGGER.warning("白化特征读取失败（%s），回退原始特征", exc)
            return
        if wfeats.shape[0] != raw_feats.shape[0]:
            LOGGER.warning("白化特征行数(%d)与原精排索引(%d)不一致，回退原始特征",
                           wfeats.shape[0], raw_feats.shape[0])
            return
        self._fine_feats = wfeats
        self._whiten = (loaded["mu"], loaded["w"], loaded["meta"])
        LOGGER.info("精排白化已启用：%s（%s）",
                    loaded["meta"].get("mode", "?"),
                    f"{loaded['meta'].get('dims_in', '?')}→"
                    f"{loaded['meta'].get('dims_out', '?')} 维")

    def _check_cfg_compat(self, stored: dict) -> None:
        """
        与索引“几何/语义”强相关的参数必须和建库时一致，否则直接拒绝打开；
        融合权重等只影响查询排序的可调项允许不同（仅提示）。
        """
        fatal_keys = ("coarse_size", "coarse_blur", "use_hu", "use_fp",
                      "invert_binary", "binarize_norm", "png_decoder", "prep")
        soft_keys = ("hu_weight", "fp_weight")
        problems = []
        # 旧索引（binarize_norm 引入前）没有该键：按 "none" 处理，避免"缺键即不校验"
        # 导致用 eq 打开旧索引、静默得到错位的粗筛距离。
        stored = dict(stored or {})
        stored.setdefault("binarize_norm", "none")
        stored.setdefault("prep", "cpu")
        for k in fatal_keys:
            if k in stored and getattr(self.cfg, k, None) != stored[k]:
                problems.append(f"{k}: 索引={stored[k]} 当前={getattr(self.cfg, k, None)}")
        if problems:
            raise RuntimeError(
                "当前参数与建库参数不一致，距离语义会错乱，拒绝打开："
                + "；".join(problems)
                + "。请改用与 build 时一致的参数，或重新 build")
        for k in soft_keys:
            if k in stored and getattr(self.cfg, k, None) != stored[k]:
                LOGGER.info("融合权重与建库时不同（%s：索引=%s 当前=%s），"
                            "仅影响本次排序权重", k, stored[k],
                            getattr(self.cfg, k, None))
        # 精排索引存在时，模型必须一致，否则查询特征维度与库特征对不上
        if (self.meta.get("cfg", {}).get("model")
                and self.meta.get("fine", {}).get("exists")):
            stored_model = self.meta["cfg"]["model"]
            if stored_model != self.cfg.model:
                raise RuntimeError(
                    f"精排索引由 {stored_model} 构建，当前模型为 {self.cfg.model}；"
                    "请加 --model " + stored_model + " 或执行 build-fine 重建")

    # ==================================================================
    # 两级检索
    # ==================================================================
    def search(self, q_path: str, coarse_k: Optional[int] = None,
               top_k: Optional[int] = None) -> Outcome:
        if self.prefix is None or self.coarse.size == 0:
            raise RuntimeError("引擎未打开有效索引，请先 open(prefix)")
        coarse_k = coarse_k or self.cfg.coarse_k
        top_k = top_k or self.cfg.top_k
        if coarse_k < top_k:
            raise ValueError(f"coarse_k({coarse_k}) 必须 >= top_k({top_k})")

        t_all = time.time()
        times: dict = {}
        out = Outcome(query=q_path, db_size=self.coarse.size)
        q_abs = os.path.normcase(os.path.abspath(q_path))

        # ---- 阶段 1：二值法粗筛 ------------------------------------
        t0 = time.time()
        cand = self.coarse.coarse_search(q_path, coarse_k)
        times["粗筛(特征+扫描)"] = time.time() - t0

        # 若查询图就在库中，其自身必然是第 0 位候选：记录并剔除
        if cand:
            first_path = os.path.normcase(os.path.abspath(cand[0][1]))
            if self.cfg.exclude_self and first_path == q_abs:
                out.self_excluded = True
                cand = cand[1:]
        out.coarse_kept = len(cand)
        if not cand:
            LOGGER.warning("粗筛无候选，检查查询图与库内容差异")
            out.times = {"total": time.time() - t_all}
            return out

        # ---- 阶段 2：ResNet 精排 ------------------------------------
        if self._fine_feats is not None:
            t0 = time.time()
            idxs = np.asarray([c[0] for c in cand], dtype=np.int64)
            rows = np.asarray(self._fine_feats[idxs], dtype=np.float32)
            q = self._query_fine(q_path)
            if q is None:
                out.coarse_only = True
            else:
                qn = q / max(float(np.linalg.norm(q)), 1e-8)
                if self._whiten is not None:
                    # 库侧特征已白化（侧车），只需归一化；查询侧需先白化再归一化
                    mu, w, _meta = self._whiten
                    qn = whiten.l2norm_rows(
                        whiten.apply(qn[None, :], mu, w)[0])
                    rows = whiten.l2norm_rows(rows)
                scores = rows @ qn
                order = np.argsort(scores, kind="stable")[::-1][:top_k]
                for rank, pos in enumerate(order, 1):
                    c = cand[int(pos)]
                    out.hits.append(Hit(rank=rank, path=c[1],
                                        fine_score=float(scores[int(pos)]),
                                        coarse_score=c[2], d_hu=c[3], d_fp=c[4]))
                times["精排(查询特征+打分)"] = time.time() - t0
        else:
            out.coarse_only = True

        # ---- 兜底：无精排时按粗筛分返回 ------------------------------
        if out.coarse_only:
            LOGGER.info("本次未做 ResNet 精排（无全库精排索引），按粗筛分排序返回")
            for rank, c in enumerate(cand[:top_k], 1):
                out.hits.append(Hit(rank=rank, path=c[1],
                                    fine_score=float("nan"),
                                    coarse_score=c[2], d_hu=c[3], d_fp=c[4]))
        times["total"] = time.time() - t_all
        out.times = times
        return out

    def _query_fine(self, q_path: str) -> Optional[np.ndarray]:
        """查询图的 ResNet 特征（L2 归一化一维向量，走单张同步快捷路径）。"""
        feat = self._get_extractor().extract_one(q_path)
        if feat is None:
            LOGGER.error("查询图精排特征提取失败: %s", q_path)
            return None
        return feat

    def _get_extractor(self) -> ResNetExtractor:
        if self._extractor is None:
            try:
                from .openvino_backend import create_extractor
                self._extractor = create_extractor(self.cfg)
            except Exception as e:  # noqa: BLE001
                hint = ""
                if self.cfg.device == "cuda":
                    hint = ("（设备被设为 cuda 但当前环境无法使用；"
                            "可把设备改为 auto/cpu 后重试，"
                            "或安装 CUDA 版 torch）")
                elif "No module named 'torch" in repr(e):
                    hint = "（请先安装 torch 与 torchvision）"
                raise RuntimeError(
                    f"加载 ResNet 失败{hint}: {e!r}") from e
        return self._extractor

    # ==================================================================
    # 统计
    # ==================================================================
    def stats(self) -> dict:
        if self.prefix is None:
            raise RuntimeError("未打开索引")
        st = self.coarse.export_state()
        files = IndexFiles(self.prefix)
        return {
            "prefix": self.prefix,
            "n": self.coarse.size,
            "dedup": self.cfg.dedup,
            "features": {
                "hu": bool(self.cfg.use_hu),
                "fingerprint": bool(self.cfg.use_fp),
                "fp_bytes_per_image": self.coarse.n_bytes,
            },
            "fine": {
                "exists": self._fine_feats is not None,
                "rows": self._fine_feats.shape[0] if self._fine_feats is not None else 0,
                "dim": self._fine_feats.shape[1] if self._fine_feats is not None else 0,
            },
            "files": {
                "meta": files.meta_path,
                "coarse_size": human_bytes(files.coarse_size() or 0),
                "fine_size": (human_bytes(files.fine_size())
                              if files.fine_exists() else "-"),
            },
        }
