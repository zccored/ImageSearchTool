# -*- coding: utf-8 -*-
"""瓦片建库的多进程后端：worker 解码+切块+粗筛，父进程统一 GPU 前向并落盘。

仅当 `cfg.tile_backend` 解析为 processes 且 `cfg.prep == "torch"` 时启用；
任何启动/通信失败由调用方回退到线程后端。
"""

from __future__ import annotations

import gc
import math
import multiprocessing as mp
import os
import sys
import time
from multiprocessing import shared_memory

import numpy as np
import torch

from .coarse import CoarseRecord
from .io_utils import LOGGER
from .tile_index import _save_tiles
from . import tile_mp_worker as W

_SLOT_BATCH = 64


def _spawn_safe() -> bool:
    """防止 Windows spawn 模式下无 __main__ 守卫的顶层脚本递归拉起子进程风暴。"""
    if mp.current_process().name != "MainProcess":
        return False
    if os.name != "nt":
        return True
    main_mod = sys.modules.get("__main__")
    main_file = getattr(main_mod, "__file__", None)
    if not main_file:
        # python -c / REPL 交互模式在 Windows 下无法安全 spawn 模块入口
        return False
    try:
        with open(main_file, "r", encoding="utf-8", errors="ignore") as fh:
            src = fh.read()
        return "__main__" in src
    except OSError:
        return False


def resolve_tile_backend(cfg, frame_sink=None) -> str:
    """auto/threads/processes -> threads|processes（保守判定，失败由调用方兜底）。"""
    mode = str(getattr(cfg, "tile_backend", "auto") or "auto").lower()
    if frame_sink is not None:              # 可视化帧只能在线程内产生
        return "threads"
    if mode == "threads":
        return "threads"
    if str(getattr(cfg, "prep", "cpu")) != "torch":
        return "threads"                    # 非 GPU 预处理路径语义不同
    backend = str(getattr(cfg, "backend", "auto") or "auto").strip().lower()
    if backend not in ("auto", "torch", "pytorch"):
        return "threads"                    # OpenVINO 等非 torch CUDA 后端强制走线程
    dev_cfg = str(getattr(cfg, "device", "auto") or "auto").strip().lower()
    if dev_cfg != "auto" and not dev_cfg.startswith("cuda"):
        return "threads"
    if not _spawn_safe():
        return "threads"
    try:
        import torch
        cuda = bool(torch.cuda.is_available())
    except Exception:                       # noqa: BLE001
        cuda = False
    if not cuda:
        return "threads"
    if mode == "processes":
        return "processes"
    if getattr(sys, "frozen", False):
        # 打包版默认仍走线程；等 freeze_support 全链路验证后再放开 auto
        return "threads"
    cpu = os.cpu_count() or 4
    return "processes" if cpu >= 8 else "threads"


def _resolve_workers(cfg) -> int:
    n = int(getattr(cfg, "tile_mp_workers", 0) or 0)
    if n > 0:
        return max(1, n)
    return max(4, min(12, (os.cpu_count() or 8) // 2))


def build_tiles_mp(engine, prefix: str, paths, *, progress=None,
                   tile: int, overlap: float, min_side: int,
                   pre_max: int) -> int:
    """多进程收集 + 父进程 GPU 前向 + 复用 `_save_tiles` 落盘。返回新增块数。"""
    cfg = engine.cfg
    ex = engine._get_extractor()
    ex_dev = str(getattr(ex, "device", "") or "")
    if not ex_dev.startswith("cuda"):
        raise RuntimeError(
            f"多进程瓦片后端仅支持 CUDA 提取器，当前 device={ex_dev!r}"
        )
    dev = torch.device(ex_dev)
    n = len(paths)
    old_n = engine.coarse.size
    workers = _resolve_workers(cfg)
    slots = max(64, workers * 8)
    side = max(int(tile + math.ceil(tile * float(overlap)) + 2), int(min_side))
    slot_bytes = side * side * 3

    ctx = mp.get_context("spawn")
    job_q = ctx.Queue()
    msg_q = ctx.Queue()
    slot_q = ctx.Queue()
    for i in range(slots):
        slot_q.put(i)
    shm = shared_memory.SharedMemory(create=True, size=slots * slot_bytes)
    shm_view = shm.buf          # 单例 memoryview：close 前显式 release

    procs = []
    t0 = time.time()
    try:
        for _ in range(workers):
            p = ctx.Process(target=W.run,
                            args=(job_q, msg_q, slot_q, shm.name, slot_bytes,
                                  cfg, tile, overlap, min_side, pre_max))
            p.start()
            procs.append(p)
        for i, path in enumerate(paths):
            job_q.put((i, path))

        pending = []        # [(img, ti, rec, gpu_uint8)]
        row_map = {}        # {(img, ti): feat}，重试覆盖避免重复行
        rec_map = {}
        done_imgs = 0
        tiles = 0
        errors = 0
        retries = {}

        def _purge_image(bad_i: int):
            if pending:
                pending[:] = [p for p in pending if p[0] != bad_i]
            for k in [k for k in rec_map if k[0] == bad_i]:
                del rec_map[k]
            for k in [k for k in row_map if k[0] == bad_i]:
                del row_map[k]

        def flush():
            if not pending:
                return
            ts = [p[3] for p in pending]
            feats = ex.forward_gpu(ts)
            if feats is None or len(feats) != len(pending):
                got_n = 0 if feats is None else len(feats)
                raise RuntimeError(
                    f"多进程瓦片 GPU 前向失败或行数不匹配"
                    f"（期望 {len(pending)}，实际 {got_n}）"
                )
            for (img, ti, _rec, _gpu), row in zip(pending, feats):
                vec = np.array(row, dtype=np.float32, copy=True)
                nn = float(np.linalg.norm(vec))
                if nn > 1e-8:
                    vec /= nn
                row_map[(img, ti)] = vec
            pending.clear()
            del ts

        while done_imgs < n:
            try:
                msg = msg_q.get(timeout=300)
            except Exception as e:                       # noqa: BLE001
                raise RuntimeError(f"多进程瓦片解码超时：{e!r}") from e
            if msg[0] == "img_done":
                done_imgs += 1
                if progress:
                    try:
                        progress(done_imgs, n)
                    except Exception:                    # noqa: BLE001
                        pass
                continue
            if msg[0] == "err":
                _kind, bad_idx, bad_path, err = msg
                _purge_image(bad_idx)
                if retries.get(bad_idx, 0) < 1:
                    retries[bad_idx] = 1
                    job_q.put((bad_idx, bad_path))
                    LOGGER.debug("瓦片多进程重试 %s: %s", bad_path, err)
                else:
                    errors += 1
                    done_imgs += 1                 # 放弃该图，避免永久等待
                    LOGGER.warning("瓦片多进程解码失败（已重试）%s: %s", bad_path, err)
                continue
            img_idx, ti, path, box, md5, hu, fp, slot, shape, nbytes = msg
            view = np.frombuffer(shm_view, dtype=np.uint8, count=nbytes,
                                 offset=slot * slot_bytes).reshape(shape)
            gpu_t = torch.from_numpy(view).to(dev, non_blocking=False)
            slot_q.put(slot)                 # 已入 GPU，立即还槽（不再父进程拷贝）
            del view
            rec = CoarseRecord(path=path, md5=md5, hu=hu, fp=fp, box=box)
            rec_map[(img_idx, ti)] = rec
            pending.append((img_idx, ti, rec, gpu_t))
            tiles += 1
            if len(pending) >= _SLOT_BATCH:
                flush()

        flush()
    finally:
        try:
            pending.clear()          # 释放共享内存视图后再 close
        except NameError:
            pass
        for _ in procs:
            try:
                job_q.put(None)
            except Exception:                            # noqa: BLE001
                pass
        for p in procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
        try:
            import torch as _torch
            if _torch.cuda.is_available():
                _torch.cuda.synchronize()
        except Exception:                                # noqa: BLE001
            pass
        gc.collect()
        try:
            shm_view.release()       # 先释放唯一 memoryview，否则 mmap.close 报 BufferError
        except Exception:                                # noqa: BLE001
            pass
        gc.collect()
        try:
            shm.close()
            shm.unlink()
        except Exception as e:                           # noqa: BLE001
            LOGGER.debug("共享内存清理告警: %r", e)

    order = sorted(row_map.keys())
    feats = np.stack([row_map[k] for k in order]) if order else np.empty((0, 512))
    recs = [rec_map[k] for k in order]
    with engine.coarse.append_transaction():
        accepted = engine.coarse.add_results([r.path for r in recs], recs)
    keep = [i for i, ok in enumerate(accepted) if ok]
    all_ok = [recs[i].path for i in keep]
    all_feats = [feats[keep]] if keep else []
    added = _save_tiles(engine, prefix, old_n, all_ok, all_feats,
                        tile, overlap, min_side, pre_max, progress)
    LOGGER.info("瓦片多进程：%d 进程 %d 槽，%d 块（错误 %d），%.1f 块/s",
                workers, slots, tiles, errors, tiles / max(time.time() - t0, 1e-6))
    return added
