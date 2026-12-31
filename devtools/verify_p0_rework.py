# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# ImageSearchTool · 图库检索管理器 — 验证：P0-1~P0-6 修复、归一化契约签名闭环与瓦片故障注入回归
# Copyright (C) 2026 zccored
#
# 本程序是自由软件：你可以再发布和/或修改它，但必须遵守 GNU Affero 通用公共
# 许可证 v3.0（AGPL-3.0-only）的条款；本程序不提供任何担保。完整条款见根目录 LICENSE。
# This program is free software under the GNU Affero General Public License
# v3.0 (AGPL-3.0-only), WITHOUT ANY WARRANTY. See the LICENSE file for terms.
# ---------------------------------------------------------------------------

"""
P0-1 ~ P0-6 + OOM 字节预算防崩专项回归测试脚本（对应 2026-12-31 阶段一白名单保留项）：
  * OOM-A：stream_decode 字节预算拆批、在途上限背压、单张超 total_cap 时 nxt==start 防死锁及保序输出；
  * P0-1：_fused_ingest 混合批次（checkpoint 命中 + raw RGB + pre 张量）无覆盖污染、维度不符抛错；
  * P0-2：ResNetExtractor.extract_batch 复用 _forward（CUDA norm_on_gpu vs CPU 余弦 ≥ 0.9999）；
  * P0-3（3a + 3b + 签名/瓦片闭环）：
      - 3a：OpenVINOExtractor.extract_one 单次解码断言、forward_rgb 安全运行；
      - 3b：prep="torch" 下 CUDA / CPU / CUDA(norm_on_gpu=False) / OpenVINO 四路余弦 ≥ 0.9999；
      - 签名闭环：FeatureCheckpoint 含 norm_on_gpu + norm_contract，旧无契约 manifest 严格拒绝；
      - 缓存闭环：TorchPrepCache v3 签名命中 + 旧 v2 缓存文件显式失效（misses 增加且返回 None）；
      - 瓦片闭环：有 CUDA 机器上设 backend="openvino"（含 tile_backend="auto" 与 "processes" 回退）
        正常完成 build_tiles，不触发 torch.device("openvino")；
  * P0-4：tile_mp 对 700×500 / 767×767 / 768×512 建库不丢图 + worker 超槽位尺寸显式报错；
  * P0-5（4 项可控故障注入）：
      - 5a：forward_gpu 返回 None 抛 RuntimeError；
      - 5b：forward_gpu 返回行数不匹配抛 RuntimeError；
      - 5c：某块重试成功后 row_map 覆盖，dedup=False 下不产生重复行；
      - 5d：首次尝试已发出多块（含已触发 flush 写入 row_map）后报错，重试仅产更少块或再次失败时，
        旧尝试残留记录被彻底清除，绝不混入落盘索引；
  * P0-6：png_fast 超大 expect(>2^31) 边界回退 + RGBA(ctype=6) 全 5 种滤波器 0 位差 + RGB(ctype=2) 旁路已回退（skip_ctype2）。

用法: python -E devtools/verify_p0_rework.py
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import struct
import sys
import tempfile
import unittest
import zlib
from multiprocessing import shared_memory
from unittest.mock import patch

import cv2
import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")


def _cos(a, b) -> float:
    a64 = np.asarray(a, dtype=np.float64).ravel()
    b64 = np.asarray(b, dtype=np.float64).ravel()
    na, nb = np.linalg.norm(a64), np.linalg.norm(b64)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a64, b64) / (na * nb))


def _make_img(path: str, w: int, h: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    cv2.rectangle(arr, (w // 8, h // 8), (w * 3 // 4, h * 3 // 4),
                  (int(seed * 53 % 255), int(seed * 97 % 255), int(seed * 173 % 255)), -1)
    cv2.circle(arr, (w // 2, h // 2), max(4, min(w, h) // 5), (240, 240, 240), -1)
    assert cv2.imwrite(path, arr), f"imwrite failed: {path}"


# ---------------------------------------------------------------------------
# P0-5 顶层子进程故障注入 worker（兼容 Windows spawn 序列化）
# ---------------------------------------------------------------------------
def _fault_worker_retry_overwrite(job_q, msg_q, slot_q, shm_name, slot_bytes,
                                  cfg_, tile, overlap, min_side, pre_max):
    """首次发出 ti=0 后报错，第二次重试成功发出 ti=0。"""
    from hybrid_search.coarse import extract_binary_features
    from hybrid_search.io_utils import decode_rgb, read_bytes

    shm = shared_memory.SharedMemory(name=shm_name)
    shm_view = shm.buf
    failed_once = set()
    try:
        while True:
            job = job_q.get()
            if job is None:
                break
            img_idx, path = job
            data = read_bytes(path)
            rgb = decode_rgb(data)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            _b, hu, fp = extract_binary_features(gray, cfg_)
            md5 = hashlib.md5(data).hexdigest()
            slot = slot_q.get()
            off = slot * slot_bytes
            shm_view[off:off + rgb.nbytes] = rgb.tobytes()
            msg_q.put((img_idx, 0, path, (0, 0, rgb.shape[1], rgb.shape[0]),
                       md5, hu, fp, slot, rgb.shape, rgb.nbytes))
            if img_idx not in failed_once:
                failed_once.add(img_idx)
                msg_q.put(("err", img_idx, path, "injected_attempt1_error"))
            else:
                msg_q.put(("img_done", img_idx, 1))
    finally:
        shm_view.release()
        shm.close()


def _fault_worker_stale_records(job_q, msg_q, slot_q, shm_name, slot_bytes,
                                cfg_, tile, overlap, min_side, pre_max):
    """故障注入：
    - img_idx == 0：首次发出 65 个伪块（强制父进程触发 _SLOT_BATCH=64 flush 写入 row_map！）后报错，
      重试时仅发出 1 个真实块 ti=0 并成功 —— 验证 ti=1..64 旧记录被完全清理不残留；
    - img_idx == 1：两次尝试都先发出 ti=0 再报错 —— 验证彻底失败放弃后该图的 ti=0 不残留；
    - img_idx == 2：正常发出 1 个块成功。
    """
    from hybrid_search.coarse import extract_binary_features
    from hybrid_search.io_utils import decode_rgb, read_bytes

    shm = shared_memory.SharedMemory(name=shm_name)
    shm_view = shm.buf
    attempts = {}
    try:
        while True:
            job = job_q.get()
            if job is None:
                break
            img_idx, path = job
            att = attempts.get(img_idx, 0) + 1
            attempts[img_idx] = att
            data = read_bytes(path)
            rgb = decode_rgb(data)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            _b, hu, fp = extract_binary_features(gray, cfg_)
            base_md5 = hashlib.md5(data).hexdigest()

            def _emit(ti_val):
                slot = slot_q.get()
                off = slot * slot_bytes
                shm_view[off:off + rgb.nbytes] = rgb.tobytes()
                msg_q.put((img_idx, ti_val, path, (0, 0, rgb.shape[1], rgb.shape[0]),
                           f"{base_md5}:{ti_val}", hu, fp, slot, rgb.shape, rgb.nbytes))

            if img_idx == 0:
                if att == 1:
                    for k in range(65):
                        _emit(k)
                    msg_q.put(("err", img_idx, path, "injected_after_65_tiles_flushed"))
                else:
                    _emit(0)
                    msg_q.put(("img_done", img_idx, 1))
            elif img_idx == 1:
                _emit(0)
                msg_q.put(("err", img_idx, path, f"injected_permanent_fail_att{att}"))
            else:
                _emit(0)
                msg_q.put(("img_done", img_idx, 1))
    finally:
        shm_view.release()
        shm.close()


class P0ReworkVerificationSuite(unittest.TestCase):

    def test_p0_1_mixed_batch_and_dim_guard(self):
        import torch
        from hybrid_search.coarse import CoarseRecord
        from hybrid_search.config import Config
        from hybrid_search.engine import HybridEngine

        rng = np.random.default_rng(42)
        dim = 512
        vecs = [rng.normal(size=(dim,)).astype(np.float32) for _ in range(3)]
        for v in vecs:
            v /= np.linalg.norm(v)
        hit_vec, raw_vec, pre_vec = vecs

        class FakeEx:
            feature_dim = dim
            capture_prep = False
            capture_dtype = "fp32"
            last_times = (0.0, 0.0, 0.0)
            last_prepared_cpu = None

            def forward_rgb(self, rgbs):
                return np.stack([raw_vec.copy() for _ in rgbs], axis=0)

            def _forward(self, ts):
                return np.stack([pre_vec.copy() for _ in ts], axis=0)

            def stream_decode(self, paths, prep, on_batch, progress=None):
                t_feat = hit_vec.copy()
                t_raw = np.zeros((32, 32, 3), dtype=np.uint8)
                t_pre = torch.zeros((3, 224, 224), dtype=torch.float32)
                pls = [
                    CoarseRecord(path=paths[0], md5="m0", hu=np.zeros(7, np.float32), fp=np.zeros(512, np.uint8)),
                    CoarseRecord(path=paths[1], md5="m1", hu=np.zeros(7, np.float32), fp=np.ones(512, np.uint8)),
                    CoarseRecord(path=paths[2], md5="m2", hu=np.ones(7, np.float32), fp=np.zeros(512, np.uint8)),
                ]
                return on_batch(paths, [t_feat, t_raw, t_pre], pls)

        cfg = Config(dedup=False, feature_checkpoint=False, prep_cache=False)
        eng = HybridEngine(cfg)
        eng._get_extractor = lambda: FakeEx()
        ok, feats = eng._fused_ingest(["a.png", "b.png", "c.png"])
        self.assertEqual(ok, ["a.png", "b.png", "c.png"])
        self.assertGreater(_cos(feats[0], hit_vec), 0.999999)
        self.assertGreater(_cos(feats[1], raw_vec), 0.999999)
        self.assertGreater(_cos(feats[2], pre_vec), 0.999999)

        class BadDimEx(FakeEx):
            def forward_rgb(self, rgbs):
                return np.zeros((len(rgbs), 128), dtype=np.float32)

        eng_bad = HybridEngine(cfg)
        eng_bad._get_extractor = lambda: BadDimEx()
        with self.assertRaises(RuntimeError):
            eng_bad._fused_ingest(["a.png", "b.png", "c.png"])

    def test_p0_2_extract_batch_norm_on_gpu(self):
        import torch
        from hybrid_search.config import Config
        from hybrid_search.fine import ResNetExtractor

        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        with tempfile.TemporaryDirectory() as td:
            paths = []
            for i in range(4):
                p = os.path.join(td, f"p02_{i}.png")
                _make_img(p, 320, 260, i + 1)
                paths.append(p)
            ex_gpu = ResNetExtractor(Config(device="cuda", fp16=False, norm_on_gpu=True, prep="cpu", batch=4))
            ex_cpu = ResNetExtractor(Config(device="cpu", fp16=False, norm_on_gpu=False, prep="cpu", batch=4))
            _, fg = ex_gpu.extract_batch(paths)
            _, fc = ex_cpu.extract_batch(paths)
            for i in range(len(paths)):
                self.assertGreaterEqual(_cos(fg[i], fc[i]), 0.9999)

    def test_p0_3_normalization_signatures_and_openvino_tiles(self):
        import torch
        from hybrid_search import fine as fine_mod
        from hybrid_search import tile_index as ti
        from hybrid_search import tile_mp
        from hybrid_search.coarse import CoarseRecord
        from hybrid_search.config import Config
        from hybrid_search.engine import HybridEngine
        from hybrid_search.feature_checkpoint import FeatureCheckpoint, NORM_CONTRACT, make_signature
        from hybrid_search.openvino_backend import create_extractor, has_openvino
        from hybrid_search.prep_cache_torch import TorchPrepCache

        with tempfile.TemporaryDirectory() as td:
            img_p = os.path.join(td, "sample.png")
            _make_img(img_p, 820, 620, 2026)

            # 1) 签名闭环：FeatureCheckpoint 必须含 norm_on_gpu + norm_contract，且拒绝旧无契约 manifest
            cfg_t = Config(prep="torch", norm_on_gpu=True)
            sig = make_signature(cfg_t, 512)
            self.assertEqual(sig.get("norm_contract"), NORM_CONTRACT)
            self.assertIn("norm_on_gpu", sig)

            pfx_ck = os.path.join(td, "ck_idx", "gallery")
            ck = FeatureCheckpoint(pfx_ck, cfg_t, 512)
            vec = np.ones((1, 512), dtype=np.float32) / np.sqrt(512.0)
            rec = CoarseRecord(path=img_p, md5="abc", hu=np.zeros(7, np.float32), fp=np.zeros(512, np.uint8))
            ck.append([img_p], vec, [rec], commit=True)
            ck.close()

            ck_ok = FeatureCheckpoint(pfx_ck, cfg_t, 512)
            loaded_ok = ck_ok.load([img_p])
            ck_ok.close()
            self.assertIsNotNone(loaded_ok)
            self.assertEqual(len(loaded_ok), 1)

            # 构造缺失 norm_contract 的旧版 manifest，必须返回 None（严格拒绝旧语义复用）
            with open(ck.manifest_path, "r", encoding="utf-8") as fh:
                man = json.load(fh)
            man["sig"].pop("norm_contract", None)
            man["sig"].pop("norm_on_gpu", None)
            with open(ck.manifest_path, "w", encoding="utf-8") as fh:
                json.dump(man, fh)
            ck_legacy = FeatureCheckpoint(pfx_ck, cfg_t, 512)
            self.assertIsNone(ck_legacy.load([img_p]))
            ck_legacy.close()

            # 2) TorchPrepCache v3 闭环：写入命中 + 旧 v2 签名显式失效
            pfx_pc = os.path.join(td, "pc_idx", "gallery")
            tpc = TorchPrepCache(pfx_pc, model="resnet18", dtype="u16")
            t_in = torch.full((3, 224, 224), 0.5, dtype=torch.float32)
            tpc.put_async(img_p, t_in, rec)
            tpc.flush()
            tpc.close()
            tpc2 = TorchPrepCache(pfx_pc, model="resnet18", dtype="u16")
            hit = tpc2.get(img_p)
            tpc2.close()
            self.assertIsNotNone(hit)
            # 篡改磁盘缓存头为旧 v2 签名，验证显式失效
            key = TorchPrepCache.key_for(img_p)
            cfn = tpc2.file_of(key)
            with open(cfn, "rb") as fh:
                blob = fh.read()
            (hlen,) = struct.unpack("<I", blob[4:8])
            head = json.loads(blob[8:8 + hlen].decode("utf-8"))
            head["sig"] = hashlib.sha1(b"resnet18|resize256|crop224|torch|u16|v2").hexdigest()[:16]
            hbytes = json.dumps(head).encode("utf-8")
            with open(cfn, "wb") as fh:
                fh.write(b"ITC1" + struct.pack("<I", len(hbytes)) + hbytes + blob[8 + hlen:])
            tpc3 = TorchPrepCache(pfx_pc, model="resnet18", dtype="u16")
            self.assertIsNone(tpc3.get(img_p))
            self.assertEqual(tpc3.misses, 1)
            tpc3.close()

            # 3) 跨后端归一化一致性（CUDA / CPU / CUDA norm_on_gpu=False / OpenVINO）+ OpenVINO 单次解码与瓦片闭环
            ex_cpu = create_extractor(Config(backend="torch", device="cpu", fp16=False, prep="torch"))
            v_cpu = ex_cpu.extract_one(img_p)
            if torch.cuda.is_available():
                ex_cuda_on = create_extractor(Config(backend="torch", device="cuda", fp16=False, norm_on_gpu=True, prep="torch"))
                ex_cuda_off = create_extractor(Config(backend="torch", device="cuda", fp16=False, norm_on_gpu=False, prep="torch"))
                v_cuda_on = ex_cuda_on.extract_one(img_p)
                v_cuda_off = ex_cuda_off.extract_one(img_p)
                self.assertGreaterEqual(_cos(v_cpu, v_cuda_on), 0.9999)
                self.assertGreaterEqual(_cos(v_cpu, v_cuda_off), 0.9999)

            if has_openvino():
                cfg_ov = Config(backend="openvino", openvino_device="CPU", prep="torch",
                                batch=4, prep_cache=False, feature_checkpoint=False)
                ex_ov = create_extractor(cfg_ov)
                orig_prep_one = fine_mod._prepare_one
                call_cnt = [0]

                def counted_prep(*a, **kw):
                    call_cnt[0] += 1
                    return orig_prep_one(*a, **kw)

                with patch.object(fine_mod, "_prepare_one", side_effect=counted_prep):
                    v_ov = ex_ov.extract_one(img_p)
                self.assertEqual(call_cnt[0], 1, "OpenVINO extract_one 必须只解码 1 次")
                self.assertGreaterEqual(_cos(v_cpu, v_ov), 0.9999)

                # OpenVINO forward_rgb 安全检查
                rgb_dummy = np.full((300, 400, 3), 128, dtype=np.uint8)
                fr_ov = ex_ov.forward_rgb([rgb_dummy])
                self.assertEqual(fr_ov.shape, (1, 512))

                # OpenVINO + 瓦片闭环：即使机器有 CUDA，resolve_tile_backend 也必须返回 threads，
                # 且强制 tile_backend="processes" 时安全回退线程建库，绝不报 torch.device("openvino")
                self.assertEqual(tile_mp.resolve_tile_backend(cfg_ov), "threads")
                cfg_ov_force_mp = Config(backend="openvino", openvino_device="CPU", prep="torch",
                                         tile_backend="processes", batch=4, prep_cache=False)
                eng_ov_t = HybridEngine(cfg_ov_force_mp)
                pfx_ov_t = os.path.join(td, "ov_tiles", "gallery_tiles")
                n_ov_tiles = ti.build_tiles(eng_ov_t, pfx_ov_t, paths=[img_p], force=True,
                                            tile=512, overlap=0.25, min_side=768)
                self.assertGreaterEqual(n_ov_tiles, 2)
                eng_ov_t.release_fine()

    def test_p0_4_tile_mp_boundary_sizes_and_worker_slot_guard(self):
        import torch
        from hybrid_search import tile_mp, tile_mp_worker
        from hybrid_search.config import Config
        from hybrid_search.engine import HybridEngine

        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        with tempfile.TemporaryDirectory() as td:
            paths = []
            for idx, (w, h) in enumerate([(700, 500), (767, 767), (768, 512)]):
                p = os.path.join(td, f"t_{w}x{h}.png")
                _make_img(p, w, h, 30 + idx)
                paths.append(p)
            cfg = Config(device="cuda", fp16=False, prep="torch", prep_cache=False,
                         dedup=False, tile_mp_workers=2, tile_backend="processes")
            eng = HybridEngine(cfg)
            n_tiles = tile_mp.build_tiles_mp(
                eng, os.path.join(td, "idx", "tiles"), paths,
                tile=512, overlap=0.25, min_side=768, pre_max=2048)
            self.assertEqual(n_tiles, 4)
            eng.release_fine()

            # 直接注入过小 slot_bytes，验证 worker 写入前触发显式尺寸断言上报 err
            import queue as pyq
            shm = shared_memory.SharedMemory(create=True, size=1024)
            try:
                jq, mq, sq = pyq.Queue(), pyq.Queue(), pyq.Queue()
                sq.put(0)
                jq.put((0, paths[0]))
                jq.put(None)
                tile_mp_worker.run(jq, mq, sq, shm.name, 512, cfg, 512, 0.25, 768, 2048)
                msg = mq.get_nowait()
                self.assertEqual(msg[0], "err")
                self.assertIn("超出共享内存槽位", msg[3])
            finally:
                shm.close()
                shm.unlink()

    def test_p0_5_all_four_fault_injections(self):
        import torch
        from hybrid_search import tile_mp
        from hybrid_search.config import Config
        from hybrid_search.engine import HybridEngine

        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        with tempfile.TemporaryDirectory() as td:
            p0 = os.path.join(td, "img0.png")
            p1 = os.path.join(td, "img1.png")
            p2 = os.path.join(td, "img2.png")
            _make_img(p0, 256, 256, 101)
            _make_img(p1, 256, 256, 102)
            _make_img(p2, 256, 256, 103)

            base_cfg = Config(device="cuda", fp16=False, prep="torch", prep_cache=False,
                              dedup=False, tile_mp_workers=1, tile_backend="processes")

            # 5a: forward_gpu 返回 None -> 抛 RuntimeError
            eng_none = HybridEngine(base_cfg)
            eng_none._get_extractor = lambda: type("E", (), {"device": "cuda", "forward_gpu": lambda self, ts: None})()
            with self.assertRaisesRegex(RuntimeError, "GPU 前向失败或行数不匹配"):
                tile_mp.build_tiles_mp(eng_none, os.path.join(td, "i1", "t"), [p0],
                                       tile=512, overlap=0.25, min_side=768, pre_max=2048)

            # 5b: forward_gpu 返回行数不匹配 -> 抛 RuntimeError
            eng_mis = HybridEngine(base_cfg)
            eng_mis._get_extractor = lambda: type(
                "E", (), {"device": "cuda", "forward_gpu": lambda self, ts: np.ones((len(ts) + 2, 512), np.float32)}
            )()
            with self.assertRaisesRegex(RuntimeError, "GPU 前向失败或行数不匹配"):
                tile_mp.build_tiles_mp(eng_mis, os.path.join(td, "i2", "t"), [p0],
                                       tile=512, overlap=0.25, min_side=768, pre_max=2048)

            # 5c: 重试成功后覆盖同一 (img_idx, ti)，dedup=False 下无重复行
            eng_ovw = HybridEngine(base_cfg)
            with patch.object(tile_mp.W, "run", _fault_worker_retry_overwrite):
                n_ovw = tile_mp.build_tiles_mp(eng_ovw, os.path.join(td, "i3", "t"), [p0],
                                               tile=512, overlap=0.25, min_side=768, pre_max=2048)
            self.assertEqual(n_ovw, 1)
            self.assertEqual(eng_ovw.coarse.size, 1)
            self.assertEqual(eng_ovw._fine_feats.shape, (1, 512))
            eng_ovw.release_fine()

            # 5d: 首次已刷入 row_map 的 65 个伪块报错后重试只发 1 块 + 另一张图两次报错彻底放弃
            # 最终索引必须只剩 img0(1块) + img2(1块) = 2 块，绝无 ti=1..64 或 img1 的残留！
            eng_stale = HybridEngine(base_cfg)
            with patch.object(tile_mp.W, "run", _fault_worker_stale_records):
                n_clean = tile_mp.build_tiles_mp(eng_stale, os.path.join(td, "i4", "t"), [p0, p1, p2],
                                                 tile=512, overlap=0.25, min_side=768, pre_max=2048)
            self.assertEqual(n_clean, 2)
            self.assertEqual(eng_stale.coarse.paths, [p0, p2])
            self.assertEqual(eng_stale._fine_feats.shape, (2, 512))
            eng_stale.release_fine()

    def test_p0_6_png_fast_overflow_and_all_filters_exact(self):
        from hybrid_search import png_fast

        def _chunk(ctype, payload):
            crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
            return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)

        ihdr = struct.pack(">IIBBBBB", 25000, 25000, 8, 6, 0, 0, 0)
        data = (b"\x89PNG\r\n\x1a\n"
                + _chunk(b"IHDR", ihdr)
                + _chunk(b"IDAT", zlib.compress(b"\x00", 1))
                + _chunk(b"IEND", b""))
        png_fast.reset_stats()
        self.assertIsNone(png_fast.decode_rgb(data))
        self.assertEqual(png_fast.stats().get("fallback_toobig"), 1)

        # 验证 RGBA(ctype=6) 走 png_fast.decode_rgb 在全 5 种行滤波下与 cv2 0 位差；
        # 同时验证 RGB(ctype=2) 旁路已按阶段一要求回退（decode_rgb 返回 None 并记 skip_ctype2，compat_rgb 仍 0 位差）
        png_fast._load_native()
        rng = np.random.default_rng(99)
        for ch, ctype in ((3, 2), (4, 6)):
            w, h = 137, 25
            raw = rng.integers(0, 256, size=(h, w * ch + 1), dtype=np.uint8)
            for r in range(h):
                raw[r, 0] = r % 5
            ih = struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0)
            png_bytes = (b"\x89PNG\r\n\x1a\n"
                         + _chunk(b"IHDR", ih)
                         + _chunk(b"IDAT", zlib.compress(raw.tobytes(), 6))
                         + _chunk(b"IEND", b""))
            png_fast.reset_stats()
            out_pf = png_fast.decode_rgb(png_bytes)
            out_cv = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_COLOR_RGB)
            if ctype == 6:
                self.assertIsNotNone(out_pf)
                self.assertTrue(np.array_equal(out_pf, out_cv))
            else:
                from hybrid_search.io_utils import decode_rgb as io_decode_rgb
                self.assertIsNone(out_pf)
                self.assertEqual(png_fast.stats().get("skip_ctype2"), 1)
                repacked = png_fast.compat_rgb(png_bytes)
                self.assertIsInstance(repacked, bytes)
                out_repacked = cv2.imdecode(np.frombuffer(repacked, np.uint8), cv2.IMREAD_COLOR_RGB)
                self.assertTrue(np.array_equal(out_repacked, out_cv))
                out_io = io_decode_rgb(png_bytes)
                self.assertIsNotNone(out_io)
                self.assertTrue(np.array_equal(out_io, out_cv))

    def test_oom_byte_budget_backpressure_and_deadlock_guard(self):
        from hybrid_search import fine as fine_mod
        from hybrid_search.config import Config
        from hybrid_search.fine import ResNetExtractor

        cfg = Config(device="cpu", fp16=False, prep="cpu", batch=8, decode_workers=4)
        chunk_cap, total_cap = fine_mod._stream_byte_budgets(cfg)
        self.assertGreaterEqual(chunk_cap, 160 * (1024 ** 2))
        self.assertGreaterEqual(total_cap, chunk_cap * 2)

        ex = ResNetExtractor(cfg)
        fake_paths = [f"item_{i}.png" for i in range(10)]
        # 第 3 张设为 12 MiB（故意超过注入的 total_cap=8 MiB），验证队首 nxt==start 无条件放行不死锁；
        # 其余每张 3 MiB，验证 chunk_cap=4 MiB 会提前拆批而非攒满 batch=8（24 MiB）。
        sizes_mb = [3, 3, 3, 12, 3, 3, 3, 3, 3, 3]
        batch_sizes_seen = []

        def fake_prep(p):
            idx = int(p.split("_")[1].split(".")[0])
            arr = np.full((sizes_mb[idx] * 1024, 1024), idx, dtype=np.uint8)
            return arr, idx

        def fake_on_batch(ok, tensors, payloads):
            batch_sizes_seen.append(len(ok))
            rows = np.zeros((len(ok), 4), dtype=np.float32)
            for r_i, pl in enumerate(payloads):
                rows[r_i, 0] = float(pl)
            return ok, rows

        with patch.object(fine_mod, "_stream_byte_budgets",
                          return_value=(4 * 1024 * 1024, 8 * 1024 * 1024)):
            ok_out, feats_out = ex.stream_decode(fake_paths, prep=fake_prep, on_batch=fake_on_batch)

        self.assertEqual(ok_out, fake_paths)
        self.assertEqual(feats_out.shape, (10, 4))
        self.assertEqual([int(v) for v in feats_out[:, 0]], list(range(10)))
        # chunk_cap=4MiB，每张 >=3MiB -> 每批最多 2 张即达 >=6MiB 触发 hit_cap 提前拆批（绝不会攒到 batch=8）
        self.assertTrue(all(bs <= 2 for bs in batch_sizes_seen),
                        f"chunk_cap 未生效，实际批大小序列: {batch_sizes_seen}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
