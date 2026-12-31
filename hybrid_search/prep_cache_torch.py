# -*- coding: utf-8 -*-
"""torch 预处理缓存：支持 fp16 / fp32 两种精度（fp32 往返精确，余弦 1.0）。"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import queue
import struct
import threading
import time
import zlib
from typing import Optional, Tuple

import numpy as np
import torch

from .coarse import CoarseRecord
from .io_utils import LOGGER

MAGIC = b"ITC1"
DIR_FP16 = "prep_cache_torch"
DIR_FP32 = "prep_cache_torch_fp32"
DIR_U16 = "prep_cache_torch_u16"


NORM_CONTRACT = "u01_in_forward_v1"


def _sig_of(model: str, side: int, crop: int, dtype: str) -> str:
    # v3: 显式绑定统一归一化契约（缓存只存 [0,1]，由各后端 _forward 统一执行一次 ImageNet 归一化），
    # 使 v2 及更早缓存整体失效，彻底关闭旧语义混入风险。
    raw = f"{model}|resize{side}|crop{crop}|torch|{dtype}|{NORM_CONTRACT}|v3".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


class TorchPrepCache:
    def __init__(self, prefix: str, model: str, side: int = 256,
                 crop: int = 224, enabled: bool = True, dtype: str = "u16"):
        d = str(dtype).lower()
        self.dtype = d if d in ("fp32", "fp16", "u16") else "fp32"
        self.np_dtype = {"fp32": np.float32, "fp16": np.float16, "u16": np.uint16}[self.dtype]
        dirname = {"fp32": DIR_FP32, "fp16": DIR_FP16, "u16": DIR_U16}[self.dtype]
        self.root = os.path.join(os.path.dirname(os.path.abspath(prefix)), dirname)
        self.enabled = bool(enabled)
        self.sig = _sig_of(model, side, crop, self.dtype)
        self.shape = (3, crop, crop)
        self.hits = 0
        self.misses = 0
        self.writes = 0
        self.errors = 0
        self.bytes_written = 0
        self.saved_ms = 0.0
        self._q: "queue.Queue" = queue.Queue(maxsize=4096)
        self._stop = threading.Event()
        self._thread = None
        if self.enabled:
            try:
                os.makedirs(self.root, exist_ok=True)
                self._thread = threading.Thread(target=self._writer, daemon=True)
                self._thread.start()
            except Exception as e:                       # noqa: BLE001
                LOGGER.warning("torch 预处理缓存不可用：%r", e)
                self.enabled = False

    @staticmethod
    def key_for(path: str) -> Optional[str]:
        try:
            st = os.stat(path)
        except OSError:
            return None
        raw = f"{os.path.normcase(os.path.abspath(path))}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8")
        return hashlib.sha1(raw).hexdigest()

    def file_of(self, key: str) -> str:
        return os.path.join(self.root, key[:2], key + ".bin")

    def get(self, path: str) -> Optional[Tuple[torch.Tensor, CoarseRecord]]:
        if not self.enabled:
            return None
        key = self.key_for(path)
        if key is None:
            return None
        fn = self.file_of(key)
        try:
            with open(fn, "rb") as fh:
                magic = fh.read(4)
                if magic != MAGIC:
                    self.misses += 1
                    return None
                (hlen,) = struct.unpack("<I", fh.read(4))
                head = json.loads(fh.read(hlen).decode("utf-8"))
                if head.get("sig") != self.sig:
                    self.misses += 1
                    return None
                payload = zlib.decompress(fh.read())
            raw = np.frombuffer(payload, dtype=self.np_dtype).reshape(self.shape)
            if self.dtype == "u16":
                arr = torch.from_numpy(raw.astype(np.float32) / 65535.0)
            else:
                arr = torch.from_numpy(raw.astype(np.float32))
            fp = np.frombuffer(base64.b64decode(head["fp"]), dtype=np.uint8)
            hu = np.asarray(head["hu"], dtype=np.float32)
            rec = CoarseRecord(path=path, md5=head["md5"], hu=hu, fp=fp)
            self.hits += 1
            return arr, rec
        except FileNotFoundError:
            self.misses += 1
            return None
        except Exception as e:                           # noqa: BLE001
            self.errors += 1
            LOGGER.debug("torch 缓存读取失败 %s: %r", fn, e)
            return None

    def put_async(self, path: str, tensor_cpu, rec: CoarseRecord) -> None:
        if not self.enabled:
            return
        key = self.key_for(path)
        if key is None:
            return
        try:
            t = tensor_cpu.detach().to("cpu")
            if self.dtype == "u16":
                arr = np.rint(t.numpy().astype(np.float32) * 65535.0).clip(0, 65535).astype(np.uint16)
            else:
                arr = t.numpy().astype(self.np_dtype, copy=False)
            if tuple(arr.shape) != self.shape:
                return
            head = {
                "sig": self.sig,
                "md5": rec.md5 or "",
                "hu": np.asarray(rec.hu, dtype=np.float32).tolist(),
                "fp": base64.b64encode(np.asarray(rec.fp, dtype=np.uint8).tobytes()).decode("ascii"),
            }
            blob = json.dumps(head, separators=(",", ":")).encode("utf-8")
            self._q.put_nowait((key, blob, arr))
        except queue.Full:
            self.errors += 1
        except Exception as e:                           # noqa: BLE001
            self.errors += 1
            LOGGER.debug("torch 缓存入队失败 %r", e)

    def _writer(self) -> None:
        while True:
            item = self._q.get()
            try:
                if item is None:
                    return
                key, blob, arr = item
                body = zlib.compress(arr.tobytes(), 0)   # 存储档：换速度，不换精度
                fn = self.file_of(key)
                os.makedirs(os.path.dirname(fn), exist_ok=True)
                tmp = fn + ".tmp"
                with open(tmp, "wb") as fh:
                    fh.write(MAGIC)
                    fh.write(struct.pack("<I", len(blob)))
                    fh.write(blob)
                    fh.write(body)
                os.replace(tmp, fn)
                self.writes += 1
                self.bytes_written += len(body) + len(blob) + 8
            except Exception as e:                       # noqa: BLE001
                self.errors += 1
                LOGGER.debug("torch 缓存写入失败 %r", e)
            finally:
                self._q.task_done()

    def flush(self, timeout: float = 60.0) -> None:
        if not self.enabled:
            return
        t0 = time.time()
        while self._q.unfinished_tasks and time.time() - t0 < timeout:
            time.sleep(0.05)

    def close(self) -> None:
        if not self.enabled:
            return
        self.flush()
        try:
            self._q.put_nowait(None)
        except Exception:                                # noqa: BLE001
            pass

    def summary(self) -> str:
        return ("torch预处理缓存[%s]：命中 %d / 未命中 %d / 写入 %d（%.1f MB）/ 错误 %d"
                % (self.dtype, self.hits, self.misses, self.writes,
                   self.bytes_written / 1e6, self.errors))
