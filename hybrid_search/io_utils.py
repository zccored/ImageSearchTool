# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# ImageSearchTool · 图库检索管理器 — 通用 IO / 图像解码：cv2 域缩放解码、EXIF 旋正、路径收集、libpng 噪音过滤
# Copyright (C) 2026 zccored
#
# 本程序是自由软件：你可以再发布和/或修改它，但必须遵守 GNU Affero 通用公共
# 许可证 v3.0（AGPL-3.0-only）的条款；本程序不提供任何担保。完整条款见根目录 LICENSE。
# This program is free software under the GNU Affero General Public License
# v3.0 (AGPL-3.0-only), WITHOUT ANY WARRANTY. See the LICENSE file for terms.
# ---------------------------------------------------------------------------

"""
通用 IO / 图像解码 / 日志工具。

解码策略（兼顾速度、内存与“安静”）：
  * PNG 按配置走 libdeflate/cv2/imagecodecs，Pillow 兜底；普通 PNG 的
    文件头探测跳过像素解码，带方向元数据的文件保留 Pillow 的 EXIF 语义；
  * 其余格式（JPEG/WebP/TIFF/BMP…）走 OpenCV 快速路径（EXIF 检测后回退 Pillow）；
  * 超大图保护：超过 MAX_IMAGE_PIXELS 的图直接跳过不解码；
    较大图（>12M 像素）的解码由全局信号量限制并发，防内存峰值爆掉；
  * 全局屏蔽 Pillow 的 DecompressionBombWarning（上限仍由 MAX_IMAGE_PIXELS 兜底）。
"""
from __future__ import annotations

import hashlib
import io
import logging
import os
import re
import sys
import threading
import time
import warnings
from typing import Iterable, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

LOGGER = logging.getLogger("hybrid_search")

# ---- 超大图安全策略（进程级生效，也惠及 GUI 缩略图等直接调用 PIL 的地方）----
# 默认 PIL 上限约 89M 像素，真实大图库（长图/全景 PNG）常超限 → 提高到 256M
# 像素（RGB 全解码约 1GB，属可承受峰值）；再大视为异常文件跳过。
Image.MAX_IMAGE_PIXELS = 256 * 1024 * 1024
warnings.filterwarnings("ignore", category=Image.DecompressionBombWarning)
# 巨型图解码并发钳制：阈值 12MP 之上的大图同时解码数上限（默认 16）。
# 经验值：>12MP 图片 RGB 峰值 ~36MB/张、34MP ~100MB/张；
# 14 物理核/20 线程、16GB 内存机（建库时可用 ≥5GB）取 16~20。
# 运行期可经 set_big_decode_limit() 调整（GUI/CLI 的“大图解码并发”参数）。
_BIG_IMAGE_PX = 12_000_000          # 约 3500×3500
_big_decode_limit = [16]
_big_decode_active = [0]
_big_decode_cond = threading.Condition()


# ---------------------------------------------------------------------------
# C 层 stderr 噪音过滤（libpng 的 iCCP/cHRM 警告、损坏 PNG 的 incomplete 报错）
#   这些告警由 libpng 直接 write(2) 到 stderr，Python 层拦不住；真实终端里成千
#   上万行会刷屏并带来可见的写入/渲染开销（实测写入本身在管道下约 1µs/行，
#   但交互式控制台的渲染成本远高于此，且会淹没真正的错误信息）。
#   做法：管道 + 过滤线程 —— 只吞掉已知噪音，其余（含我们自己的日志）原样转发，
#   既不影响构建流程，也不掩盖真实错误；被吞掉的行数会累计，供日志汇总。
#   验证脚本：devtools/verify_stderr_filter.py
# ---------------------------------------------------------------------------
_STDERR_NOISE_KEYS = (
    b"libpng warning:",
    b"libpng error: PNG input buffer is incomplete",
    b"iCCP: known incorrect sRGB profile",
    b"cHRM:",
    b"sRGB:",
)


class _StderrNoiseFilter:
    """把 fd 2 接到管道上，过滤已知噪音后转发其余内容。进程级、幂等、零依赖。"""

    def __init__(self) -> None:
        self._installed = False
        self._lock = threading.Lock()
        self._suppressed = 0
        self._forwarded = 0
        self._saved_fd: Optional[int] = None
        self._read_fd: Optional[int] = None
        self._thread: Optional[threading.Thread] = None
        # 保存下来的“真终端”文本流（Python 侧日志直接写它，绕开管道；见 stderr_log_stream）
        self._orig_stream = None
        # 泵线程最近一次读到数据的时刻（drain_stderr_noise 用它判断管道是否已吐空）
        self._last_read_at = time.monotonic()

    # -- 安装/统计 ----------------------------------------------------
    @property
    def installed(self) -> bool:
        return self._installed

    @property
    def original_stream(self):
        """保存的“真终端”流；未安装/打开失败时退回 `sys.stderr`。"""
        return self._orig_stream if self._orig_stream is not None else sys.stderr

    @property
    def last_read_at(self) -> float:
        """泵线程最近一次读到数据的时刻（单调时钟）。"""
        return self._last_read_at

    def install(self) -> bool:
        if self._installed:
            return True
        if os.name != "nt" and not hasattr(os, "pipe"):     # 理论兜底
            return False
        try:
            sys.stderr.flush()
        except Exception:                       # noqa: BLE001
            pass
        try:
            read_fd, write_fd = os.pipe()
            self._saved_fd = os.dup(2)          # pythonw 下 fd 2 可能无效
            os.dup2(write_fd, 2)
            os.close(write_fd)
            # 再 dup 一份真终端 fd 并包成**行缓冲**文本流：Python 侧日志（见 _StderrLogProxy）
            # 直接写它，不进管道 → 进程退出时不会因为 daemon 泵线程未及转发而丢最后几行。
            self._orig_stream = os.fdopen(os.dup(self._saved_fd), "w",
                                          encoding="utf-8", errors="replace",
                                          buffering=1)
            self._read_fd = read_fd
            self._thread = threading.Thread(target=self._pump,
                                            name="stderr-noise-filter",
                                            daemon=True)
            self._thread.start()
            self._installed = True
            return True
        except Exception as e:                  # noqa: BLE001 —— 装不上就算了
            LOGGER.debug("stderr 噪音过滤安装失败（忽略）: %r", e)
            self._installed = False
            return False

    def stats(self) -> dict:
        with self._lock:
            return {"installed": self._installed,
                    "suppressed": self._suppressed,
                    "forwarded": self._forwarded}

    # -- 后台泵 ------------------------------------------------------
    def _pump(self) -> None:
        buf = b""
        while True:
            try:
                chunk = os.read(self._read_fd, 16384)
            except OSError:
                break
            if not chunk:
                break
            self._last_read_at = time.monotonic()
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                self._emit(line + b"\n")
            if len(buf) > 32768:                # 异常长行（无换行）先吐出去
                self._emit(buf)
                buf = b""
        if buf:
            self._emit(buf)

    def _emit(self, line: bytes) -> None:
        noise = any(k in line for k in _STDERR_NOISE_KEYS)
        with self._lock:
            if noise:
                self._suppressed += 1
            else:
                self._forwarded += 1
        if noise:
            return
        try:
            os.write(self._saved_fd, line)
        except Exception:                       # noqa: BLE001
            pass


_stderr_filter = _StderrNoiseFilter()


class _StderrLogProxy:
    """给 logging 但写时再解析目标的输出代理：**始终写“真终端”**。

    为什么需要它：`setup_logging()` 在 CLI 启动时就执行，而噪音过滤要等
    `set_png_decoder()` 才安装；若那时直接把 `sys.stderr` 交给 StreamHandler，
    之后 fd 2 会被 `dup2` 到管道上，而泵线程是 daemon —— 进程退出时可能还没转发完，
    **最后几行（往往正是错误正文）会凭空消失**（排障时表现为“报错无输出”）。
    """

    def write(self, text: str) -> int:
        try:
            return _stderr_filter.original_stream.write(text)
        except Exception:                       # noqa: BLE001 —— 无控制台时丢弃
            return len(text)

    def flush(self) -> None:
        try:
            _stderr_filter.original_stream.flush()
        except Exception:                       # noqa: BLE001
            pass

    def isatty(self) -> bool:
        try:
            return bool(_stderr_filter.original_stream.isatty())
        except Exception:                       # noqa: BLE001
            return False


_LOG_PROXY = _StderrLogProxy()


def stderr_log_stream():
    """给 `logging.StreamHandler` 用的输出流：始终指向真终端（见 `_StderrLogProxy`）。"""
    return _LOG_PROXY


def drain_stderr_noise(timeout: float = 0.3, quiet: float = 0.05) -> None:
    """等噪音过滤的泵线程把管道里剩余内容吐完（进程退出前调用，best-effort）。

    判据：泵线程连续 `quiet` 秒没再读到数据 → 认为管道已空；
    最多等 `timeout` 秒，避免异常情况下卡住退出。
    """
    if not _stderr_filter.installed:
        return
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if time.monotonic() - _stderr_filter.last_read_at >= quiet:
            return
        time.sleep(0.01)


def silence_png_noise(enable: bool = True) -> bool:
    """开关 C 层 stderr 噪音过滤（libpng iCCP/cHRM 等）。返回当前是否生效。"""
    if not enable:
        return _stderr_filter.installed
    return _stderr_filter.install()


def stderr_noise_stats() -> dict:
    """噪音过滤统计：{"installed", "suppressed", "forwarded"}。"""
    return _stderr_filter.stats()



def set_big_decode_limit(n: int) -> None:
    """动态调整大图解码并发上限（引擎按 Config.big_decode_conc 调用）。"""
    with _big_decode_cond:
        _big_decode_limit[0] = max(1, int(n))


def _big_decode_enter() -> None:
    with _big_decode_cond:
        while _big_decode_active[0] >= _big_decode_limit[0]:
            _big_decode_cond.wait()
        _big_decode_active[0] += 1


def _big_decode_exit() -> None:
    with _big_decode_cond:
        _big_decode_active[0] -= 1
        _big_decode_cond.notify()
# 顺带把 OpenCV 自家日志提到 ERROR 级，压掉残余的 C 层杂音
try:
    cv2.setLogLevel(0)  # cv2.logging.LOG_LEVEL_ERROR
except Exception:  # noqa: BLE001 —— 版本差异时忽略
    pass


def setup_logging(verbose: bool = False) -> None:
    """配置根日志：统一时间/级别/消息格式，输出到**真终端**（见 `_StderrLogProxy`）。

    注意用 `stderr_log_stream()` 而不是 `sys.stderr`：后者在 PNG 噪音过滤安装后
    会被 dup2 接到管道上，进程退出时最后几行日志可能丢（见 `_StderrLogProxy` 的说明）。
    """
    level = logging.DEBUG if verbose else logging.INFO
    handler = logging.StreamHandler(stderr_log_stream())
    handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)-5s %(message)s", "%H:%M:%S"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)


def collect_images(root_dir: str, extensions: Iterable[str], limit: Optional[int] = None,
                   sort: bool = True) -> List[str]:
    """
    递归收集 root_dir 下所有指定扩展名的图片路径。

    limit：只取前 N 张（小规模冒烟测试用）；sort：自然排序保证多次构建顺序一致。
    """
    exts = {e.lower() for e in extensions}
    out = []
    for dirpath, _dirnames, filenames in os.walk(root_dir):
        for name in filenames:
            if os.path.splitext(name)[1].lower() in exts:
                out.append(os.path.join(dirpath, name))
    if sort:
        out.sort(key=natural_key)
    if limit is not None and limit > 0:
        out = out[:limit]
    return out


def natural_key(text: str):
    """自然排序键：'img2.jpg' < 'img10.jpg'。"""
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", text)]


def file_md5(path: str) -> str:
    """流式计算文件 MD5（大图库去重用，读取速度远快于解码）。"""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_open(path: str) -> Optional[Image.Image]:
    """Pillow 打开 + EXIF 方向转正，失败返回 None。"""
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            return im.copy()
    except Exception as e:  # noqa: BLE001 —— 解码失败原因多样，统一交给调用方跳过
        LOGGER.debug("解码失败 %s: %s", path, e)
        return None


# ---------------------------------------------------------------------------
# 高速解码：整文件一次性读入内存，MD5 与解码共用同一份字节；
# 返回 numpy 数组不持有 PIL 对象，线程池里调用完全安全。
# ---------------------------------------------------------------------------
def read_bytes(path: str) -> Optional[bytes]:
    """一次性读入文件全部字节（失败返回 None）。"""
    from . import png_fast as _pf
    prof = _pf.prof_is_enabled()
    t0 = _pf.prof_now() if prof else 0
    try:
        with open(path, "rb") as f:
            data = f.read()
        if prof:
            _pf.prof_record(_pf.ST_FILE_READ, _pf.prof_now() - t0, len(data), 0)
        return data
    except OSError as e:
        if prof:
            _pf.prof_record(_pf.ST_FILE_READ, _pf.prof_now() - t0, 0, 0)
        LOGGER.debug("读取失败 %s: %s", path, e)
        return None


def _png_needs_exif_load(data: bytes) -> bool:
    """只遍历 chunk 边界；可能含方向信息/结构异常时保留 Pillow 的完整探测。

    PNG 的 eXIf、XMP 和 raw EXIF profile 可以位于 IDAT 后，不能只查文件头。
    不解压 IDAT 或文本，不截取整个载荷；普通文本不会携带 getexif 使用的方向。
    """
    pos = 8
    size = len(data)
    while pos + 12 <= size:
        length = int.from_bytes(data[pos:pos + 4], "big")
        kind = data[pos + 4:pos + 8]
        end = pos + 8 + length
        if end + 4 > size:
            return True
        if kind in (b"eXIf", b"acTL", b"fcTL", b"fdAT"):
            return True
        if kind in (b"tEXt", b"zTXt", b"iTXt"):
            sep = data.find(b"\x00", pos + 8, min(end, pos + 88))
            if sep < 0 or data[pos + 8:sep] in (
                    b"XML:com.adobe.xmp", b"Raw profile type exif"):
                return True
        if kind == b"IEND":
            return length != 0
        pos = end + 4
    return True


def _probe_bmp_header(data: bytes) -> Optional[Tuple[str, Tuple[int, int], int]]:
    """直接读 BMP 头拿宽高，避免每次都为头部打开一次 Pillow。"""
    if len(data) < 26 or data[:2] != b"BM":
        return None
    dib = int.from_bytes(data[14:18], "little")
    try:
        if dib == 12:
            w = int.from_bytes(data[18:20], "little")
            h = int.from_bytes(data[20:22], "little")
        elif dib >= 40:
            w = int.from_bytes(data[18:22], "little", signed=True)
            h = int.from_bytes(data[22:26], "little", signed=True)
        else:
            return None
    except Exception:
        return None
    if w <= 0 or h == 0:
        return None
    # BMP 没有 EXIF 方向；top-down BMP 的高度为负，取绝对值即可
    return "BMP", (int(w), int(abs(h))), 1


def _probe(data: bytes) -> Optional[Tuple[str, Tuple[int, int], int]]:
    """
    只读文件头：返回 (PIL格式名, (宽, 高), EXIF方向1..8)。
    普通 PNG 不触发像素解码；含方向元数据/异常结构的 PNG 保留 Pillow 探测。
    失败返回 None。
    """
    bmp = _probe_bmp_header(data)
    if bmp is not None:
        return bmp
    try:
        with Image.open(io.BytesIO(data)) as im:
            orient = 1
            try:
                # Pillow PNG getexif() 在未发现 EXIF 时调用 load()，原先每张
                # 普通 PNG 都在真正的解码器前被额外解码一次（且未经过并发门）。
                if im.format != "PNG" or _png_needs_exif_load(data):
                    orient = int(im.getexif().get(0x0112, 1))
            except Exception:  # noqa: BLE001 —— 无/坏 EXIF 视为方向 1
                orient = 1
            return im.format, (im.width, im.height), orient
    except Exception:  # noqa: BLE001
        return None


def _apply_orientation(arr: np.ndarray, orient: int) -> np.ndarray:
    """
    把 EXIF 方向 2..8 用 numpy 直接实现（与 Pillow exif_transpose 语义一致），
    这样大图走 cv2 域缩放解码后也能就地转正，不必退回 Pillow 全尺寸解码。
    """
    if orient in (None, 1):
        return arr
    if orient == 2:                       # 水平镜像
        return arr[:, ::-1]
    if orient == 3:                       # 旋转 180°
        return np.rot90(arr, 2, axes=(0, 1))
    if orient == 4:                       # 垂直镜像
        return arr[::-1, :]
    if orient == 5:                       # 主对角线转置
        return np.swapaxes(arr, 0, 1)
    if orient == 6:                       # 顺时针 90°
        return np.rot90(arr, 3, axes=(0, 1))
    if orient == 7:                       # 反对角线转置
        return np.rot90(np.swapaxes(arr, 0, 1)[:, ::-1], 3, axes=(0, 1))
    if orient == 8:                       # 逆时针 90°
        return np.rot90(arr, 1, axes=(0, 1))
    return arr


# 解码输出目标最长边：超过即让解码器“域缩放”直接解小图（JPEG 采样缩放，
# 解码像素量按 1/4 / 1/16 / 1/64 下降，指纹/224 中心窗完全够用）
_DECODE_TARGET_SIDE = 2048


def _reduced_flag(w: int, h: int, gray: bool) -> int:
    """
    依据原图最长边选择 cv2 解码 flag：
      目标输出最长边 ~2048：全解 / 1/2 / 1/4 / 1/8 逐级选择。
    仅 JPEG 支持可靠的采样域缩放；其他格式返回全尺寸 flag。
    """
    max_side = max(w, h)
    if max_side <= _DECODE_TARGET_SIDE * 1.25:      # <=2560 全尺寸解码
        return cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR
    if max_side <= _DECODE_TARGET_SIDE * 2.5:       # ~5120 -> 1/2
        return (cv2.IMREAD_REDUCED_GRAYSCALE_2 if gray
                else cv2.IMREAD_REDUCED_COLOR_2)
    if max_side <= _DECODE_TARGET_SIDE * 5:         # ~10240 -> 1/4
        return (cv2.IMREAD_REDUCED_GRAYSCALE_4 if gray
                else cv2.IMREAD_REDUCED_COLOR_4)
    return (cv2.IMREAD_REDUCED_GRAYSCALE_8 if gray
            else cv2.IMREAD_REDUCED_COLOR_8)        # 更大 -> 1/8


def _pil_decoded(data: bytes, gray: bool) -> Optional[np.ndarray]:
    """纯 Pillow 解码（无 libpng 噪音），支持超大图；调用前已过 _probe 检查。"""
    try:
        with Image.open(io.BytesIO(data)) as im:
            im = ImageOps.exif_transpose(im)
            if gray:
                im = im.convert("L")
            elif im.mode != "RGB":
                im = im.convert("RGB")
            return np.asarray(im, dtype=np.uint8)
    except Exception as e:  # noqa: BLE001
        LOGGER.debug("Pillow 解码失败: %r", e)
        return None


def _decode_png(data: bytes, gray: bool,
                probe: Tuple[str, Tuple[int, int], int]) -> Optional[np.ndarray]:
    """
    PNG 专用：Pillow 全路径解码（OpenCV 的 libpng 会向 stderr 刷
    iCCP/cHRM/巨型 chunk 警告，而 Pillow 自带 PNG 解码器完全安静）。
    大图（>12M 像素）受信号量钳制并发，防多线程叠加把内存打爆。
    """
    w, h = probe[1]
    if w * h > _BIG_IMAGE_PX:
        _big_decode_enter()
        try:
            return _pil_decoded(data, gray)
        finally:
            _big_decode_exit()
    return _pil_decoded(data, gray)


def _decode_opencv(data: bytes, gray: bool,
                   probe: Tuple[str, Tuple[int, int], int]) -> Optional[np.ndarray]:
    """
    大图 JPEG/WebP/BMP 走 cv2 域缩放解码（输出约 2048 最长边），
    12MP 照片解码时间约为全尺寸的 1/4~1/8。

    注意：OpenCV（≥4.1 实测 4.11）的 imdecode 默认会应用 EXIF 方向
    （IMREAD_* 不带 IMREAD_IGNORE_ORIENTATION 时自动转正），full 与
    REDUCED_* 分支行为一致；因此这里不需要再手工旋转，
    Pillow 兜底路径的 exif_transpose 语义与之对齐。
    """
    fmt, (w, h), _orient = probe
    if fmt not in ("JPEG", "WEBP", "BMP"):
        return None                     # 其他格式交给专用/兜底路径
    flag, swap = _flag_maybe_rgb(_reduced_flag(w, h, gray), gray)
    try:
        arr = cv2.imdecode(np.frombuffer(data, np.uint8), flag)
    except Exception:  # noqa: BLE001 —— 解码异常走兜底
        return None
    if arr is None:
        return None
    if swap:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    return arr


# PNG 解码器选择：'cv2'（默认，libpng 全尺寸解码，比 Pillow 快 ~1.3x，
# 代价：个别坏 iCCP 文件的 libpng 警告会出现在 stderr）/ 'pillow'（安静、慢）
_PNG_DECODER = "cv2"

# cv2 直出 RGB（IMREAD_COLOR_RGB，OpenCV ≥4.5.5）：省掉一次「全图 BGR→RGB 拷贝」。
# 实测 40 张真实 PNG（均 4.06 MB）：99.9 ms/张 → 89.7 ms/张（-10.2%），逐位一致。
# 注意：OpenCV 只为非缩放档提供 *_RGB 常量（REDUCED_* 没有 RGB 变体），
# 因此域缩放档仍走 BGR + cvtColor。置 False 即回退旧行为（对照/排错用）。
_CV2_RGB_DIRECT = True
_RGB_FLAG = getattr(cv2, "IMREAD_COLOR_RGB", None)


def set_cv2_rgb_direct(enabled: bool) -> None:
    """全局开关：cv2 解码是否直出 RGB（True=默认，省一次全图换通道拷贝）。"""
    global _CV2_RGB_DIRECT
    _CV2_RGB_DIRECT = bool(enabled)


def _flag_maybe_rgb(flag: int, gray: bool) -> Tuple[int, bool]:
    """未域缩放的彩色档改用 IMREAD_COLOR_RGB，返回 (实际 flag, 是否仍需手工换通道)。"""
    if (not gray) and _CV2_RGB_DIRECT and _RGB_FLAG is not None \
            and flag == cv2.IMREAD_COLOR:
        return _RGB_FLAG, False
    return flag, (not gray)


def set_png_decoder(mode: str, silence_noise: Optional[bool] = None) -> None:
    """全局切换 PNG 解码器（由 Config.png_decoder 驱动，运行时生效）。

    mode:
      "cv2"         OpenCV 捆绑 libpng（默认）
      "pillow"      Pillow 自带 PNG 解码器（安静但实测慢 0.70~0.74×）
      "imagecodecs" imagecodecs 的 libpng 1.6.58 + zlib-ng（实测大 PNG 快 21%、
                    小 PNG 快 11%，输出与 cv2 路径逐位一致；未安装则自动回退 cv2）
      "libdeflate"  libdeflate 解 IDAT + 原生（Cython/MinGW）反滤波，直出紧凑 RGB。
                    实测 inflate 1526 MB/s vs cv2 全解码 365 MB/s（docs/perf-plan.md 第五节）；
                    只覆盖 8bit 非交错 RGB/RGBA，其余自动回退 cv2；缺少原生模块或
                    libdeflate.dll 时也回退（见 hybrid_search/png_fast.py）
      "libdeflate_compat"
                    半旁路：libdeflate 只解 inflate，再把扫描线以 stored-deflate
                    重封装交还 cv2（libpng 做反滤波/色彩）。覆盖**全部 PNG 格式**，
                    输出与 cv2 逐位一致；覆盖率实测 99.4%（vs 全旁路 87.3%），
                    但只省 inflate，收益小于全旁路。

    silence_noise：是否同时屏蔽 libpng 的 iCCP/cHRM stderr 噪音（不影响解码结果）。
    """
    global _PNG_DECODER
    if mode in ("cv2", "pillow", "imagecodecs", "libdeflate",
                "libdeflate_compat"):
        _PNG_DECODER = mode
    if silence_noise is None:
        silence_noise = _PNG_DECODER == "cv2"    # cv2/libpng 才有噪音
    if silence_noise:
        silence_png_noise(True)


def _decode_png_cv2(data: bytes, gray: bool,
                    probe: Tuple[str, Tuple[int, int], int]) -> Optional[np.ndarray]:
    """
    PNG -> OpenCV/libpng 全尺寸解码（无域缩放收益，故不解 reduced）。
    彩色档直出 RGB（IMREAD_COLOR_RGB，省掉一次全图 BGR→RGB 拷贝；
    实测 40 张真实 PNG 快 10.2%，逐位一致），不可用时回退 BGR + cvtColor。
    输出与 Pillow 全尺寸语义一致（无色彩管理、原像素）。
    大图（>12M 像素）与 Pillow 路径一样受信号量钳制并发。
    失败/异常返回 None 交给 Pillow 兜底。
    """
    w, h, orient = probe[1][0], probe[1][1], probe[2]
    if orient != 1:
        return None                     # 带 EXIF 方向交给 Pillow exif_transpose
    flag, swap = _flag_maybe_rgb(cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR,
                                 gray)
    try:
        if w * h > _BIG_IMAGE_PX:
            _big_decode_enter()
            try:
                arr = cv2.imdecode(np.frombuffer(data, np.uint8), flag)
            finally:
                _big_decode_exit()
        else:
            arr = cv2.imdecode(np.frombuffer(data, np.uint8), flag)
    except Exception:                    # noqa: BLE001 —— 解码异常走 Pillow 兜底
        return None
    if arr is None:
        return None
    if swap:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    return arr


def _ic_to_rgb8(a: np.ndarray) -> np.ndarray:
    """imagecodecs 原生输出 -> cv2 语义的 RGB uint8（丢 alpha、16bit 取高 8 位、灰度铺 3 通道）。"""
    if a.dtype == np.uint16:
        a = (a >> 8).astype(np.uint8)
    elif a.dtype != np.uint8:
        a = a.astype(np.uint8)
    if a.ndim == 2:
        a = np.repeat(a[:, :, None], 3, axis=2)
    elif a.ndim == 3 and a.shape[2] == 4:
        a = a[:, :, :3]
    elif a.ndim == 3 and a.shape[2] == 2:            # 灰度 + alpha
        a = np.repeat(a[:, :, :1], 3, axis=2)
    return np.ascontiguousarray(a)


# imagecodecs 可用性（只探测一次；缺库时自动回退 cv2，不影响建库）
_IC_STATE = {"mod": None, "checked": False, "warned": False}


def _imagecodecs_png(data: bytes):
    """imagecodecs.png_decode（libpng + zlib-ng）；不可用返回 None。"""
    if not _IC_STATE["checked"]:
        _IC_STATE["checked"] = True
        try:
            import imagecodecs
            _IC_STATE["mod"] = imagecodecs
            LOGGER.info("PNG 解码：imagecodecs %s（libpng %s / zlib-ng %s）",
                        getattr(imagecodecs, "__version__", "?"),
                        imagecodecs.png_version().split()[-1],
                        imagecodecs.zlibng_version().split()[-1])
        except Exception as e:                       # noqa: BLE001
            LOGGER.warning("imagecodecs 不可用（已回退 cv2）: %r", e)
    mod = _IC_STATE["mod"]
    if mod is None:
        if not _IC_STATE["warned"]:
            _IC_STATE["warned"] = True
            LOGGER.warning("png_decoder=imagecodecs 但未安装 imagecodecs，本次回退 cv2")
        return None
    try:
        return mod.png_decode(data)
    except Exception as e:                           # noqa: BLE001 —— 单张失败回退 cv2
        LOGGER.debug("imagecodecs PNG 解码失败（回退 cv2）: %r", e)
        return None


def _decode_png_imagecodecs(data: bytes, gray: bool) -> Optional[np.ndarray]:
    """PNG -> imagecodecs/libpng(+zlib-ng)。

    **只用于彩色（RGB）路径**：实测 RGB 输出与 cv2 路径逐位一致
    （含 8bit/RGBA/灰度+alpha/调色板/16bit/隔行，见 devtools/verify_png_decoder.py）。

    灰度不走这里：cv2 的 IMREAD_GRAYSCALE 走 libpng 自己的 rgb→gray 定点转换，
    与 cvtColor 的舍入在彩色图上会差 ±1 级（实测 RGB 差 0、灰度差 1）；而建库主
    路径（融合建库/瓦片）的灰度是由**已解码 RGB** 再 cvtColor 得到，所以只要 RGB
    逐位一致，指纹/Hu/ResNet 输入就完全一致，无需重建索引。返回 None 表示回退 cv2。
    """
    if gray:
        return None
    arr = _imagecodecs_png(data)
    if arr is None:
        return None
    return _ic_to_rgb8(arr)


def _decode_png_libdeflate(data: bytes, gray: bool,
                           probe: Tuple[str, Tuple[int, int], int]) -> Optional[np.ndarray]:
    """PNG -> libdeflate inflate + 原生反滤波（直出紧凑 RGB）。

    **只用于彩色（RGB）路径**：灰度保持 cv2（cv2 的 IMREAD_GRAYSCALE 走 libpng 自己的
    rgb→gray 定点转换，与 cvtColor 舍入可差 ±1 级；而建库主路径的灰度是对已解码 RGB
    再 cvtColor，所以只要 RGB 逐位一致即安全）。

    覆盖 8bit 非交错 RGB/RGBA；调色板/16bit/灰度/隔行/带 tRNS 的 RGB 返回 None → 回退 cv2。
    逐位一致性验证：devtools/verify_png_fast.py（大样本 + 格式矩阵）。
    """
    if gray:
        return None
    w, h, orient = probe[1][0], probe[1][1], probe[2]
    if orient != 1:
        return None                     # 带 EXIF 方向交给 Pillow exif_transpose
    try:
        from . import png_fast
    except Exception as e:                          # noqa: BLE001
        LOGGER.debug("png_fast 不可用（回退 cv2）: %r", e)
        return None
    if not png_fast.available():
        return None
    if w * h > _BIG_IMAGE_PX:                       # 与 cv2 路径同样的并发钳制
        _big_decode_enter()
        try:
            return png_fast.decode_rgb(data)
        finally:
            _big_decode_exit()
    return png_fast.decode_rgb(data)


def _decode_png_libdeflate_compat(data: bytes, gray: bool,
                                  probe: Tuple[str, Tuple[int, int], int]
                                  ) -> Optional[np.ndarray]:
    """PNG -> libdeflate 只解 inflate，再用 stored-deflate 重封装交回 cv2（半旁路）。

    与全旁路的区别：反滤波与色彩转换仍由 libpng 完成，因此**覆盖全部 PNG 格式**
    （调色板/16bit/灰度/隔行），且输出与 cv2 天然逐位一致（扫描线字节未变）。
    代价是多一次"解出字节 → stored 重压"的拷贝与 CRC。

    灰度路径同样交给 cv2（理由见 `_decode_png_libdeflate`）。
    """
    if gray:
        return None
    w, h, orient = probe[1][0], probe[1][1], probe[2]
    if orient != 1:
        return None
    try:
        from . import png_fast
    except Exception as e:                          # noqa: BLE001
        LOGGER.debug("png_fast 不可用（回退 cv2）: %r", e)
        return None
    if not png_fast.has_libdeflate():
        return None
    try:
        if w * h > _BIG_IMAGE_PX:
            _big_decode_enter()
            try:
                packed = png_fast.compat_rgb(data)
            finally:
                _big_decode_exit()
        else:
            packed = png_fast.compat_rgb(data)
    except Exception as e:                          # noqa: BLE001
        LOGGER.debug("兼容旁路异常（回退 cv2）: %r", e)
        return None
    if packed is None:
        return None
    try:
        flag, swap = _flag_maybe_rgb(cv2.IMREAD_COLOR, gray)
        img = cv2.imdecode(np.frombuffer(packed, np.uint8), flag)
        if img is None:
            return None
        return img[..., ::-1].copy() if swap else img
    except Exception as e:                          # noqa: BLE001
        LOGGER.debug("兼容旁路 cv2 解码失败（回退）: %r", e)
        return None


def decode_gray(data: bytes) -> Optional[np.ndarray]:
    """字节 -> 灰度 uint8 数组。
    PNG：默认 OpenCV/libpng 全尺寸（快 ~1.3x；坏 iCCP 文件会有零星 stderr 警告），
    Pillow 兜底；JPEG/WebP/BMP 大图走 cv2 域缩放。"""
    probe = _probe(data)
    if probe is None:
        LOGGER.debug("无法识别图像头")
        return None
    fmt, (w, h), _ = probe
    if w * h > Image.MAX_IMAGE_PIXELS:
        LOGGER.debug("超大图跳过: %dx%d 像素超过上限", w, h)
        return None
    if fmt == "PNG":
        if _PNG_DECODER in ("imagecodecs", "libdeflate", "libdeflate_compat", "cv2"):
            # imagecodecs/libdeflate 模式也走 cv2 解灰度：与 cvtColor 的舍入可能差 ±1 级，
            # 而灰度路径只服务非融合的老路径，不值得为它冒索引漂移的风险
            arr = _decode_png_cv2(data, gray=True, probe=probe)
            if arr is not None:
                return arr
        return _decode_png(data, gray=True, probe=probe)
    arr = _decode_opencv(data, gray=True, probe=probe)
    if arr is not None:
        return arr
    return _pil_decoded(data, gray=True)


def decode_rgb(data: bytes) -> Optional[np.ndarray]:
    """字节 -> RGB uint8 数组。
    PNG：默认 OpenCV/libpng 全尺寸（快 ~1.3x），Pillow 兜底；
    JPEG/WebP/BMP 大图走 cv2 域缩放。"""
    from . import png_fast as _pf
    prof = _pf.prof_is_enabled()
    if not prof:
        probe = _probe(data)
        if probe is None:
            LOGGER.debug("无法识别图像头")
            return None
        fmt, (w, h), _ = probe
        if w * h > Image.MAX_IMAGE_PIXELS:
            LOGGER.debug("超大图跳过: %dx%d 像素超过上限", w, h)
            return None
        if fmt == "PNG":
            if _PNG_DECODER == "libdeflate":
                arr = _decode_png_libdeflate(data, gray=False, probe=probe)
                if arr is not None:
                    return arr
                arr = _decode_png_cv2(data, gray=False, probe=probe)   # 回退
                if arr is not None:
                    return arr
            elif _PNG_DECODER == "libdeflate_compat":
                arr = _decode_png_libdeflate_compat(data, gray=False, probe=probe)
                if arr is not None:
                    return arr
                arr = _decode_png_cv2(data, gray=False, probe=probe)   # 回退
                if arr is not None:
                    return arr
            elif _PNG_DECODER == "imagecodecs":
                arr = _decode_png_imagecodecs(data, gray=False)
                if arr is not None:
                    return arr
                arr = _decode_png_cv2(data, gray=False, probe=probe)
                if arr is not None:
                    return arr
            elif _PNG_DECODER == "cv2":
                arr = _decode_png_cv2(data, gray=False, probe=probe)
                if arr is not None:
                    return arr
            return _decode_png(data, gray=False, probe=probe)
        arr = _decode_opencv(data, gray=False, probe=probe)
        if arr is not None:
            return arr
        return _pil_decoded(data, gray=False)

    # ---------------- C 层开环剖析路径（严格区分纯旁路 / cv2 回退 / JPEG / 其他） ----------------
    t_pr0 = _pf.prof_now()
    probe = _probe(data)
    t_pr1 = _pf.prof_now()
    if probe is None:
        _pf.prof_record(_pf.ST_OTHER_DECODE, t_pr1 - t_pr0, len(data), 0)
        LOGGER.debug("无法识别图像头")
        return None
    fmt, (w, h), _orient = probe
    if w * h > Image.MAX_IMAGE_PIXELS:
        _pf.prof_record(_pf.ST_OTHER_DECODE, t_pr1 - t_pr0, len(data), 0)
        LOGGER.debug("超大图跳过: %dx%d 像素超过上限", w, h)
        return None
    if fmt == "PNG":
        _pf.prof_record(_pf.ST_PNG_PARSE, t_pr1 - t_pr0, len(data), 0)
        if _PNG_DECODER == "libdeflate":
            skip2_before = _pf.stats().get("skip_ctype2", 0)
            arr = _decode_png_libdeflate(data, gray=False, probe=probe)
            if arr is not None:
                _pf.route_bump("png_pure_bypass_ok")
                return arr
            skip2_after = _pf.stats().get("skip_ctype2", 0)
            t_fb0 = _pf.prof_now()
            arr = _decode_png_cv2(data, gray=False, probe=probe)
            if arr is None:
                arr = _decode_png(data, gray=False, probe=probe)
            _pf.prof_record(_pf.ST_PNG_CV2_FALLBACK, _pf.prof_now() - t_fb0,
                            len(data), arr.nbytes if arr is not None else 0)
            if arr is not None:
                if skip2_after > skip2_before:
                    _pf.route_bump("png_skip_ctype2")
                else:
                    _pf.route_bump("png_cv2_fallback_other")
            return arr
        t_fb0 = _pf.prof_now()
        arr = None
        if _PNG_DECODER == "libdeflate_compat":
            arr = _decode_png_libdeflate_compat(data, gray=False, probe=probe)
            if arr is None:
                arr = _decode_png_cv2(data, gray=False, probe=probe)
        elif _PNG_DECODER == "imagecodecs":
            arr = _decode_png_imagecodecs(data, gray=False)
            if arr is None:
                arr = _decode_png_cv2(data, gray=False, probe=probe)
        elif _PNG_DECODER == "cv2":
            arr = _decode_png_cv2(data, gray=False, probe=probe)
        if arr is None:
            arr = _decode_png(data, gray=False, probe=probe)
        _pf.prof_record(_pf.ST_PNG_CV2_FALLBACK, _pf.prof_now() - t_fb0,
                        len(data), arr.nbytes if arr is not None else 0)
        if arr is not None:
            _pf.route_bump("png_cv2_fallback_other")
        return arr

    # JPEG 或其他格式：probe 耗时归入对应格式桶，零漏计、零混入 PNG 旁路
    if fmt == "JPEG":
        _pf.prof_record(_pf.ST_JPEG_PROBE, t_pr1 - t_pr0, len(data), 0)
        if _orient != 1:
            _pf.route_bump("jpeg_exif_non1")
        if data[-2:] != b"\xff\xd9":
            _pf.route_bump("jpeg_missing_eoi")
        raw_flag = _reduced_flag(w, h, False)
        if raw_flag == cv2.IMREAD_COLOR:
            _pf.route_bump("jpeg_scale_1_1")
        elif raw_flag == cv2.IMREAD_REDUCED_COLOR_2:
            _pf.route_bump("jpeg_scale_1_2")
        elif raw_flag == cv2.IMREAD_REDUCED_COLOR_4:
            _pf.route_bump("jpeg_scale_1_4")
        elif raw_flag == cv2.IMREAD_REDUCED_COLOR_8:
            _pf.route_bump("jpeg_scale_1_8")
        flag, swap = _flag_maybe_rgb(raw_flag, False)
        t_im0 = _pf.prof_now()
        try:
            arr = cv2.imdecode(np.frombuffer(data, np.uint8), flag)
        except Exception:  # noqa: BLE001
            arr = None
        t_im1 = _pf.prof_now()
        _pf.prof_record(_pf.ST_JPEG_IMDECODE, t_im1 - t_im0, len(data),
                        arr.nbytes if arr is not None else 0)
        if arr is not None:
            if swap:
                t_sw0 = _pf.prof_now()
                arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
                _pf.prof_record(_pf.ST_JPEG_BGR_TO_RGB, _pf.prof_now() - t_sw0,
                                arr.nbytes, arr.nbytes)
            _pf.prof_record(_pf.ST_JPEG_DECODE, _pf.prof_now() - t_pr0,
                            len(data), arr.nbytes)
            _pf.route_bump("jpeg_cv2_ok")
            return arr
        t_pil0 = _pf.prof_now()
        arr = _pil_decoded(data, gray=False)
        t_pil1 = _pf.prof_now()
        _pf.prof_record(_pf.ST_JPEG_PIL_FALLBACK, t_pil1 - t_pil0, len(data),
                        arr.nbytes if arr is not None else 0)
        _pf.prof_record(_pf.ST_JPEG_DECODE, t_pil1 - t_pr0, len(data),
                        arr.nbytes if arr is not None else 0)
        if arr is not None:
            _pf.route_bump("jpeg_pil_fallback")
        else:
            _pf.route_bump("jpeg_decode_fail")
        return arr

    stage = _pf.ST_OTHER_DECODE
    arr = _decode_opencv(data, gray=False, probe=probe)
    if arr is not None:
        _pf.prof_record(stage, _pf.prof_now() - t_pr0, len(data), arr.nbytes)
        _pf.route_bump("other_fmt_ok")
        return arr
    arr = _pil_decoded(data, gray=False)
    _pf.prof_record(stage, _pf.prof_now() - t_pr0, len(data),
                    arr.nbytes if arr is not None else 0)
    if arr is not None:
        _pf.route_bump("other_fmt_ok")
    return arr


def load_gray(path: str) -> Optional[np.ndarray]:
    """路径 -> 灰度 uint8 数组（粗筛用，内部单次读盘）。"""
    data = read_bytes(path)
    return decode_gray(data) if data is not None else None


def load_rgb(path: str) -> Optional[np.ndarray]:
    """路径 -> RGB uint8 数组（ResNet 精排用，内部单次读盘）。"""
    data = read_bytes(path)
    return decode_rgb(data) if data is not None else None


def is_valid_image(path: str) -> bool:
    """轻量校验：能否被解码（用于索引前的预筛）。"""
    im = _safe_open(path)
    return im is not None


def human_bytes(n: float) -> str:
    """把字节数显示成友好单位。"""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return f"{n:.1f} TB"


def image_bytes_summary(image_paths: List[str]) -> int:
    """所有图片文件字节数合计（粗略内存预估用）。"""
    total = 0
    for p in image_paths:
        try:
            total += os.path.getsize(p)
        except OSError:
            pass
    return total

