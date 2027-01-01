# -*- coding: utf-8 -*-
"""Step 4b: Compile s0b_jpeg8_persistent.dll, run j8_selftest(), and run 5-part JPEG correctness gate."""
import ctypes
import io
import json
import os
import random
import subprocess
import sys
import threading
import time
import warnings

import cv2
import imagecodecs
import numpy as np
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

REPO = r"D:\code\新的代码\全栈图库管理器 v3.2bata\image-search"
SCRATCH = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)

from hybrid_search import io_utils as iu

J8_DLL_PATH = r"C:\Users\zc_cored\AppData\Local\Programs\Python\Python312\Lib\site-packages\torchvision\jpeg8.dll"
WRAPPER_C = os.path.join(SCRATCH, "s0b_jpeg8_persistent.c")
WRAPPER_DLL = os.path.join(SCRATCH, "s0b_jpeg8_persistent.dll")

_TARGET = 2048


def tier_denom(w: int, h: int) -> int:
    ms = max(w, h)
    if ms <= _TARGET * 1.25:
        return 1
    if ms <= _TARGET * 2.5:
        return 2
    if ms <= _TARGET * 5.0:
        return 4
    return 8


def build_and_load_wrapper():
    cmd = ["gcc", "-O3", "-shared", "-o", WRAPPER_DLL, WRAPPER_C]
    print("Compiling wrapper:", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        print("GCC ERR:", r.stderr.decode("utf-8", "replace"))
        raise RuntimeError(f"gcc failed rc={r.returncode}")
    # Check DLL imports (must not require libgcc_s_seh-1.dll)
    r2 = subprocess.run([r"C:\mingw64\bin\objdump.exe", "-p", WRAPPER_DLL], capture_output=True)
    deps = [ln.strip() for ln in r2.stdout.decode("utf-8", "replace").splitlines() if "DLL Name:" in ln]
    print("Wrapper DLL deps:", deps)
    global _LAST_DEPS
    _LAST_DEPS = deps

    lib = ctypes.CDLL(WRAPPER_DLL)
    lib.j8_load.argtypes = [ctypes.c_char_p]
    lib.j8_load.restype = ctypes.c_int
    lib.j8_alloc_handle.argtypes = []
    lib.j8_alloc_handle.restype = ctypes.c_void_p
    lib.j8_free_handle.argtypes = [ctypes.c_void_p]
    lib.j8_free_handle.restype = None
    lib.j8_fast_probe.argtypes = [
        ctypes.c_char_p, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.j8_fast_probe.restype = ctypes.c_int
    lib.j8_decode_rgb.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.c_int, ctypes.POINTER(ctypes.c_int),
    ]
    lib.j8_decode_rgb.restype = ctypes.c_int
    lib.j8_query_scaled_size.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.j8_query_scaled_size.restype = ctypes.c_int
    rc = lib.j8_load(J8_DLL_PATH.encode("utf-8"))
    if rc != 0:
        raise RuntimeError(f"j8_load failed rc={rc}")
    return lib


class J1Decoder:
    def __init__(self, lib, per_call=False):
        self.lib = lib
        self.per_call = per_call
        self.hp = None if per_call else lib.j8_alloc_handle()
        if not per_call and not self.hp:
            raise RuntimeError("j8_alloc_handle returned NULL")
        # Initial reusable 24 MB output buffer (grows on demand for huge images)
        self.buf = np.empty(24 * 1024 * 1024, dtype=np.uint8)
        self.ow = ctypes.c_int()
        self.oh = ctypes.c_int()
        self.reason = ctypes.c_int()

    def close(self):
        if self.hp:
            self.lib.j8_free_handle(self.hp)
            self.hp = None

    def decode(self, data: bytes, return_copy: bool = True):
        # Returns (arr|None, reason_code) where reason==0 is J1 direct, reason!=0 means fallback to cv2
        rc = self.lib.j8_decode_rgb(
            self.hp, data, len(data),
            self.buf.ctypes.data_as(ctypes.c_void_p), self.buf.nbytes,
            ctypes.byref(self.ow), ctypes.byref(self.oh),
            1 if self.per_call else 0, ctypes.byref(self.reason),
        )
        if rc == 2:
            need = int(self.ow.value) * int(self.oh.value) * 3
            if need <= 0 or need > (1 << 30):
                return None, 24
            self.buf = np.empty(need, dtype=np.uint8)
            rc = self.lib.j8_decode_rgb(
                self.hp, data, len(data),
                self.buf.ctypes.data_as(ctypes.c_void_p), self.buf.nbytes,
                ctypes.byref(self.ow), ctypes.byref(self.oh),
                1 if self.per_call else 0, ctypes.byref(self.reason),
            )
        if rc != 0:
            return None, int(self.reason.value)
        n = int(self.ow.value) * int(self.oh.value) * 3
        view = self.buf[:n].reshape((int(self.oh.value), int(self.ow.value), 3))
        return (view.copy() if return_copy else view), 0


def j0b_fast_probe_cv2(lib, data: bytes):
    pw = ctypes.c_int()
    ph = ctypes.c_int()
    po = ctypes.c_int()
    if lib.j8_fast_probe(data, len(data), ctypes.byref(pw), ctypes.byref(ph), ctypes.byref(po)) != 0:
        return iu.decode_rgb(data), "fb_probe"
    w, h, orient = pw.value, ph.value, po.value
    if w * h > Image.MAX_IMAGE_PIXELS:
        return None, "toobig"
    raw_flag = iu._reduced_flag(w, h, False)
    flag, swap = iu._flag_maybe_rgb(raw_flag, False)
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), flag)
    if arr is None:
        return iu._pil_decoded(data, gray=False), "fb_pil"
    if swap:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    return arr, "ok"


def j2_pil_draft_dct(data: bytes):
    if data[-2:] != b"\xff\xd9":
        return None, "fb_eoi"
    try:
        with Image.open(io.BytesIO(data)) as im:
            try:
                orient = int(im.getexif().get(0x0112, 1))
            except Exception:
                orient = 1
            if orient != 1:
                return None, "fb_exif"
            w, h = im.size
            denom = tier_denom(w, h)
            if denom > 1:
                tw = max(1, (w + denom - 1) // denom)
                th = max(1, (h + denom - 1) // denom)
                im.draft("RGB", (tw, th))
            if im.mode != "RGB":
                im = im.convert("RGB")
            return np.asarray(im, dtype=np.uint8), "ok"
    except Exception:
        return None, "fb_exc"


def j8_selftest(lib, dec: J1Decoder):
    print("\n=== j8_selftest (ABI offset & bit-exact check) ===")
    rng = np.random.default_rng(123)
    cases = []
    # Asymmetric sizes to catch swapped width/height offsets
    rgb37 = (rng.random((23, 37, 3)) * 255).astype(np.uint8)
    for subs, tag in ((0, "37x23_444"), (2, "37x23_420")):
        b = io.BytesIO()
        Image.fromarray(rgb37).save(b, "JPEG", quality=92, subsampling=subs)
        cases.append((tag, b.getvalue(), cv2.IMREAD_COLOR_RGB, (23, 37, 3)))
    g37 = (rng.random((23, 37)) * 255).astype(np.uint8)
    b = io.BytesIO()
    Image.fromarray(g37).save(b, "JPEG", quality=92)
    cases.append(("37x23_gray", b.getvalue(), cv2.IMREAD_COLOR_RGB, (23, 37, 3)))
    big = (rng.random((2000, 3000, 3)) * 255).astype(np.uint8)
    b = io.BytesIO()
    Image.fromarray(big).save(b, "JPEG", quality=85, subsampling=0)
    cases.append(("3000x2000_half", b.getvalue(), cv2.IMREAD_REDUCED_COLOR_2, (1000, 1500, 3)))

    for tag, jb, flag, exp_shape in cases:
        ref = cv2.imdecode(np.frombuffer(jb, np.uint8), flag)
        if flag != cv2.IMREAD_COLOR_RGB:
            ref = cv2.cvtColor(ref, cv2.COLOR_BGR2RGB)
        got, rsn = dec.decode(jb, return_copy=True)
        assert got is not None, f"selftest {tag} returned None reason={rsn}"
        assert got.shape == exp_shape == ref.shape, f"selftest {tag} shape got={got.shape} ref={ref.shape} exp={exp_shape}"
        same = np.array_equal(got, ref)
        maxd = int(np.max(np.abs(got.astype(np.int16) - ref.astype(np.int16))))
        print(f"  {tag:<18} shape={got.shape} reason={rsn} bit_eq={same} max_diff={maxd}")
        assert same, f"selftest {tag} bit mismatch max_diff={maxd}"
    print("  j8_selftest PASSED (4/4 exact)")


def main():
    archive_s0b = open(os.path.join(SCRATCH, "current_s0b_archive.txt"), "r", encoding="utf-8").read().strip()
    iu.set_png_decoder("libdeflate", silence_noise=True)
    lib = build_and_load_wrapper()
    dec = J1Decoder(lib, per_call=False)
    try:
        j8_selftest(lib, dec)

        s_man = json.load(open(os.path.join(archive_s0b, "sample_manifest.json"), "r", encoding="utf-8"))
        anom_man = json.load(open(os.path.join(archive_s0b, "real_anomaly_manifest.json"), "r", encoding="utf-8"))

        # (a) N=300 real JPEGs + all real anomalies
        print(f"\n=== (a) N={len(s_man['items'])} Stratified Real JPEGs + {len(anom_man['items'])} Real Anomalies ===")
        stats = {k: {"hit": 0, "fb": 0, "ok": 0, "mismatch": 0, "max_diff": 0, "fb_reasons": {}}
                 for k in ("J0b_fast_probe_cv2", "J1_persistent_jpeg8", "J2_pil_draft_dct", "J3_ic_jpeg8_320_t1", "J4_ic_mozjpeg_415_t1")}
        for it in s_man["items"]:
            data = open(it["path"], "rb").read()
            ref = iu.decode_rgb(data)
            denom = tier_denom(it["w"], it["h"])

            # J0b
            a0, r0 = j0b_fast_probe_cv2(lib, data)
            s = stats["J0b_fast_probe_cv2"]
            if r0 == "ok":
                s["hit"] += 1
            else:
                s["fb"] += 1
            if (ref is None and a0 is None) or (ref is not None and a0 is not None and ref.shape == a0.shape and np.array_equal(ref, a0)):
                s["ok"] += 1
            else:
                s["mismatch"] += 1

            # J1
            a1, r1 = dec.decode(data, return_copy=True)
            s = stats["J1_persistent_jpeg8"]
            if a1 is None:
                s["fb"] += 1
                s["fb_reasons"][str(r1)] = s["fb_reasons"].get(str(r1), 0) + 1
                s["ok"] += 1  # fallback delegates to cv2
            else:
                s["hit"] += 1
                if ref is not None and ref.shape == a1.shape and np.array_equal(ref, a1):
                    s["ok"] += 1
                else:
                    s["mismatch"] += 1
                    if ref is not None and ref.shape == a1.shape:
                        s["max_diff"] = max(s["max_diff"], int(np.max(np.abs(ref.astype(np.int16) - a1.astype(np.int16)))))

            # J2 Pillow draft
            a2, r2 = j2_pil_draft_dct(data)
            s = stats["J2_pil_draft_dct"]
            if a2 is None:
                s["fb"] += 1
                s["fb_reasons"][r2] = s["fb_reasons"].get(r2, 0) + 1
                s["ok"] += 1
            else:
                s["hit"] += 1
                if ref is not None and ref.shape == a2.shape and np.array_equal(ref, a2):
                    s["ok"] += 1
                else:
                    s["mismatch"] += 1
                    if ref is not None and ref.shape == a2.shape:
                        s["max_diff"] = max(s["max_diff"], int(np.max(np.abs(ref.astype(np.int16) - a2.astype(np.int16)))))

            # J3 & J4 (tier 1/1 only for apples-to-apples)
            if denom == 1:
                for nm, fn in (("J3_ic_jpeg8_320_t1", lambda d: imagecodecs.jpeg8_decode(d, outcolorspace="RGB")),
                               ("J4_ic_mozjpeg_415_t1", lambda d: imagecodecs.mozjpeg_decode(d, outcolorspace="RGB"))):
                    s = stats[nm]
                    try:
                        ax = fn(data)
                        if ax.ndim == 2:
                            ax = np.repeat(ax[:, :, None], 3, axis=2)
                        s["hit"] += 1
                        if ref is not None and ref.shape == ax.shape and np.array_equal(ref, ax):
                            s["ok"] += 1
                        else:
                            s["mismatch"] += 1
                            if ref is not None and ref.shape == ax.shape:
                                s["max_diff"] = max(s["max_diff"], int(np.max(np.abs(ref.astype(np.int16) - ax.astype(np.int16)))))
                    except Exception:
                        s["fb"] += 1
                        s["ok"] += 1

        # Real anomalies (missing EOI, unparsed SOF, CMYK) tested specifically on J1
        anom_j1 = {"total": len(anom_man["items"]), "cv2_ok": 0, "cv2_none": 0, "j1_hit": 0, "j1_fb": 0, "j1_mismatch": 0, "j1_cv2_none_j1_decoded": 0, "fb_reasons": {}}
        for it in anom_man["items"]:
            try:
                data = open(it["path"], "rb").read()
            except OSError:
                continue
            ref = iu.decode_rgb(data)
            if ref is not None:
                anom_j1["cv2_ok"] += 1
            else:
                anom_j1["cv2_none"] += 1
            a1, r1 = dec.decode(data, return_copy=True)
            if a1 is None:
                anom_j1["j1_fb"] += 1
                anom_j1["fb_reasons"][str(r1)] = anom_j1["fb_reasons"].get(str(r1), 0) + 1
            else:
                anom_j1["j1_hit"] += 1
                if ref is None:
                    anom_j1["j1_cv2_none_j1_decoded"] += 1
                elif ref.shape != a1.shape or not np.array_equal(ref, a1):
                    anom_j1["j1_mismatch"] += 1

        for k, v in stats.items():
            print(f"  {k:<22} hit={v['hit']:<3} fb={v['fb']:<3} ok={v['ok']:<3} mismatch={v['mismatch']:<3} max_diff={v['max_diff']} fb_reasons={v['fb_reasons']}")
        print(f"  Real anomalies J1: {anom_j1}")

        # (b) Synthetic matrix (progressive, gray, 4:4:4/4:2:2/4:2:0, tiny 1..17, CMYK, all 4 tiers)
        print("\n=== (b) Synthetic Format Matrix (J1) ===")
        rng = np.random.default_rng(7)
        synth_cases = []
        for side in (300, 2600, 5400, 11000):
            base = (rng.random((side, side, 3)) * 255).astype(np.uint8)
            for kw, tag in (({"quality": 90, "subsampling": 0}, "base_444"),
                            ({"quality": 90, "subsampling": 1}, "base_422"),
                            ({"quality": 90, "subsampling": 2}, "base_420"),
                            ({"quality": 88, "progressive": True, "subsampling": 2}, "prog_420")):
                buf = io.BytesIO()
                Image.fromarray(base).save(buf, "JPEG", **kw)
                synth_cases.append((f"{side}_{tag}", buf.getvalue()))
            g = (rng.random((side, side)) * 255).astype(np.uint8)
            buf = io.BytesIO()
            Image.fromarray(g).save(buf, "JPEG", quality=90)
            synth_cases.append((f"{side}_gray", buf.getvalue()))
        for side in (1, 2, 8, 17):
            buf = io.BytesIO()
            Image.fromarray((rng.random((side, side, 3)) * 255).astype(np.uint8)).save(buf, "JPEG")
            synth_cases.append((f"{side}_tiny", buf.getvalue()))
        buf = io.BytesIO()
        Image.fromarray((rng.random((600, 600, 4)) * 255).astype(np.uint8), "CMYK").save(buf, "JPEG", quality=90)
        synth_cases.append(("600_CMYK", buf.getvalue()))

        b_hit = b_fb = b_mis = 0
        b_detail = []
        for tag, jb in synth_cases:
            ref = iu.decode_rgb(jb)
            a1, r1 = dec.decode(jb, return_copy=True)
            if a1 is None:
                b_fb += 1
                b_detail.append({"case": tag, "res": "fb_cv2", "reason": r1})
            elif ref is not None and ref.shape == a1.shape and np.array_equal(ref, a1):
                b_hit += 1
                b_detail.append({"case": tag, "res": "exact", "shape": list(a1.shape)})
            else:
                b_mis += 1
                md = int(np.max(np.abs(ref.astype(np.int16) - a1.astype(np.int16)))) if (ref is not None and ref.shape == a1.shape) else -1
                b_detail.append({"case": tag, "res": "mismatch", "max_diff": md})
        print(f"  Synthetic matrix ({len(synth_cases)}): hit_exact={b_hit}, fb_cv2={b_fb}, mismatch={b_mis}")
        for x in b_detail:
            if x["res"] != "exact":
                print("   ", x)

        # (c) EXIF orientation 1..8
        print("\n=== (c) EXIF Orientation 1..8 (J1) ===")
        c_mis = 0
        c_detail = []
        base_ex = (rng.random((600, 900, 3)) * 255).astype(np.uint8)
        for orient in range(1, 9):
            ex = Image.Exif()
            ex[0x0112] = orient
            buf = io.BytesIO()
            Image.fromarray(base_ex).save(buf, "JPEG", quality=90, exif=ex.tobytes())
            jb = buf.getvalue()
            ref = iu.decode_rgb(jb)
            a1, r1 = dec.decode(jb, return_copy=True)
            if orient == 1:
                ok = a1 is not None and ref is not None and np.array_equal(a1, ref)
                if not ok:
                    c_mis += 1
                c_detail.append({"orient": orient, "res": "exact" if ok else "mismatch", "reason": r1})
            else:
                ok = (a1 is None)
                if not ok:
                    c_mis += 1
                c_detail.append({"orient": orient, "res": "fb_cv2" if ok else "UNEXPECTED_NO_FB", "reason": r1})
        print(f"  EXIF 1..8: mismatches={c_mis} details={c_detail}")

        # (d) 12 truncated/corrupt byte cases
        print("\n=== (d) 12 Truncated / Corrupt Byte Cases (J1) ===")
        good = synth_cases[2][1]  # 300_base_420
        weird = [
            ("empty", b""), ("non_image", b"this is not an image"),
            ("soi_only", b"\xff\xd8"), ("prefix_200B", good[:200]),
            ("jpeg_hdr_png", good[:2] + b"\x89PNG\r\n\x1a\n" + good[10:]),
            ("drop_last_1B", good[:-1]), ("drop_last_2B", good[:-2]),
            ("trunc_95pct", good[:int(len(good) * 0.95)]),
            ("trunc_80pct", good[:int(len(good) * 0.80)]),
            ("trunc_50pct", good[:int(len(good) * 0.50)]),
            ("bitflip_mid", good[:len(good) // 2] + bytes([good[len(good) // 2] ^ 0xFF]) + good[len(good) // 2 + 1:]),
            ("zeroed_entropy", good[:len(good) // 3] + bytes(len(good) // 3)),
        ]
        d_bad = 0
        d_detail = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for tag, wb in weird:
                ref = iu.decode_rgb(wb)
                a1, r1 = dec.decode(wb, return_copy=True)
                if a1 is None:
                    d_detail.append({"case": tag, "cv2_ok": ref is not None, "j1": "fb_cv2", "reason": r1})
                elif ref is None:
                    d_bad += 1
                    d_detail.append({"case": tag, "cv2_ok": False, "j1": "DECODED_WHEN_CV2_NONE", "reason": r1})
                elif np.array_equal(ref, a1):
                    d_detail.append({"case": tag, "cv2_ok": True, "j1": "exact", "reason": r1})
                else:
                    d_bad += 1
                    d_detail.append({"case": tag, "cv2_ok": True, "j1": "MISMATCH", "reason": r1})
        print(f"  Corrupt/trunc (12): bad={d_bad}")
        for x in d_detail:
            print("   ", x)

        # (e) 20-thread stress test (300 x 4 = 1,200 decodes)
        print("\n=== (e) 20-Thread Stress Test (300 x 4 = 1,200 decodes) ===")
        blobs = [open(it["path"], "rb").read() for it in s_man["items"]]
        refs = [iu.decode_rgb(b) for b in blobs]
        tasks = list(range(len(blobs))) * 4
        idx_box = [0]
        lock = threading.Lock()
        e_errs = []

        def worker():
            wdec = J1Decoder(lib, per_call=False)
            try:
                while True:
                    with lock:
                        k = idx_box[0]
                        idx_box[0] += 1
                    if k >= len(tasks):
                        return
                    i = tasks[k]
                    a1, _ = wdec.decode(blobs[i], return_copy=True)
                    ref = refs[i]
                    if a1 is None:
                        continue
                    if ref is None or ref.shape != a1.shape or not np.array_equal(ref, a1):
                        with lock:
                            e_errs.append(i)
            finally:
                wdec.close()

        t0 = time.perf_counter()
        ths = [threading.Thread(target=worker, daemon=True) for _ in range(20)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        e_s = time.perf_counter() - t0
        print(f"  20-thread stress: 1200 decodes in {e_s:.2f}s, mismatches={len(e_errs)}")

        report = {
            "wrapper_dll": WRAPPER_DLL,
            "wrapper_deps": globals().get("_LAST_DEPS", []),
            "j8_dll": J8_DLL_PATH,
            "part_a_real_300": stats,
            "part_a_real_anomalies": anom_j1,
            "part_b_synthetic": {"total": len(synth_cases), "hit_exact": b_hit, "fb_cv2": b_fb, "mismatch": b_mis, "details": b_detail},
            "part_c_exif": {"mismatches": c_mis, "details": c_detail},
            "part_d_corrupt_trunc": {"total": len(weird), "bad": d_bad, "details": d_detail},
            "part_e_20t_stress": {"decodes": len(tasks), "elapsed_s": round(e_s, 3), "mismatches": len(e_errs)},
        }
        out_p = os.path.join(archive_s0b, "correctness_report.json")
        with open(out_p, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)
        print(f"\nSaved correctness_report.json: {out_p}")
        gate_a = (
            stats["J1_persistent_jpeg8"]["mismatch"] == 0
            and anom_j1["j1_mismatch"] == 0
            and anom_j1["j1_cv2_none_j1_decoded"] == 0
            and b_mis == 0
            and c_mis == 0
            and d_bad == 0
            and len(e_errs) == 0
        )
        print(f"GATE_A_J1_CORRECTNESS={'PASS' if gate_a else 'FAIL'}")
        return 0 if gate_a else 1
    finally:
        dec.close()


if __name__ == "__main__":
    raise SystemExit(main())
