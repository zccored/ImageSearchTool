# -*- coding: utf-8 -*-
"""Step 4c: Single-core JPEG sub-stage split + ceiling benchmark (pinned to P-core CPU 0, 2 warm + 7 timed)."""
import ctypes
import io
import json
import os
import statistics as st
import sys
import time

import cv2
import imagecodecs
import numpy as np
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

REPO = r"D:\code\新的代码\全栈图库管理器 v3.2bata\image-search"
SCRATCH = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
sys.path.insert(0, SCRATCH)

from hybrid_search import io_utils as iu, png_fast
from verify_s0b_correctness import build_and_load_wrapper, J1Decoder, j0b_fast_probe_cv2, j2_pil_draft_dct, tier_denom


def pin_cpu0():
    k32 = ctypes.windll.kernel32
    k32.SetThreadAffinityMask(k32.GetCurrentThread(), ctypes.c_size_t(1))
    k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00000080)  # HIGH_PRIORITY_CLASS


def bench_candidate(name, items, blobs, fn, warm=2, passes=7, tot_in_bytes=0, tot_out_px=0):
    ts = []
    for p in range(warm + passes):
        t0 = time.perf_counter()
        for it, data in zip(items, blobs):
            fn(it, data)
        t1 = time.perf_counter()
        if p >= warm:
            ts.append(t1 - t0)
    ts.sort()
    med = ts[len(ts) // 2]
    p90 = ts[int((len(ts) - 1) * 0.9)]
    mx = ts[-1]
    return {
        "name": name,
        "n": len(items),
        "passes": passes,
        "med_s": round(med, 6),
        "p90_s": round(p90, 6),
        "max_s": round(mx, 6),
        "ms_per_img": round(med * 1000.0 / max(len(items), 1), 3),
        "in_mb_s": round((tot_in_bytes / 1024**2) / med, 2) if tot_in_bytes else 0.0,
        "out_mp_s": round((tot_out_px / 1e6) / med, 2) if tot_out_px else 0.0,
    }


def main():
    pin_cpu0()
    archive_s0b = open(os.path.join(SCRATCH, "current_s0b_archive.txt"), "r", encoding="utf-8").read().strip()
    iu.set_png_decoder("libdeflate", silence_noise=True)

    s_man = json.load(open(os.path.join(archive_s0b, "sample_manifest.json"), "r", encoding="utf-8"))
    items = s_man["items"]
    blobs = [open(it["path"], "rb").read() for it in items]
    tot_in = sum(len(b) for b in blobs)

    # 1. Measure sub-stage split of current J0_cv2_current across ALL 300 and PER TIER via C open-loop stages 25..28
    print("=== [1/3] Sub-stage split of J0_cv2_current (N=300, C open-loop stages 25..28) ===")
    png_fast.prof_configure(False)
    # Warm once
    probes = [iu._probe(b) for b in blobs]
    out_px_list = []
    for pr in probes:
        w, h = pr[1]
        d = tier_denom(w, h)
        out_px_list.append(((w + d - 1) // d) * ((h + d - 1) // d))
    tot_out_px = sum(out_px_list)

    def run_substage_split(idxs):
        png_fast.prof_reset()
        png_fast.prof_configure(True)
        for i in idxs:
            _ = iu.decode_rgb(blobs[i])
        snap = png_fast.prof_snapshot()["stages"]
        rc = png_fast.route_stats()
        png_fast.prof_configure(False)
        j_tot = snap["JPEG_DECODE"]["total_s"]
        out = {
            "n": len(idxs),
            "JPEG_DECODE_s": round(j_tot, 6),
            "JPEG_PROBE_s": round(snap["JPEG_PROBE"]["total_s"], 6),
            "JPEG_IMDECODE_s": round(snap["JPEG_IMDECODE"]["total_s"], 6),
            "JPEG_BGR_TO_RGB_s": round(snap["JPEG_BGR_TO_RGB"]["total_s"], 6),
            "JPEG_PIL_FALLBACK_s": round(snap["JPEG_PIL_FALLBACK"]["total_s"], 6),
            "route_counts": rc,
        }
        for k in ("JPEG_PROBE", "JPEG_IMDECODE", "JPEG_BGR_TO_RGB", "JPEG_PIL_FALLBACK"):
            out[k + "_pct"] = round(snap[k]["total_s"] / max(j_tot, 1e-9) * 100.0, 2)
        return out

    all_split = run_substage_split(list(range(len(items))))
    print("  ALL N=300:", json.dumps(all_split, ensure_ascii=False))
    tier_splits = {}
    for t in ("1/1", "1/2", "1/4", "1/8"):
        t_idxs = [i for i, it in enumerate(items) if it["tier"] == t]
        if t_idxs:
            ts_obj = run_substage_split(t_idxs)
            tier_splits[t] = ts_obj
            print(f"  TIER {t} (n={len(t_idxs):3d}): total={ts_obj['JPEG_DECODE_s']:.4f}s | probe={ts_obj['JPEG_PROBE_pct']:4.2f}% | imdec={ts_obj['JPEG_IMDECODE_pct']:5.2f}% | bgr2rgb={ts_obj['JPEG_BGR_TO_RGB_pct']:4.2f}% | pil_fb={ts_obj['JPEG_PIL_FALLBACK_pct']:4.2f}%")

    # 2. Single-core end-to-end bytes -> RGB comparison (N=300, pinned CPU 0, 2 warm + 7 timed)
    print("\n=== [2/3] Single-Core Comparison on N=300 Real JPEGs (2 warm + 7 timed, CPU 0) ===")
    lib = build_and_load_wrapper()
    dec_persist = J1Decoder(lib, per_call=False)
    dec_percall = J1Decoder(lib, per_call=True)

    probe_map = {it["path"]: pr for it, pr in zip(items, probes)}

    def fn_j0_cur(it, d):
        return iu.decode_rgb(d)

    def fn_j0_imdec_only(it, d):
        pr = probe_map[it["path"]]
        w, h = pr[1]
        flag, swap = iu._flag_maybe_rgb(iu._reduced_flag(w, h, False), False)
        a = cv2.imdecode(np.frombuffer(d, np.uint8), flag)
        if swap and a is not None:
            a = cv2.cvtColor(a, cv2.COLOR_BGR2RGB)
        return a

    def fn_j0b(it, d):
        return j0b_fast_probe_cv2(lib, d)[0]

    def fn_j1_persist(it, d):
        arr, _ = dec_persist.decode(d, return_copy=True)
        if arr is None:
            return iu.decode_rgb(d)
        return arr

    def fn_j1_persist_nocopy(it, d):
        arr, _ = dec_persist.decode(d, return_copy=False)
        if arr is None:
            return iu.decode_rgb(d)
        return arr

    def fn_j1_percall(it, d):
        arr, _ = dec_percall.decode(d, return_copy=True)
        if arr is None:
            return iu.decode_rgb(d)
        return arr

    def fn_j2_pil_draft(it, d):
        arr, _ = j2_pil_draft_dct(d)
        if arr is None:
            return iu.decode_rgb(d)
        return arr

    all_results = []
    for name, fn in [
        ("J0_cv2_current", fn_j0_cur),
        ("J0_cv2_imdecode_only", fn_j0_imdec_only),
        ("J0b_fast_probe_cv2", fn_j0b),
        ("J1_c_persistent_jpeg8_303", fn_j1_persist),
        ("J1_c_persist_nocopy_diag", fn_j1_persist_nocopy),
        ("J1_per_call_init_destroy_diag", fn_j1_percall),
        ("J2_pil_draft_dct", fn_j2_pil_draft),
    ]:
        res = bench_candidate(name, items, blobs, fn, warm=2, passes=7, tot_in_bytes=tot_in, tot_out_px=tot_out_px)
        all_results.append(res)
        print(f"  {name:<32} med={res['med_s']:.4f}s  p90={res['p90_s']:.4f}  {res['ms_per_img']:6.2f}ms/img  in={res['in_mb_s']:6.1f}MB/s  out={res['out_mp_s']:6.1f}MP/s")

    j0_med = all_results[0]["med_s"]
    for r in all_results:
        r["speedup_vs_j0_pct"] = round((j0_med / r["med_s"] - 1.0) * 100.0, 2)

    # 3. Tier 1/1 only kernel comparison (libjpeg-turbo 3.0.3 vs 3.2.0 vs mozjpeg 4.1.5 vs torchvision CPU/CUDA nvjpeg)
    print("\n=== [3/3] Tier 1/1 Only Kernel Comparison (<=2560px) ===")
    t1_idxs = [i for i, it in enumerate(items) if it["tier"] == "1/1"]
    t1_items = [items[i] for i in t1_idxs]
    t1_blobs = [blobs[i] for i in t1_idxs]
    t1_in = sum(len(b) for b in t1_blobs)
    t1_out_px = sum(out_px_list[i] for i in t1_idxs)

    t1_results = []
    t1_candidates = [
        ("J0_cv2_current_t1", fn_j0_cur),
        ("J1_c_persistent_jpeg8_303_t1", fn_j1_persist),
        ("J3_ic_jpeg8_320_t1", lambda it, d: imagecodecs.jpeg8_decode(d, outcolorspace="RGB")),
        ("J4_ic_mozjpeg_415_t1", lambda it, d: imagecodecs.mozjpeg_decode(d, outcolorspace="RGB")),
    ]
    # Add torchvision CPU & CUDA nvjpeg diagnostic if available
    try:
        import torch, torchvision.io as tvio
        def fn_tv_cpu(it, d):
            t = torch.frombuffer(bytearray(d), dtype=torch.uint8)
            return tvio.decode_jpeg(t, mode=tvio.ImageReadMode.RGB, device="cpu")
        t1_candidates.append(("J5_tv_cpu_jpeg8_303_t1", fn_tv_cpu))
        if torch.cuda.is_available():
            # test one first to ensure nvjpeg works on this build
            try:
                _ = tvio.decode_jpeg(torch.frombuffer(bytearray(t1_blobs[0]), dtype=torch.uint8), mode=tvio.ImageReadMode.RGB, device="cuda")
                def fn_tv_nvjpeg(it, d):
                    t = torch.frombuffer(bytearray(d), dtype=torch.uint8)
                    return tvio.decode_jpeg(t, mode=tvio.ImageReadMode.RGB, device="cuda")
                t1_candidates.append(("J5_tv_nvjpeg_cuda_t1_diag", fn_tv_nvjpeg))
            except Exception as e:
                print(f"  [nvjpeg unavailable]: {e!r}")
    except Exception as e:
        print(f"  [torchvision.io unavailable]: {e!r}")

    for name, fn in t1_candidates:
        try:
            res = bench_candidate(name, t1_items, t1_blobs, fn, warm=2, passes=7, tot_in_bytes=t1_in, tot_out_px=t1_out_px)
            t1_results.append(res)
            print(f"  {name:<32} med={res['med_s']:.4f}s  {res['ms_per_img']:6.2f}ms/img  in={res['in_mb_s']:6.1f}MB/s  out={res['out_mp_s']:6.1f}MP/s")
        except Exception as e:
            print(f"  {name:<32} FAILED: {e!r}")
            t1_results.append({"name": name, "error": repr(e)})

    if t1_results and "med_s" in t1_results[0]:
        t1_j0 = t1_results[0]["med_s"]
        for r in t1_results:
            if "med_s" in r:
                r["speedup_vs_j0_t1_pct"] = round((t1_j0 / r["med_s"] - 1.0) * 100.0, 2)

    # Also compute paired per-image ratio (J0_cv2_current / J1_c_persistent_jpeg8_303) per tier
    print("\n=== Paired Per-Image Ratio (J0_cv2_current / J1_c_persistent_jpeg8_303) ===")
    paired = {}
    for t in ("1/1", "1/2", "1/4", "1/8"):
        ratios = []
        for it, d in zip(items, blobs):
            if it["tier"] != t:
                continue
            t0 = time.perf_counter(); _ = iu.decode_rgb(d); dt0 = time.perf_counter() - t0
            t1 = time.perf_counter(); _ = fn_j1_persist(it, d); dt1 = time.perf_counter() - t1
            if dt1 > 0:
                ratios.append(dt0 / dt1)
        if ratios:
            paired[t] = {"n": len(ratios), "median_ratio": round(st.median(ratios), 4), "pct_gain": round((st.median(ratios) - 1.0) * 100.0, 2)}
            print(f"  Tier {t}: n={len(ratios):3d} median={paired[t]['median_ratio']:.4f}x ({paired[t]['pct_gain']:+.2f}%)")

    dec_persist.close()
    dec_percall.close()

    out = {
        "n_samples": len(items),
        "total_in_bytes": tot_in,
        "total_out_px": tot_out_px,
        "substage_split_all": all_split,
        "substage_split_by_tier": tier_splits,
        "all_300_results": all_results,
        "tier_1_1_results": t1_results,
        "paired_ratio_j0_over_j1_by_tier": paired,
    }
    out_p = os.path.join(archive_s0b, "single_core_results.json")
    with open(out_p, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(f"\nSaved single_core_results.json: {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
