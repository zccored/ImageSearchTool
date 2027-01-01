# -*- coding: utf-8 -*-
"""Step 5: 20-thread mixed PNG+JPEG build ABBA (N=600, 4 alternating rounds) with 29-stage C open-loop attribution."""
import ctypes
import json
import os
import random
import statistics as st
import subprocess
import sys
import threading
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

REPO = r"D:\code\新的代码\全栈图库管理器 v3.2bata\image-search"
SCRATCH = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)

from hybrid_search.io_utils import collect_images

GALLERY = r"F:\视频"


def build_mixed_600(archive_s0b: str):
    man_p = os.path.join(archive_s0b, "mixed_600_manifest.json")
    if os.path.exists(man_p):
        return json.load(open(man_p, "r", encoding="utf-8"))["paths"]
    all_p = collect_images(GALLERY, (".png", ".jpg", ".jpeg"), sort=True)
    pngs = [p for p in all_p if p.lower().endswith(".png")]
    jpgs = [p for p in all_p if p.lower().endswith((".jpg", ".jpeg"))]
    rng = random.Random(20270101)
    rng.shuffle(pngs)
    rng.shuffle(jpgs)
    # Match full-gallery ratio (~37.3% PNG / 62.7% JPEG => 224 PNG + 376 JPEG = 600)
    picked = pngs[:224] + jpgs[:376]
    rng.shuffle(picked)
    with open(man_p, "w", encoding="utf-8") as fh:
        json.dump({"seed": 20270101, "n_png": 224, "n_jpg": 376, "total": len(picked), "paths": picked}, fh, ensure_ascii=False, indent=2)
    return picked


def run_one_arm(man_path: str, prefix: str, prof_json: str, use_j1: bool):
    child_code = r"""
import ctypes, json, os, sys, threading, time, weakref, numpy as np, psutil
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, %r)
sys.path.insert(0, %r)

use_j1 = %s
prof_json = %r
prefix = %r
paths = json.load(open(%r, "r", encoding="utf-8"))["paths"]

from hybrid_search.config import Config
from hybrid_search import io_utils as iu, engine as eng_mod, png_fast
from verify_s0b_correctness import build_and_load_wrapper, J1Decoder

# Optional J1 monkey-patch strictly inside isolated benchmark subprocess (zero product code edits)
j1_state = {"hits": 0, "fbs": 0}
j1_lock = threading.Lock()
if use_j1:
    lib = build_and_load_wrapper()
    tl = threading.local()
    orig_decode = iu.decode_rgb

    def j1_decode_rgb(data):
        if data[:2] == b"\xff\xd8":
            prof = png_fast.prof_is_enabled()
            t0 = png_fast.prof_now() if prof else 0
            dec = getattr(tl, "dec", None)
            if dec is None:
                dec = J1Decoder(lib, per_call=False)
                weakref.finalize(threading.current_thread(), dec.close)
                tl.dec = dec
            arr, rsn = dec.decode(data, return_copy=True)
            if arr is not None:
                if prof:
                    dt = png_fast.prof_now() - t0
                    png_fast.prof_record(png_fast.ST_JPEG_IMDECODE, dt, len(data), arr.nbytes)
                    png_fast.prof_record(12, dt, len(data), arr.nbytes)  # ST_JPEG_DECODE
                    png_fast.route_bump("jpeg_cv2_ok")
                with j1_lock:
                    j1_state["hits"] += 1
                return arr
            with j1_lock:
                j1_state["fbs"] += 1
        return orig_decode(data)

    iu.decode_rgb = j1_decode_rgb

cfg = Config()
cfg.prep = "torch"
cfg.prep_batch = 8
cfg.png_decoder = "libdeflate"
cfg.prep_cache = False
cfg.fast_load = True

os.environ["IMAGE_SEARCH_C_PROF"] = "1"
os.environ["IMAGE_SEARCH_PROF_JSON"] = prof_json

proc = psutil.Process()
ct0 = proc.cpu_times()
mi0 = proc.memory_info()
t0 = time.perf_counter()
eng = eng_mod.HybridEngine(cfg)
n = eng.build(prefix, paths=paths, force=True)
wall_s = time.perf_counter() - t0
ct1 = proc.cpu_times()
mi1 = proc.memory_info()
cpu_s = (ct1.user - ct0.user) + (ct1.system - ct0.system)
pf_d = int(getattr(mi1, "num_page_faults", 0)) - int(getattr(mi0, "num_page_faults", 0))
rss_end = mi1.rss / 1024 / 1024
print(json.dumps({
    "use_j1": use_j1, "n": n, "wall_s": round(wall_s, 4),
    "cpu_s": round(cpu_s, 3), "avg_cores": round(cpu_s / max(wall_s, 1e-6), 2),
    "page_faults": pf_d, "rss_end_mb": round(rss_end, 1),
    "j1_hits": j1_state["hits"], "j1_fbs": j1_state["fbs"],
}, ensure_ascii=False))
""" % (REPO, SCRATCH, "True" if use_j1 else "False", prof_json, prefix, man_path)

    r = subprocess.run(["python", "-E", "-c", child_code], cwd=REPO, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"mixed arm use_j1={use_j1} failed rc={r.returncode}:\n{r.stderr.decode('utf-8','replace')}")
    lines = r.stdout.decode("utf-8", "replace").strip().splitlines()
    return json.loads(lines[-1])


def main():
    archive_s0b = open(os.path.join(SCRATCH, "current_s0b_archive.txt"), "r", encoding="utf-8").read().strip()
    out_dir = os.path.join(archive_s0b, "mixed_600_abba")
    os.makedirs(out_dir, exist_ok=True)
    build_mixed_600(archive_s0b)
    man_path = os.path.join(archive_s0b, "mixed_600_manifest.json")

    print("Running 4-round ABBA (cv2 -> J1, J1 -> cv2, cv2 -> J1, J1 -> cv2) on N=600 mixed PNG+JPEG...")
    runs = []
    dw, dc, dpng, djpeg = [], [], [], []
    pfx_cv2_0 = pfx_j1_0 = None
    for rnd in range(1, 5):
        order = [("cv2", False), ("j1", True)] if rnd % 2 == 1 else [("j1", True), ("cv2", False)]
        pair = {}
        for arm, use_j1 in order:
            pfx = os.path.join(out_dir, f"r{rnd}_{arm}", "gallery")
            pj = os.path.join(out_dir, f"r{rnd}_{arm}_prof.json")
            res = run_one_arm(man_path, pfx, pj, use_j1)
            rep = json.load(open(pj, "r", encoding="utf-8"))
            st_map = rep["stages"]
            res["arm"] = arm
            res["round"] = rnd
            res["build_wall_s"] = rep["build_wall_s"]
            res["JPEG_DECODE_s"] = st_map["JPEG_DECODE"]["total_s"]
            res["JPEG_PROBE_s"] = st_map["JPEG_PROBE"]["total_s"]
            res["JPEG_IMDECODE_s"] = st_map["JPEG_IMDECODE"]["total_s"]
            res["JPEG_BGR_TO_RGB_s"] = st_map["JPEG_BGR_TO_RGB"]["total_s"]
            res["PNG_INFLATE_s"] = st_map["PNG_INFLATE"]["total_s"]
            res["PNG_CV2_FALLBACK_s"] = st_map["PNG_CV2_FALLBACK"]["total_s"]
            res["UNFILTER_PAETH_s"] = st_map["UNFILTER_PAETH"]["total_s"]
            res["FILE_READ_s"] = st_map["FILE_READ"]["total_s"]
            res["PRE_DOWNSCALE_s"] = st_map["PRE_DOWNSCALE"]["total_s"]
            res["WORKER_TOTAL_s"] = st_map["WORKER_TOTAL"]["total_s"]
            res["prof_json"] = pj
            runs.append(res)
            pair[arm] = res
            print(f"  r{rnd} {arm:<3}: wall={res['build_wall_s']:6.3f}s  cpu={res['cpu_s']:6.2f}s  JPEG={res['JPEG_DECODE_s']:5.2f}s  PNG_inf={res['PNG_INFLATE_s']:5.2f}s  PNG_fb={res['PNG_CV2_FALLBACK_s']:5.2f}s  PAETH={res['UNFILTER_PAETH_s']:5.2f}s  j1_hit={res['j1_hits']}/fb={res['j1_fbs']}")
            if rnd == 1 and arm == "cv2":
                pfx_cv2_0 = pfx
            if rnd == 1 and arm == "j1":
                pfx_j1_0 = pfx
        cv, j1 = pair["cv2"], pair["j1"]
        dw.append((j1["build_wall_s"] - cv["build_wall_s"]) / cv["build_wall_s"] * 100.0)
        dc.append((j1["cpu_s"] - cv["cpu_s"]) / cv["cpu_s"] * 100.0)
        djpeg.append((j1["JPEG_DECODE_s"] - cv["JPEG_DECODE_s"]) / max(cv["JPEG_DECODE_s"], 1e-6) * 100.0)
        png_cv = cv["PNG_INFLATE_s"] + cv["PNG_CV2_FALLBACK_s"] + cv["UNFILTER_PAETH_s"]
        png_j1 = j1["PNG_INFLATE_s"] + j1["PNG_CV2_FALLBACK_s"] + j1["UNFILTER_PAETH_s"]
        dpng.append((png_j1 - png_cv) / max(png_cv, 1e-6) * 100.0)

    # Index array parity check on round 1
    p0 = list(np.load(pfx_cv2_0 + ".paths.npy", allow_pickle=True))
    p1 = list(np.load(pfx_j1_0 + ".paths.npy", allow_pickle=True))
    m0 = list(np.load(pfx_cv2_0 + ".md5s.npy", allow_pickle=True))
    m1 = list(np.load(pfx_j1_0 + ".md5s.npy", allow_pickle=True))
    fp0 = np.load(pfx_cv2_0 + ".fp.npy")
    fp1 = np.load(pfx_j1_0 + ".fp.npy")
    hu0 = np.load(pfx_cv2_0 + ".hu.npy")
    hu1 = np.load(pfx_j1_0 + ".hu.npy")
    f0 = np.load(pfx_cv2_0 + ".fine.npy")
    f1 = np.load(pfx_j1_0 + ".fine.npy")
    idx_check = {
        "n_cv2": len(p0), "n_j1": len(p1),
        "paths_eq": p0 == p1, "md5s_eq": m0 == m1,
        "fp_bit_diff": int(np.sum(fp0 != fp1)) if p0 == p1 else -1,
        "hu_max_diff": float(np.max(np.abs(hu0 - hu1))) if p0 == p1 else -1.0,
        "fine_cos_min": float(np.min(np.sum(f0 * f1, axis=1))) if p0 == p1 else -1.0,
    }
    print("\n=== Round 1 Index Parity ===", json.dumps(idx_check, ensure_ascii=False))
    print(f"=== ABBA Median (J1 vs cv2) ===")
    print(f"  Δbuild_wall_s : {st.median(dw):+.2f}%  rounds={[round(x,2) for x in dw]}")
    print(f"  Δcpu_s        : {st.median(dc):+.2f}%  rounds={[round(x,2) for x in dc]}")
    print(f"  ΔJPEG_DECODE  : {st.median(djpeg):+.2f}%  rounds={[round(x,2) for x in djpeg]}")
    print(f"  ΔPNG_core     : {st.median(dpng):+.2f}%  rounds={[round(x,2) for x in dpng]}")

    summary = {
        "n_mixed": 600, "n_png": 224, "n_jpg": 376, "rounds": 4,
        "delta_wall_pct_median": round(st.median(dw), 2),
        "delta_cpu_pct_median": round(st.median(dc), 2),
        "delta_jpeg_pct_median": round(st.median(djpeg), 2),
        "delta_png_core_pct_median": round(st.median(dpng), 2),
        "delta_wall_pct_rounds": [round(x, 2) for x in dw],
        "delta_cpu_pct_rounds": [round(x, 2) for x in dc],
        "delta_jpeg_pct_rounds": [round(x, 2) for x in djpeg],
        "delta_png_core_pct_rounds": [round(x, 2) for x in dpng],
        "index_parity_r1": idx_check,
        "runs": runs,
    }
    out_p = os.path.join(out_dir, "mixed_600_abba_summary.json")
    with open(out_p, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(f"Saved: {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
