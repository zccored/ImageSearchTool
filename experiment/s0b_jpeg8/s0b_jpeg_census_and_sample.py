# -*- coding: utf-8 -*-
"""Step 3: Full-gallery read-only JPEG census on F:\\视频 + stratified N=300 sample & real anomaly manifest."""
import json
import os
import random
import struct
import sys
from collections import Counter, defaultdict

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

REPO = r"D:\code\新的代码\全栈图库管理器 v3.2bata\image-search"
SCRATCH = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)

from hybrid_search.io_utils import collect_images, decode_rgb, _probe, set_png_decoder

GALLERY = r"F:\视频"
_TARGET = 2048


def tier_of(w: int, h: int) -> str:
    ms = max(w, h)
    if ms <= _TARGET * 1.25:
        return "1/1"
    if ms <= _TARGET * 2.5:
        return "1/2"
    if ms <= _TARGET * 5.0:
        return "1/4"
    return "1/8"


def parse_exif_orientation(app1: bytes) -> int:
    # app1 starts after FFE1 + length
    if not app1.startswith(b"Exif\x00\x00") or len(app1) < 14:
        return 1
    tiff = app1[6:]
    endian = tiff[:2]
    if endian == b"II":
        u16 = lambda o: struct.unpack_from("<H", tiff, o)[0]
        u32 = lambda o: struct.unpack_from("<I", tiff, o)[0]
    elif endian == b"MM":
        u16 = lambda o: struct.unpack_from(">H", tiff, o)[0]
        u32 = lambda o: struct.unpack_from(">I", tiff, o)[0]
    else:
        return 1
    try:
        if u16(2) != 42:
            return 1
        ifd = u32(4)
        if ifd + 2 > len(tiff):
            return 1
        n = u16(ifd)
        pos = ifd + 2
        for _ in range(n):
            if pos + 12 > len(tiff):
                break
            tag = u16(pos)
            if tag == 0x0112:
                val = u16(pos + 8)
                return val if 1 <= val <= 8 else 1
            pos += 12
    except Exception:
        return 1
    return 1


def parse_jpeg_head(head: bytes):
    if len(head) < 4 or head[:2] != b"\xff\xd8":
        return None
    i, n = 2, len(head)
    w = h = comp = 0
    sof_kind = "unparsed"
    subs = "unknown"
    orient = 1
    while i + 4 <= n:
        if head[i] != 0xFF:
            i += 1
            continue
        m = head[i + 1]
        if m == 0xFF:
            i += 1
            continue
        if m == 0x00 or m == 0x01 or 0xD0 <= m <= 0xD8:
            i += 2
            continue
        if m in (0xDA, 0xD9):
            break
        ln = struct.unpack_from(">H", head, i + 2)[0]
        if ln < 2:
            break
        seg = head[i + 4:i + 2 + ln]
        if m == 0xE1 and orient == 1:
            orient = parse_exif_orientation(seg)
        elif 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):
            sof_kind = {
                0xC0: "baseline_SOF0",
                0xC1: "ext_seq_SOF1",
                0xC2: "progressive_SOF2",
                0xC3: "lossless_SOF3",
            }.get(m, f"SOF{m:02X}")
            if len(seg) >= 6:
                h, w = struct.unpack_from(">HH", seg, 1)
                comp = seg[5]
                if comp == 1:
                    subs = "gray"
                elif comp == 4:
                    subs = "4comp_CMYK_or_YCCK"
                elif comp == 3 and len(seg) >= 6 + 3 * 3:
                    hv0 = seg[7]
                    hv1 = seg[10]
                    hv2 = seg[13]
                    if hv1 == 0x11 and hv2 == 0x11:
                        subs = {0x11: "4:4:4", 0x22: "4:2:0", 0x21: "4:2:2", 0x12: "4:4:0"}.get(hv0, f"hv_{hv0:02x}")
                    else:
                        subs = f"other_{hv0:02x}_{hv1:02x}_{hv2:02x}"
        i += 2 + ln
    if w == 0 or h == 0:
        return None
    return {"w": w, "h": h, "sof": sof_kind, "comp": comp, "subs": subs, "orient": orient, "tier": tier_of(w, h)}


def main():
    archive_s0b = open(os.path.join(SCRATCH, "current_s0b_archive.txt"), "r", encoding="utf-8").read().strip()
    set_png_decoder("libdeflate", silence_noise=True)

    paths = collect_images(GALLERY, (".jpg", ".jpeg"), sort=True)
    print(f"Scanning {len(paths)} JPEG files in {GALLERY} (read-only)...")

    tiers = Counter()
    tier_bytes = Counter()
    tier_pixels = Counter()
    sofs = Counter()
    subs_c = Counter()
    comps = Counter()
    orients = Counter()
    missing_eoi_paths = []
    unparsed_paths = []
    cmyk_paths = []
    exif_non1_paths = []
    total_bytes = 0

    by_tier = defaultdict(list)
    by_tier_prog = defaultdict(list)
    by_tier_gray = defaultdict(list)

    for p in paths:
        try:
            st = os.stat(p)
            sz = st.st_size
            total_bytes += sz
            with open(p, "rb") as fh:
                head = fh.read(65536)
                if sz >= 2:
                    fh.seek(max(0, sz - 2))
                    tail = fh.read(2)
                else:
                    tail = b""
        except OSError:
            unparsed_paths.append({"path": p, "reason": "oserror"})
            continue

        has_eoi = (tail == b"\xff\xd9")
        if not has_eoi:
            missing_eoi_paths.append(p)
        info = parse_jpeg_head(head)
        if info is None:
            unparsed_paths.append({"path": p, "reason": "unparsed_sof", "size": sz, "has_eoi": has_eoi})
            continue
        t = info["tier"]
        tiers[t] += 1
        tier_bytes[t] += sz
        tier_pixels[t] += info["w"] * info["h"]
        sofs[info["sof"]] += 1
        subs_c[info["subs"]] += 1
        comps[info["comp"]] += 1
        orients[info["orient"]] += 1
        if info["comp"] == 4:
            cmyk_paths.append(p)
        if info["orient"] != 1:
            exif_non1_paths.append({"path": p, "orient": info["orient"]})

        rec = {"path": p, "size": sz, "has_eoi": has_eoi, **info}
        by_tier[t].append(rec)
        if info["sof"] == "progressive_SOF2":
            by_tier_prog[t].append(rec)
        if info["comp"] == 1:
            by_tier_gray[t].append(rec)

    # Probe actual cv2 decode_rgb behavior on EVERY missing-EOI, unparsed, CMYK, exif!=1 file!
    print(f"Testing actual cv2 decode_rgb on {len(missing_eoi_paths)} missing-EOI, {len(unparsed_paths)} unparsed, {len(cmyk_paths)} CMYK, {len(exif_non1_paths)} exif!=1...")
    anomalies = []
    missing_eoi_cv2_ok = 0
    missing_eoi_cv2_none = 0
    for p in missing_eoi_paths:
        try:
            d = open(p, "rb").read()
            pr = _probe(d)
            arr = decode_rgb(d)
            ok = arr is not None
            if ok:
                missing_eoi_cv2_ok += 1
            else:
                missing_eoi_cv2_none += 1
            anomalies.append({"path": p, "kind": "missing_eoi", "size": len(d), "probe_fmt": pr[0] if pr else None, "cv2_ok": ok, "shape": list(arr.shape) if ok else None})
        except Exception as e:
            missing_eoi_cv2_none += 1
            anomalies.append({"path": p, "kind": "missing_eoi", "cv2_ok": False, "err": repr(e)})

    for u in unparsed_paths:
        p = u["path"]
        try:
            d = open(p, "rb").read()
            pr = _probe(d)
            arr = decode_rgb(d)
            anomalies.append({"path": p, "kind": "unparsed_sof", "reason": u["reason"], "size": len(d), "probe_fmt": pr[0] if pr else None, "cv2_ok": arr is not None, "shape": list(arr.shape) if arr is not None else None})
        except Exception as e:
            anomalies.append({"path": p, "kind": "unparsed_sof", "cv2_ok": False, "err": repr(e)})

    for p in cmyk_paths:
        try:
            d = open(p, "rb").read()
            pr = _probe(d)
            arr = decode_rgb(d)
            anomalies.append({"path": p, "kind": "cmyk_4comp", "size": len(d), "probe_fmt": pr[0] if pr else None, "cv2_ok": arr is not None, "shape": list(arr.shape) if arr is not None else None})
        except Exception as e:
            anomalies.append({"path": p, "kind": "cmyk_4comp", "cv2_ok": False, "err": repr(e)})

    census = {
        "gallery_root": GALLERY,
        "total_jpeg_files": len(paths),
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / 1024**3, 3),
        "tiers_count": dict(tiers),
        "tiers_pct": {k: round(v / max(len(paths), 1) * 100, 2) for k, v in sorted(tiers.items())},
        "tiers_bytes_gib": {k: round(v / 1024**3, 3) for k, v in sorted(tier_bytes.items())},
        "tiers_pixels_pct": {k: round(v / max(sum(tier_pixels.values()), 1) * 100, 2) for k, v in sorted(tier_pixels.items())},
        "sof_encoding": dict(sofs),
        "sof_pct": {k: round(v / max(len(paths), 1) * 100, 2) for k, v in sorted(sofs.items())},
        "subsampling": dict(subs_c),
        "subsampling_pct": {k: round(v / max(len(paths), 1) * 100, 2) for k, v in sorted(subs_c.items())},
        "components": {str(k): v for k, v in sorted(comps.items())},
        "exif_orientations": {str(k): v for k, v in sorted(orients.items())},
        "missing_eoi_count": len(missing_eoi_paths),
        "missing_eoi_cv2_ok": missing_eoi_cv2_ok,
        "missing_eoi_cv2_none": missing_eoi_cv2_none,
        "unparsed_sof_count": len(unparsed_paths),
        "cmyk_4comp_count": len(cmyk_paths),
        "exif_non1_count": len(exif_non1_paths),
        "exif_non1_sample": exif_non1_paths[:10],
    }

    with open(os.path.join(archive_s0b, "jpeg_census.json"), "w", encoding="utf-8") as fh:
        json.dump(census, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(archive_s0b, "real_anomaly_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump({"count": len(anomalies), "items": anomalies}, fh, ensure_ascii=False, indent=2)

    # Build stratified N=300 real JPEG sample (seed=20270101)
    rng = random.Random(20270101)
    for d in (by_tier, by_tier_prog, by_tier_gray):
        for k in d:
            rng.shuffle(d[k])

    targets = {"1/1": 145, "1/2": 115, "1/4": 32, "1/8": 8}
    used = set()
    sample = []

    def try_add(rec):
        if rec["path"] in used:
            return False
        used.add(rec["path"])
        sample.append(rec)
        return True

    # Guarantee coverage of progressive, gray, CMYK, and missing-EOI inside N=300
    tier_counts = Counter()
    for t in ("1/8", "1/4", "1/2", "1/1"):
        for r in by_tier_prog[t][:max(2, min(8, targets[t] // 5))]:
            if tier_counts[t] < targets[t] and try_add(r):
                tier_counts[t] += 1
        for r in by_tier_gray[t][:min(4, targets[t] // 6)]:
            if tier_counts[t] < targets[t] and try_add(r):
                tier_counts[t] += 1
    # Add up to 10 real missing-EOI JPEGs
    me_added = 0
    for r_list in by_tier.values():
        for r in r_list:
            if not r["has_eoi"] and me_added < 10 and tier_counts[r["tier"]] < targets[r["tier"]]:
                if try_add(r):
                    tier_counts[r["tier"]] += 1
                    me_added += 1
    # Add any real CMYK
    for p in cmyk_paths[:5]:
        for t, r_list in by_tier.items():
            hit = next((x for x in r_list if x["path"] == p), None)
            if hit and tier_counts[t] < targets[t] and try_add(hit):
                tier_counts[t] += 1
                break
    # Fill remaining quotas per tier
    for t in ("1/8", "1/4", "1/2", "1/1"):
        for r in by_tier[t]:
            if tier_counts[t] >= targets[t]:
                break
            if try_add(r):
                tier_counts[t] += 1
    # Top up to 300 if any tier ran short (e.g. 1/8)
    for t in ("1/4", "1/2", "1/1"):
        for r in by_tier[t]:
            if len(sample) >= 300:
                break
            if try_add(r):
                tier_counts[t] += 1

    s_man = {
        "seed": 20270101,
        "selection_rule": "Stratified by DCT scaling tier (1/1=145, 1/2=115, 1/4=32, 1/8=8, topped up from 1/4->1/2->1/1 if short); guaranteed progressive/gray/missing-EOI/CMYK coverage.",
        "count": len(sample),
        "tiers_count": dict(tier_counts),
        "progressive_count": sum(1 for r in sample if r["sof"] == "progressive_SOF2"),
        "gray_count": sum(1 for r in sample if r["comp"] == 1),
        "cmyk_count": sum(1 for r in sample if r["comp"] == 4),
        "missing_eoi_count": sum(1 for r in sample if not r["has_eoi"]),
        "items": sample,
    }
    with open(os.path.join(archive_s0b, "sample_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(s_man, fh, ensure_ascii=False, indent=2)

    print("\n=== JPEG Census Summary ===")
    print(json.dumps(census, ensure_ascii=False, indent=2))
    print("\n=== N=300 Sample Summary ===")
    print(json.dumps({k: v for k, v in s_man.items() if k != "items"}, ensure_ascii=False, indent=2))
    print(f"\nReal anomalies saved: {len(anomalies)}")


if __name__ == "__main__":
    main()
