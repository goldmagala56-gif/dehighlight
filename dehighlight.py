"""
Dehighlight - remove highlights from photos and screenshots.

Install once:   pip install opencv-python pillow numpy
Run:            python dehighlight.py

Tools
  Auto Highlight : click ON a highlighted area (e.g. yellow marker). That colour is removed
                   and the text underneath is kept.
  Paint Erase    : paint over anything you want gone; it is filled in from the surroundings.

View
  Mouse wheel = zoom (around the cursor)     Right/middle mouse drag = pan
  F = fit to window     Hold C (or the "Hold: Original" button) = see the original

Batch: click a highlight once (Auto Highlight), then Batch folder... cleans a whole
  folder with that colour into a 'cleaned' subfolder.

Keys: Ctrl+O open, Ctrl+S save, Ctrl+Z undo
"""
import csv
import hashlib
import io
import math
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageTk


def remove_highlight(img, seed_bgr, hue_tol):
    """Reveal what is under a highlight: per channel, stretch so the highlight colour
    becomes white and the darkest pixels under it become the text. Returns img unchanged
    when nothing can be recovered (e.g. a solid, opaque highlight)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    seed_hsv = cv2.cvtColor(np.uint8([[seed_bgr]]), cv2.COLOR_BGR2HSV)[0, 0]
    sh, ss = int(seed_hsv[0]), int(seed_hsv[1])

    h = hsv[:, :, 0].astype(int)
    dh = np.abs(h - sh)
    dh = np.minimum(dh, 180 - dh)
    core = (dh <= hue_tol) & (hsv[:, :, 1] >= max(25, int(ss * 0.35))) & (hsv[:, :, 2] > 40)
    if core.sum() < 30:
        return img
    mask = cv2.dilate(core.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)

    seed = np.array(seed_bgr, dtype=np.float32)
    lo = np.percentile(img[core].astype(np.float32), 1, axis=0)
    live = (seed - lo) >= 30
    if not live.any():
        return img

    px = img[mask].astype(np.float32)
    res = np.zeros_like(px)
    for c in range(3):
        if live[c]:
            res[:, c] = np.clip((px[:, c] - lo[c]) / (seed[c] - lo[c]) * 255, 0, 255)
    avg = res[:, live].mean(axis=1)
    for c in range(3):
        if not live[c]:
            res[:, c] = avg
    out = img.copy()
    out[mask] = res.astype(np.uint8)
    return out


def layer_params(hl, paper, blend, opacity, margin=0.03):
    """Describe the highlight as a removable layer, from two picked colours:
    hl = colour of the highlighted background, paper = colour of the same background without highlight."""
    hl = np.asarray(hl, np.float32)
    paper = np.maximum(np.asarray(paper, np.float32), 1)
    if blend == "normal":                       # translucent ink laid over the page
        a_min = float(np.max((paper - hl) / paper))
        a = float(np.clip(max(a_min + margin, opacity), 0.05, 0.98))
        return {"a": a, "H": np.clip(paper + (hl - paper) / a, 0, 255)}
    T = np.clip(hl / paper, 0.02, 1.0)          # marker / multiply: each channel is scaled by T
    live = T >= 0.15
    if not live.any():
        live[:] = True
        T = np.maximum(T, 0.15)
    return {"T": T, "live": live}


def rub_roi(base, R, blend, prm):
    """Remove a fraction R (0..1, per pixel) of the highlight layer from the pixels in `base`."""
    px = base.astype(np.float32)
    R3 = R[..., None]
    if blend == "normal":
        A = np.minimum(R3 * prm["a"], 0.97)
        out = (px - A * prm["H"]) / np.maximum(1 - A, 0.02)
    else:
        live = prm["live"]
        out = px.copy()
        out[..., live] = px[..., live] / np.power(prm["T"][live], R3)
        if (~live).any():                       # channel the marker blacked out: refill from the others
            avg = out[..., live].mean(axis=2, keepdims=True)
            Rc = np.minimum(R3, 1.0)
            out[..., ~live] = px[..., ~live] * (1 - Rc) + avg * Rc
    return np.clip(out, 0, 255).astype(np.uint8)


def enhance(img):
    """Display aid: strong local contrast on a grey copy, so faint changes become visible."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8)).apply(g)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def auto_reverse(img, seed_bgr, hue_tol=12):
    """Fingerprint the highlight from the pixels themselves, then undo it in one go.
    Returns (new_image, info) or (None, message)."""
    # select by overall colour distance (Lab), so it works for any colour: yellow, grey, black, pale...
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    seed_lab = cv2.cvtColor(np.uint8([[seed_bgr]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    d = lab - seed_lab
    d[:, :, 0] *= 100 / 255
    core = (np.sqrt((d ** 2).sum(axis=2)) <= 4 + 0.8 * hue_tol).astype(np.uint8)
    del lab, d
    if core.mean() > 0.7:
        return None, "That looks like the page background, not the highlight. Click the highlight itself, or lower Tolerance."
    seed_L = float(seed_lab[0]) * 100 / 255
    if seed_L >= 90 and np.hypot(seed_lab[1] - 128, seed_lab[2] - 128) < 10 and core.mean() > 0.25:
        return None, "That is plain white paper, not a highlight. Click the highlight itself."
    # a grey highlight has the same grey as the soft edges of any black text, so keep only large flat areas
    opened = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n_lab, lbl, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    big = [i for i in range(1, n_lab) if stats[i, cv2.CC_STAT_AREA] >= max(150, 0.0005 * core.size)]
    keep = np.isin(lbl, big).astype(np.uint8)
    core = core & cv2.dilate(keep, np.ones((5, 5), np.uint8))      # original pixels around the large areas only
    del lbl, opened, keep
    if core.sum() < 50:
        return None, "No highlight found there. Click a plain part of the highlight, or raise Tolerance."
    ks = max(15, int(max(img.shape[:2]) / 120)) | 1
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
    region = fill_small_holes(cv2.morphologyEx(core, cv2.MORPH_CLOSE, k), 25 * ks * ks)   # also covers the text sitting inside the highlight
    inner = cv2.erode(region, np.ones((5, 5), np.uint8)).astype(bool)
    ring = cv2.dilate(region, k, iterations=2).astype(bool) & ~cv2.dilate(region, np.ones((5, 5), np.uint8)).astype(bool)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if ring.sum() > 200:                                            # paper = brightest pixels just outside the highlight
        g = gray[ring]
        paper = np.median(img[ring][g >= np.percentile(g, 60)], axis=0)
    else:
        paper = np.array([255, 255, 255], np.float32)
    paper = np.maximum(paper.astype(np.float32), 1)
    hl = np.median(img[core.astype(bool)], axis=0).astype(np.float32)
    ys, xs = np.where(region > 0)
    y0, y1, x0, x1 = max(ys.min() - 4, 0), ys.max() + 5, max(xs.min() - 4, 0), xs.max() + 5
    w = cv2.GaussianBlur(region.astype(np.float32), (7, 7), 0)
    out = img.copy()
    if inner.sum() == 0 or gray[inner].std() < 4:                   # nothing under it: just restore the paper colour
        w3 = w[y0:y1, x0:x1, None]
        out[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * (1 - w3) + paper * w3).astype(np.uint8)
        return out, {"blend": "normal", "opacity": 0.7, "hl": hl, "paper": paper,
                     "text": "Nothing was hidden under that highlight, so it was painted back to the paper colour."}
    gi = gray[inner]
    td = np.median(img[inner][gi <= np.percentile(gi, 3)], axis=0).astype(np.float32)   # darkest pixels = the text
    if td.mean() < 0.12 * paper.mean():                             # dark text stays dark: marker / multiply
        blend, opacity = "multiply", 0.7
        desc = "marker-style (multiply) highlight"
    else:                                                           # text turned tinted: translucent layer
        blend = "normal"
        opacity = float(np.clip(1 - np.mean((hl - td) / paper), 0.05, 0.98))
        desc = f"translucent highlight, about {opacity * 100:.0f}% opaque"
    prm = layer_params(hl, paper, blend, opacity, margin=0.0)    # opacity was measured, so no safety margin
    out[y0:y1, x0:x1] = rub_roi(img[y0:y1, x0:x1], w[y0:y1, x0:x1], blend, prm)
    return out, {"blend": blend, "opacity": opacity, "hl": hl, "paper": paper,
                 "text": f"Detected a {desc}; paper colour (BGR) {paper.astype(int).tolist()}. Reversed. "
                         "If a tint is left, rub over it, or switch Translucent/Marker and try again."}


def inspect_file(path):
    """Report edit traces in a file and pull out any extra pictures hidden inside it."""
    data = open(path, "rb").read()
    lines = [f"File: {os.path.basename(path)}  ({len(data):,} bytes)"]
    size = None
    try:
        im = Image.open(path)
        size = im.size
        lines.append(f"Format: {im.format}   size: {size[0]}x{size[1]}   mode: {im.mode}")
        for key, val in im.getexif().items():
            lines.append(f"EXIF {ExifTags.TAGS.get(key, key)}: {str(val)[:120]}")
        for key, val in im.info.items():
            if key not in ("exif", "icc_profile", "xmp", "dpi") and not isinstance(val, (bytes, tuple)):
                lines.append(f"Info {key}: {str(val)[:160]}")
    except Exception as ex:
        lines.append(f"(Could not read metadata: {ex})")
    xmp = re.search(rb"<x:xmpmeta.*?</x:xmpmeta>", data, re.S)
    if xmp:
        text = xmp.group(0).decode("utf-8", "ignore")
        lines.append("XMP block found (editing software and history):")
        for tag in ("CreatorTool", "softwareAgent", "action", "DerivedFrom", "OriginalDocumentID", "ModifyDate", "changed"):
            for val in re.findall(tag + r"[=>\"']+([^<\"']+)", text)[:6]:
                lines.append(f"  {tag}: {val.strip()[:100]}")
    else:
        lines.append("No XMP edit history in this file.")
    blobs = []
    jpg = [m.start() for m in re.finditer(b"\xff\xd8\xff", data)]
    if data[:3] == b"\xff\xd8\xff":
        jpg = jpg[1:]
    for n, st in enumerate(jpg, 1):
        en = data.find(b"\xff\xd9", st)
        if en < 0:
            continue
        try:
            t = Image.open(io.BytesIO(data[st:en + 2]))
            t.load()
        except Exception:
            continue
        if min(t.size) >= 32:
            blobs.append((f"embedded_jpeg_{n}_{t.size[0]}x{t.size[1]}.jpg", data[st:en + 2]))
    sig = b"\x89PNG\r\n\x1a\n"
    png = [m.start() for m in re.finditer(re.escape(sig), data)]
    if data[:8] == sig:
        png = png[1:]
    for n, st in enumerate(png, 1):
        en = data.find(b"IEND", st)
        if en > 0:
            blobs.append((f"embedded_png_{n}.png", data[st:en + 8]))
    if blobs:
        lines.append(f"Found {len(blobs)} embedded picture(s). Compare them with the edited image: a thumbnail or "
                     "preview made before the markup may show the content without the highlight.")
    else:
        lines.append("No extra embedded pictures. Messaging apps and social media usually strip this data, "
                     "so ask for the original file from the sending device if you can.")
    return "\n".join(lines), blobs


def fill_small_holes(region, max_area):
    """Fill small enclosed gaps in the mask (the inside of letters such as e, o, b, p)."""
    inv = (region == 0).astype(np.uint8)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    h, w = region.shape
    out = region.copy()
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area <= max_area and x > 0 and y > 0 and x + bw < w and y + bh < h:
            out[y:y + bh, x:x + bw][lbl[y:y + bh, x:x + bw] == i] = 1
    return out


def select_region(img, seed_bgr, tol, checks=True):
    """Find the highlighted area (any colour) around a clicked colour. Returns (region, error)."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    sl = cv2.cvtColor(np.uint8([[seed_bgr]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    d = lab - sl
    d[:, :, 0] *= 100 / 255
    core = (np.sqrt((d ** 2).sum(axis=2)) <= 4 + 0.8 * tol).astype(np.uint8)
    del lab, d
    if checks and core.mean() > 0.7:
        return None, "That looks like the page background, not the highlight. Click the highlight itself, or lower Tolerance."
    if checks and sl[0] * 100 / 255 >= 90 and np.hypot(sl[1] - 128, sl[2] - 128) < 10 and core.mean() > 0.25:
        return None, "That is plain white paper, not a highlight. Click the highlight itself."
    opened = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n_lab, lbl, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    big = [i for i in range(1, n_lab) if stats[i, cv2.CC_STAT_AREA] >= max(150, 0.0005 * core.size)]
    core = core & cv2.dilate(np.isin(lbl, big).astype(np.uint8), np.ones((5, 5), np.uint8))
    if core.sum() < 50:
        return None, "No highlight found there. Click a plain part of the highlight, or raise Tolerance."
    ks = max(15, int(max(img.shape[:2]) / 120)) | 1
    region = cv2.morphologyEx(core, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks)))
    return fill_small_holes(region, 25 * ks * ks), None


def line_fit(img, region):
    """Inside a highlight every pixel is a mix of 'background colour' and 'text colour', so the pixels lie
    along one line in colour space. Find that line (principal axis) and how much real text signal sits along it."""
    inner = cv2.erode(region, np.ones((3, 3), np.uint8)).astype(bool)
    px = img[inner].astype(np.float32)
    if len(px) < 200:
        return None
    mu = px.mean(axis=0)
    vals, vecs = np.linalg.eigh(np.cov((px - mu).T))
    axis = vecs[:, -1]
    if axis.sum() < 0:
        axis = -axis                                    # point towards brighter
    t = (px - mu) @ axis
    bg = float(np.median(t))                            # most pixels are background
    lo = float(np.percentile(t, 0.5))                   # the text end of the line
    ys, xs = np.where(inner)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    tm = (img[y0:y1, x0:x1].astype(np.float32) - mu) @ axis
    mk = inner[y0:y1, x0:x1]
    diffs = np.abs(tm[:, 1:] - tm[:, :-1])[mk[:, 1:] & mk[:, :-1]]      # neighbour differences: robust to text edges
    noise = float(1.4826 * np.median(diffs) / np.sqrt(2) + 0.3) if diffs.size else 1.0
    sd = float(t.std())
    skew = float(((t - t.mean()) ** 3).mean() / (sd ** 3 + 1e-9))        # real text pulls the pixels to one side
    signal = bg - lo
    return {"mu": mu, "axis": axis, "bg": bg, "lo": lo, "noise": noise, "snr": signal / noise, "skew": skew,
            "ok": bool(signal >= 12 and skew <= -0.5 and signal / noise >= 5),
            "ratio": float(vals[-1] / max(vals[-2], 1e-6)), "px": px, "n": len(px)}


def reveal_region(img, region, fit, strength=1.0):
    """Stretch along the fitted line: text becomes black, background white, whatever the brush was."""
    ys, xs = np.where(region > 0)
    y0, y1, x0, x1 = max(ys.min() - 4, 0), ys.max() + 5, max(xs.min() - 4, 0), xs.max() + 5
    roi = img[y0:y1, x0:x1].astype(np.float32)
    t = (roi - fit["mu"]) @ fit["axis"]
    s = np.clip((t - fit["lo"]) / max(fit["bg"] - fit["lo"], 1.0), 0, 1)
    rev = np.repeat((s * 255)[..., None], 3, axis=2)
    rd = cv2.dilate(region, np.ones((5, 5), np.uint8))            # include the soft edge pixels of the band
    w = (cv2.GaussianBlur(rd.astype(np.float32), (7, 7), 0)[y0:y1, x0:x1] * strength)[..., None]
    out = img.copy()
    out[y0:y1, x0:x1] = (roi * (1 - w) + rev * w).astype(np.uint8)
    return out


def diagnose_text(img, region, fit, path=None):
    n = int((region > 0).sum())
    lines = ["DEHIGHLIGHT DIAGNOSIS (numbers only, no image content)",
             f"Image: {img.shape[1]}x{img.shape[0]}" + (f", file type {os.path.splitext(path)[1].lower()}" if path else ""),
             f"Selected highlight area: {n:,} pixels ({100 * n / region.size:.1f}% of the image)"]
    if fit is None:
        return "\n".join(lines + ["Too few pixels inside the area to analyse. Raise Tolerance and try again."])
    px = fit["px"]
    uniq = len(np.unique(px.astype(np.uint8).reshape(-1, 3).dot(np.array([65536, 256, 1], np.int64))))
    for i, name in enumerate("BGR"):
        c = px[:, i]
        lines.append(f"Channel {name}: darkest 1% {np.percentile(c, 1):.0f} | median {np.median(c):.0f} | brightest 1% {np.percentile(c, 99):.0f}")
    lines += [f"Distinct colours inside the area: {uniq:,}",
              f"Line-fit quality (1st / 2nd axis): {fit['ratio']:.1f}  (high = pixels really are a text/background mix)",
              f"Text signal along the line: {fit['bg'] - fit['lo']:.1f} levels",
              f"Background noise: {fit['noise']:.1f} levels",
              f"Signal-to-noise: {fit['snr']:.1f}",
              f"Text-tail skew: {fit['skew']:.2f}  (real text makes this clearly negative; noise sits near 0)"]
    s = fit["snr"]
    if not fit["ok"]:
        lines.append("VERDICT: no separable text signal. The highlight is effectively solid, or compression erased the difference.")
    elif s < 15:
        lines.append("VERDICT: weak signal. Reveal will work but look noisy. Use Enhance view and rub gently.")
    else:
        lines.append("VERDICT: good signal. Reveal should bring the text out clearly.")
    return "\n".join(lines)


def discover_seeds(img, max_seeds=4):
    """Find colours that fill large flat areas other than the page background (no click needed)."""
    scale = 800 / max(img.shape[:2])
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[:, :, 0] *= 100 / 255
    lab, bgr = lab.reshape(-1, 3), small.reshape(-1, 3)
    left = np.ones(len(lab), bool)
    seeds, first = [], True
    for _ in range(max_seeds + 3):
        if left.sum() < 0.004 * len(lab):
            break
        q = np.floor(lab[left] / 8).astype(np.int32)
        key = q[:, 0] * 1024 + (q[:, 1] + 16) * 32 + (q[:, 2] + 16)
        vals, counts = np.unique(key, return_counts=True)
        top = vals[counts.argmax()]
        idx = np.where(left)[0][key == top]
        centre = np.median(lab[idx], axis=0)
        members = np.sqrt(((lab - centre) ** 2).sum(axis=1)) <= 10
        frac = (members & left).sum() / len(lab)
        left &= ~members
        if first:                                   # the biggest colour is the page background
            first = False
            continue
        if frac >= 0.004:
            seeds.append(np.median(bgr[idx], axis=0).astype(np.uint8))
        if len(seeds) >= max_seeds:
            break
    return seeds


def process_image(img, seeds, tol, strength, method):
    """Reveal every highlight found for the given seed colours. Returns (image, regions, best_fit, notes)."""
    out, regions, best, notes = img, 0, None, []
    for seed in seeds:
        if method == "reverse":
            res, info = auto_reverse(out, seed, tol)
            if res is None:
                notes.append(info[:40])
                continue
            out, regions = res, regions + 1
            continue
        region, err = select_region(out, seed, tol)
        if region is None:
            notes.append(err[:40])
            continue
        fit = line_fit(out, region)
        if fit is None or not fit["ok"]:
            notes.append("no text signal")
            continue
        out = reveal_region(out, region, fit, strength)
        regions += 1
        if best is None or fit["snr"] > best["snr"]:
            best = fit
    return out, regions, best, notes


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _thumb(img, changed_box=None, width=520):
    if changed_box is not None:
        y0, y1, x0, x1 = changed_box
        img = img[max(y0 - 20, 0):y1 + 20, max(x0 - 20, 0):x1 + 20]
    sc = width / img.shape[1]
    return cv2.resize(img, (width, max(int(img.shape[0] * sc), 1)), interpolation=cv2.INTER_AREA)


def batch_run(folder, seed=None, tol=12, strength=1.0, method="reveal", progress=None, workers=None):
    """Process every image in a folder. Originals are never touched. Writes a CSV report with SHA-256
    fingerprints of every input and output, and review sheets (before | after) for quick checking."""
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith(exts))
    outdir = os.path.join(folder, "dehighlighted")
    os.makedirs(outdir, exist_ok=True)

    def work(name):
        path = os.path.join(folder, name)
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        row = {"file": name, "status": "unreadable", "regions": 0, "signal": "", "noise": "", "snr": "", "notes": "",
               "input_sha256": _sha(path), "output_file": "", "output_sha256": "",
               "processed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "method": method}
        if img is None:
            return row, None
        seeds = [seed] if seed is not None else discover_seeds(img)
        out, n, fit, notes = process_image(img, seeds, tol, strength, method)
        if n == 0 and seed is not None:
            out, n, fit, more = process_image(img, discover_seeds(img), tol, strength, method)
            notes = notes + ["auto-fallback"] + more
        row["notes"] = "; ".join(sorted(set(notes)))
        if n == 0:
            row["status"] = "NO HIGHLIGHT REVEALED - check by hand"
            return row, (_thumb(img), None)
        diff = np.where((out != img).any(axis=2))
        box = (diff[0].min(), diff[0].max(), diff[1].min(), diff[1].max())
        target = os.path.join(outdir, os.path.splitext(name)[0] + "_dehighlighted.png")
        cv2.imencode(".png", out)[1].tofile(target)
        row.update(status="revealed" if (fit is None or fit["snr"] >= 15) else "revealed (weak signal)", regions=n,
                   output_file=os.path.basename(target), output_sha256=_sha(target))
        if fit is not None:
            row.update(signal=round(fit["bg"] - fit["lo"], 1), noise=round(fit["noise"], 1), snr=round(fit["snr"], 1))
        return row, (_thumb(img, box), _thumb(out, box))

    rows, thumbs = [], {}
    with ThreadPoolExecutor(max_workers=workers or min(4, os.cpu_count() or 2)) as pool:
        futs = {pool.submit(work, f): f for f in files}
        for i, fu in enumerate(as_completed(futs), 1):
            row, th = fu.result()
            rows.append(row)
            thumbs[row["file"]] = th
            if progress:
                progress(i, len(files), row["file"])
    rows.sort(key=lambda r: r["file"])
    with open(os.path.join(outdir, "report.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["file"])
        wr.writeheader()
        wr.writerows(rows)
    shown = [(r["file"], r["status"], thumbs[r["file"]]) for r in rows if thumbs.get(r["file"])]
    for page in range(0, len(shown), 8):
        strips = []
        for fname, status, (a, b) in shown[page:page + 8]:
            h = max(a.shape[0], b.shape[0] if b is not None else 0)
            blank = np.full((h, 520, 3), 40, np.uint8)
            left, right = blank.copy(), blank.copy()
            left[:a.shape[0]] = a
            if b is not None:
                right[:b.shape[0]] = b
            strip = np.hstack([left, np.full((h, 6, 3), 255, np.uint8), right])
            cv2.putText(strip, f"{fname}  [{status}]", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
            strips.append(strip)
        sheet = np.vstack(strips)
        cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(os.path.join(outdir, f"review_{page // 8 + 1}.jpg"))
    return rows


def cli(argv):
    """python dehighlight.py batch FOLDER [--colour R,G,B] [--tol 12] [--strength 100] [--method reveal|reverse]"""
    import argparse
    p = argparse.ArgumentParser(prog="dehighlight batch")
    p.add_argument("folder")
    p.add_argument("--colour", help="highlight colour as R,G,B (otherwise highlights are found automatically)")
    p.add_argument("--tol", type=int, default=12)
    p.add_argument("--strength", type=int, default=100)
    p.add_argument("--method", choices=["reveal", "reverse"], default="reveal")
    a = p.parse_args(argv)
    seed = np.array(a.colour.split(",")[::-1], np.uint8) if a.colour else None
    t0 = time.time()
    rows = batch_run(a.folder, seed, a.tol, a.strength / 100, a.method,
                     progress=lambda i, n, f: print(f"[{i}/{n}] {f}", flush=True))
    ok = sum(r["status"].startswith("revealed") for r in rows)
    print(f"\nDone in {time.time() - t0:.1f}s: {ok} revealed, {len(rows) - ok} need a look. "
          f"Results, report.csv and review sheets are in {os.path.join(a.folder, 'dehighlighted')}")
    return 0


def mask_to_region(core, shape):
    """Turn a rough 'not paper' mask into a clean highlight region: keep big flat areas, close the gaps text leaves."""
    core = core.astype(np.uint8)
    opened = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    big = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= max(150, 0.002 * core.size)]
    core = core & cv2.dilate(np.isin(lbl, big).astype(np.uint8), np.ones((5, 5), np.uint8))
    if core.sum() < 50:
        return None
    ks = max(15, int(max(shape[:2]) / 120)) | 1
    region = cv2.morphologyEx(core, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks)))
    return fill_small_holes(region, 25 * ks * ks)


def prepare_box(img, box, paper_box, tol, local=False):
    """The user drew a box round a highlight. Everything outside the box stays as it is, and the paper next to
    it shows what the result should look like. Inside the box only the highlight is touched.
    Returns (prep, message); prep holds the original pixels, the fully revealed target and a softness mask."""
    x0, y0, x1, y1 = [int(v) for v in box]
    if x1 - x0 < 20 or y1 - y0 < 12:
        return None, "That box is too small. Drag a bigger rectangle."
    roi = img[y0:y1, x0:x1]

    def bright_median(px):
        g = px.astype(np.float32).mean(axis=1)
        return np.median(px[g >= np.percentile(g, 50)], axis=0).astype(np.float32)
    white = np.array([255, 255, 255], np.float32)
    if paper_box is not None:                                       # paper colour from the box the user drew on clean paper
        a, b, c, d = [int(v) for v in paper_box]
        px = img[b:d, a:c].reshape(-1, 3)
        paper = bright_median(px) if len(px) > 50 else white
    else:                                                           # otherwise from the ring just outside the highlight box
        m = max(12, int(0.2 * min(x1 - x0, y1 - y0)))
        X0, Y0, X1, Y1 = max(x0 - m, 0), max(y0 - m, 0), min(x1 + m, img.shape[1]), min(y1 + m, img.shape[0])
        keep = np.ones((Y1 - Y0, X1 - X0), bool)
        keep[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = False
        px = img[Y0:Y1, X0:X1][keep]
        paper = bright_median(px) if len(px) > 200 else white
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[:, :, 0] *= 100 / 255
    pl = cv2.cvtColor(np.uint8([[paper]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    pl[0] *= 100 / 255
    far = np.sqrt(((lab - pl) ** 2).sum(axis=2)) > 8                # pixels that do not look like paper
    if far.mean() < 0.04:
        return None, "I cannot see a highlight colour inside that box. Draw the box around the highlight."
    q = np.floor(lab[far] / 8).astype(np.int32)
    key = q[:, 0] * 1024 + (q[:, 1] + 16) * 32 + (q[:, 2] + 16)
    vals, cnt = np.unique(key, return_counts=True)
    seed = np.median(roi[far][key == vals[cnt.argmax()]], axis=0).astype(np.uint8)
    if local:
        # lighting changes the brightness of a highlight but not its colour, so select by colour (chroma), not by one fixed shade
        chroma_far = np.hypot(lab[:, :, 1] - pl[1], lab[:, :, 2] - pl[2]) > 8
        region = mask_to_region(chroma_far if chroma_far.mean() >= 0.04 else far, roi.shape)
        if region is None:
            return None, "No highlight found inside that box."
    else:
        region, err = select_region(roi, seed, tol, checks=False)
        if region is None:
            return None, err
    if local:
        # uneven lighting: estimate the background locally (closing removes the dark text), divide it out, then stretch
        k = int(np.clip(min(roi.shape[:2]) * 0.12, 15, 51)) | 1
        bg = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(np.float32)
        bg = cv2.GaussianBlur(bg, (0, 0), k / 3)
        ratio = np.clip(roi.astype(np.float32) / np.maximum(bg, 1), 0, 1.2)
        rg = ratio.mean(axis=2)[region > 0]
        skew = float(((rg - rg.mean()) ** 3).mean() / (rg.std() ** 3 + 1e-9))
        if (1 - np.percentile(rg, 0.5)) < 0.05 or skew > -0.5:
            return None, "No separable text signal in that highlight. It may be solid, or the lighting may be uneven: tick 'Uneven lighting (photo)' and try again."
        lo = np.percentile(ratio[region > 0], 0.5, axis=0)
        target = (np.clip((ratio - lo) / np.maximum(1 - lo, 0.05), 0, 1) * paper).astype(np.float32)
    else:
        fit = line_fit(roi, region)
        if fit is None or not fit["ok"]:
            return None, "No separable text signal in that highlight. It may be solid, or the lighting may be uneven: tick 'Uneven lighting (photo)' and try again."
        t = (roi.astype(np.float32) - fit["mu"]) @ fit["axis"]
        sc = np.clip((t - fit["lo"]) / max(fit["bg"] - fit["lo"], 1.0), 0, 1)
        target = (sc[..., None] * paper).astype(np.float32)
    soft = cv2.GaussianBlur(cv2.dilate(region, np.ones((5, 5), np.uint8)).astype(np.float32), (7, 7), 0)
    prep = {"box": (x0, y0, x1, y1), "orig": roi.copy(), "target": target, "M": soft,
            "removed": np.zeros(roi.shape[:2], np.float32), "id": time.time()}
    return prep, ("Box ready. Rub inside it: each pass removes one layer, and only the highlight is touched. "
                  "Paper colour used (BGR): " + str(paper.astype(int).tolist()))


class App:
    def __init__(self, root):
        self.root = root
        root.title("Dehighlight  -  build 21 Dec 2026: box rub + uneven-light mode")
        root.geometry("1100x720")

        self.img = None          # working image (BGR)
        self.orig = None         # untouched original
        self.history = []
        self.zoom = 1.0
        self.ox = 0.0            # canvas position of image top-left
        self.oy = 0.0
        self.tk_img = None
        self.stroke = []
        self.last = (0, 0)
        self.pan_start = None
        self.show_orig = False
        self.last_seed = None   # last highlight colour clicked (used by Batch)
        self.mode = tk.StringVar(value="auto")
        self.brush = tk.IntVar(value=20)
        self.tol = tk.IntVar(value=12)
        self.strength = tk.IntVar(value=10)     # % of the highlight removed per pass
        self.soft = tk.IntVar(value=60)         # brush edge softness
        self.opacity = tk.IntVar(value=70)      # guess of highlight thickness (translucent mode)
        self.blend = tk.StringVar(value="normal")
        self.enhance = tk.BooleanVar(value=True)
        self.rstr = tk.IntVar(value=100)       # how strongly REVEAL replaces the original
        self.hl = None                          # picked highlight colour (BGR)
        self.drag0 = None                       # box tool state
        self.bbox = self.pbox = self.bprep = None
        self.uneven = tk.BooleanVar(value=False)
        self.b_acc = self.b_rem0 = self.b_img0 = None
        self.b_last = (0, 0)
        self.paper = np.array([255, 255, 255], np.float32)
        self.rub_base = self.rub_acc = self.rub_prm = self.rub_img0 = self.rub_rem0 = None
        self.rub_orig = self.removed = self.rub_box = None
        self.rub_sid = 0
        self.rub_last = (0, 0)
        self._t = 0.0
        self.mode.set("rub")

        bar = tk.Frame(root, padx=6, pady=6)
        bar.pack(fill="x")
        tk.Button(bar, text="Open", command=self.open_file).pack(side="left", padx=2)
        tk.Button(bar, text="Save", command=self.save_file).pack(side="left", padx=2)
        tk.Button(bar, text="Undo", command=self.undo).pack(side="left", padx=2)
        tk.Button(bar, text="Reset", command=self.reset).pack(side="left", padx=2)
        tk.Button(bar, text="Fit", command=self.fit).pack(side="left", padx=2)
        tk.Button(bar, text="Batch (smart)...", command=self.batch_smart).pack(side="left", padx=2)
        cmp_btn = tk.Button(bar, text="Hold: Original")
        cmp_btn.pack(side="left", padx=2)
        cmp_btn.bind("<ButtonPress-1>", lambda e: self.set_orig(True))
        cmp_btn.bind("<ButtonRelease-1>", lambda e: self.set_orig(False))
        tk.Label(bar, text=" | ").pack(side="left")
        tk.Radiobutton(bar, text="Auto Highlight", variable=self.mode, value="auto").pack(side="left")
        tk.Radiobutton(bar, text="Paint Erase", variable=self.mode, value="paint").pack(side="left")
        tk.Label(bar, text=" Brush").pack(side="left")
        tk.Scale(bar, from_=3, to=80, orient="horizontal", variable=self.brush, length=90).pack(side="left")
        tk.Label(bar, text=" Tolerance").pack(side="left")
        tk.Scale(bar, from_=3, to=40, orient="horizontal", variable=self.tol, length=90).pack(side="left")

        bar2 = tk.Frame(root, padx=6, pady=2)
        bar2.pack(fill="x")
        tk.Radiobutton(bar2, text="Rub to reveal", variable=self.mode, value="rub").pack(side="left")
        tk.Button(bar2, text="1. Pick highlight colour", command=lambda: self.start_pick("pick_hl")).pack(side="left", padx=3)
        tk.Button(bar2, text="2. Pick paper colour (optional)", command=lambda: self.start_pick("pick_paper")).pack(side="left", padx=3)
        tk.Radiobutton(bar2, text="Translucent", variable=self.blend, value="normal").pack(side="left")
        tk.Radiobutton(bar2, text="Marker (multiply)", variable=self.blend, value="multiply").pack(side="left")
        tk.Checkbutton(bar2, text="Enhance view (display only)", variable=self.enhance, command=self.redraw).pack(side="left", padx=6)
        tk.Button(bar2, text="Save enhanced...", command=lambda: self.save_file(True)).pack(side="left")
        tk.Button(bar2, text="Inspect file...", command=self.inspect).pack(side="left", padx=3)
        bar3 = tk.Frame(root, padx=6, pady=0)
        bar3.pack(fill="x")
        for label, var, lo, hi in (("Removed per pass %", self.strength, 2, 40), ("Softness", self.soft, 0, 100), ("Opacity guess %", self.opacity, 30, 98), ("Reveal strength %", self.rstr, 20, 100)):
            tk.Label(bar3, text=label).pack(side="left")
            tk.Scale(bar3, from_=lo, to=hi, orient="horizontal", variable=var, length=110).pack(side="left", padx=(2, 10))
        tk.Button(bar3, text="AUTO-REVERSE highlight", bg="#2f6fed", fg="white",
                  command=lambda: self.start_pick("autorev")).pack(side="left", padx=6)
        tk.Button(bar3, text="REVEAL (model-free)", bg="#1f9d55", fg="white",
                  command=lambda: self.start_pick("reveal")).pack(side="left", padx=3)
        tk.Button(bar3, text="Diagnose highlight", command=lambda: self.start_pick("diag")).pack(side="left", padx=3)
        bar4 = tk.Frame(root, padx=6, pady=2)
        bar4.pack(fill="x")
        tk.Label(bar4, text="BOX RUB:", font=("TkDefaultFont", 9, "bold")).pack(side="left")
        tk.Button(bar4, text="1. Box the highlight", bg="#c0392b", fg="white", command=lambda: self.start_pick("box")).pack(side="left", padx=3)
        tk.Button(bar4, text="2. Box clean paper (optional)", command=lambda: self.start_pick("paperbox")).pack(side="left", padx=3)
        tk.Radiobutton(bar4, text="3. Rub inside the box", variable=self.mode, value="boxrub").pack(side="left", padx=3)
        tk.Button(bar4, text="Reveal all in box", command=self.box_reveal_all).pack(side="left", padx=3)
        tk.Checkbutton(bar4, text="Uneven lighting (photo)", variable=self.uneven).pack(side="left", padx=6)

        self.canvas = tk.Canvas(root, bg="#2b2b2b", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        self.status = tk.Label(root, text="Open an image to start", anchor="w")
        self.status.pack(fill="x")

        c = self.canvas
        c.bind("<Configure>", lambda e: self.redraw())
        c.bind("<ButtonPress-1>", self.on_down)
        c.bind("<B1-Motion>", self.on_drag)
        c.bind("<ButtonRelease-1>", self.on_up)
        c.bind("<MouseWheel>", self.on_wheel)
        for b in (2, 3):
            c.bind(f"<ButtonPress-{b}>", self.pan_begin)
            c.bind(f"<B{b}-Motion>", self.pan_move)
        root.bind("<Control-o>", lambda e: self.open_file())
        root.bind("<Control-s>", lambda e: self.save_file())
        root.bind("<Control-z>", lambda e: self.undo())
        root.bind("<KeyPress-c>", lambda e: self.set_orig(True))
        root.bind("<KeyRelease-c>", lambda e: self.set_orig(False))
        root.bind("<KeyPress-f>", lambda e: self.fit())

    # ---------- file ----------
    def open_file(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.webp")])
        if not path:
            return
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            messagebox.showerror("Error", "Could not open that image.")
            return
        self.img, self.orig, self.history = img, img.copy(), []
        self.bprep = self.bbox = self.pbox = None
        self.rub_orig = None
        self.path = path
        self.status.config(text=f"Opened {path}")
        self.fit()

    def save_file(self, enhanced=False):
        if self.img is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=".png",
                                            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if not path:
            return
        ok, buf = cv2.imencode("." + path.rsplit(".", 1)[-1].lower(), enhance(self.img) if enhanced else self.img)
        if ok:
            buf.tofile(path)
            self.status.config(text=f"Saved {path}")

    def batch_smart(self):
        folder = filedialog.askdirectory(title="Choose the folder of photos or screenshots")
        if not folder:
            return
        seed = None
        if self.hl is not None and messagebox.askyesno(
                "Batch", "Use the highlight colour you picked?\n\nYes = that colour only (fastest, safest).\n"
                         "No = let the app find highlights in each photo by itself."):
            seed = self.hl.astype(np.uint8)
        self.status.config(text="Batch running...")

        def job():
            rows = batch_run(folder, seed, self.tol.get(), self.rstr.get() / 100, "reveal",
                             progress=lambda i, n, f: self.root.after(0, lambda: self.status.config(text=f"Batch {i}/{n}: {f}")))
            self.root.after(0, lambda: self.batch_done(folder, rows))
        threading.Thread(target=job, daemon=True).start()

    def batch_done(self, folder, rows):
        ok = sum(r["status"].startswith("revealed") for r in rows)
        out = os.path.join(folder, "dehighlighted")
        self.status.config(text=f"Batch done: {ok} revealed, {len(rows) - ok} need a look.")
        messagebox.showinfo("Batch finished", f"{ok} of {len(rows)} photos revealed.\n{len(rows) - ok} need a look "
                            f"(see report.csv and the review_*.jpg sheets).\n\nSaved in:\n{out}\nYour originals were not changed.")
        try:
            os.startfile(out)
        except Exception:
            pass

    def batch(self):
        """Apply Auto Highlight (last clicked colour + current tolerance) to a whole folder."""
        if self.last_seed is None:
            messagebox.showinfo("Batch", "First open one image and click on its highlight with "
                                "Auto Highlight, so the app knows which colour to remove.\n"
                                "Then press Batch folder...")
            return
        folder = filedialog.askdirectory(title="Choose the folder of images")
        if not folder:
            return
        exts = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
        files = [f for f in os.listdir(folder) if f.lower().endswith(exts)]
        if not files:
            messagebox.showinfo("Batch", "No images found in that folder.")
            return
        out = os.path.join(folder, "cleaned")
        if not messagebox.askyesno("Batch", f"Clean {len(files)} image(s)?\n"
                                   f"Results go in:\n{out}\n(originals are not touched)"):
            return
        os.makedirs(out, exist_ok=True)
        done = 0
        for i, f in enumerate(files, 1):
            img = cv2.imdecode(np.fromfile(os.path.join(folder, f), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            res = remove_highlight(img, self.last_seed, self.tol.get())
            ok, buf = cv2.imencode(".png", res)
            if ok:
                buf.tofile(os.path.join(out, os.path.splitext(f)[0] + ".png"))
                done += 1
            self.status.config(text=f"Batch {i}/{len(files)}")
            self.root.update_idletasks()
        self.status.config(text=f"Batch done: {done} image(s) saved in {out}")
        messagebox.showinfo("Batch", f"Done. {done} image(s) saved in:\n{out}")

    # ---------- view ----------
    def fit(self):
        if self.img is None:
            return
        cw, ch = max(self.canvas.winfo_width(), 1), max(self.canvas.winfo_height(), 1)
        h, w = self.img.shape[:2]
        self.zoom = min(cw / w, ch / h)
        self.ox = (cw - w * self.zoom) / 2
        self.oy = (ch - h * self.zoom) / 2
        self.redraw()

    def redraw(self):
        self.canvas.delete("all")
        if self.img is None:
            return
        src = self.orig if self.show_orig else self.img
        cw, ch = max(self.canvas.winfo_width(), 1), max(self.canvas.winfo_height(), 1)
        h, w = src.shape[:2]
        z = self.zoom
        x0 = max(int(math.floor(-self.ox / z)), 0)
        y0 = max(int(math.floor(-self.oy / z)), 0)
        x1 = min(int(math.ceil((cw - self.ox) / z)), w)
        y1 = min(int(math.ceil((ch - self.oy) / z)), h)
        if x1 <= x0 or y1 <= y0:
            return
        crop = src[y0:y1, x0:x1]
        dw, dh = max(int(round((x1 - x0) * z)), 1), max(int(round((y1 - y0) * z)), 1)
        interp = cv2.INTER_AREA if z < 1 else (cv2.INTER_NEAREST if z >= 4 else cv2.INTER_LINEAR)
        view = cv2.resize(crop, (dw, dh), interpolation=interp)
        if self.enhance.get():
            view = enhance(view)
        self.tk_img = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)))
        self.canvas.create_image(self.ox + x0 * z, self.oy + y0 * z, image=self.tk_img, anchor="nw")
        for rect, colour in ((self.bbox, "#ff4d4d"), (self.pbox, "#3ddc84")):
            if rect:
                self.canvas.create_rectangle(self.ox + rect[0] * z, self.oy + rect[1] * z, self.ox + rect[2] * z,
                                             self.oy + rect[3] * z, outline=colour, dash=(5, 3), width=2)
        label = "ORIGINAL (release to return)" if self.show_orig else "edited"
        self.status.config(text=f"Zoom {z * 100:.0f}%  |  showing {label}")

    def to_img(self, x, y):
        h, w = self.img.shape[:2]
        ix = int((x - self.ox) / self.zoom)
        iy = int((y - self.oy) / self.zoom)
        return min(max(ix, 0), w - 1), min(max(iy, 0), h - 1)

    def on_wheel(self, e):
        if self.img is None:
            return
        new = self.zoom * (1.15 if e.delta > 0 else 1 / 1.15)
        new = min(max(new, 0.03), 32)
        k = new / self.zoom
        self.ox = e.x - (e.x - self.ox) * k
        self.oy = e.y - (e.y - self.oy) * k
        self.zoom = new
        self.redraw()

    def pan_begin(self, e):
        self.pan_start = (e.x, e.y)

    def pan_move(self, e):
        if self.img is None or self.pan_start is None:
            return
        self.ox += e.x - self.pan_start[0]
        self.oy += e.y - self.pan_start[1]
        self.pan_start = (e.x, e.y)
        self.redraw()

    def set_orig(self, on):
        if self.img is None or on == self.show_orig:
            return
        self.show_orig = on
        self.redraw()

    # ---------- editing ----------
    def push(self):
        self.rub_orig = None                    # any other edit ends the rubbing session
        self.bprep = None
        self.history.append(("full", self.img.copy()))
        if len(self.history) > 12:
            self.history.pop(0)

    def undo(self):
        if not self.history:
            return
        entry = self.history.pop()
        if entry[0] == "full":
            self.img = entry[1]
            self.rub_orig = None
            self.bprep = None
        elif entry[0] == "bpatch":
            _, pid, y0, y1, x0, x1, ip, rp = entry
            self.img[y0:y1, x0:x1] = ip
            if self.bprep is not None and self.bprep["id"] == pid:
                self.bprep["removed"] = rp
        else:
            _, sid, y0, y1, x0, x1, ip, rp = entry
            self.img[y0:y1, x0:x1] = ip
            if self.rub_orig is not None and sid == self.rub_sid:
                self.removed[y0:y1, x0:x1] = rp
        self.redraw()

    def reset(self):
        if self.img is None:
            return
        self.push()
        self.img = self.orig.copy()
        self.redraw()

    # ---------- auto-reverse and file inspection ----------
    def autorev(self, e):
        x, y = self.to_img(e.x, e.y)
        seed = np.median(self.img[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3].reshape(-1, 3), axis=0).astype(np.uint8)
        out, info = auto_reverse(self.img, seed, self.tol.get())
        self.mode.set("rub")
        if out is None:
            self.status.config(text=info)
            return
        self.push()
        self.img = out
        self.hl, self.paper = info["hl"], info["paper"]
        self.blend.set(info["blend"])
        self.opacity.set(int(info["opacity"] * 100))
        self.redraw()
        self.status.config(text=info["text"])

    def inspect(self):
        path = getattr(self, "path", None)
        if not path:
            messagebox.showinfo("Inspect", "Open an image file first.")
            return
        report, blobs = inspect_file(path)
        if blobs:
            folder = os.path.splitext(path)[0] + "_embedded"
            os.makedirs(folder, exist_ok=True)
            for name, blob in blobs:
                with open(os.path.join(folder, name), "wb") as f:
                    f.write(blob)
            report += f"\n\nSaved to this folder:\n{folder}"
        win = tk.Toplevel(self.root)
        win.title("File inspection")
        box = tk.Text(win, width=100, height=30, wrap="word")
        box.pack(fill="both", expand=True)
        box.insert("1.0", report)

    def reveal(self, e, diagnose=False):
        x, y = self.to_img(e.x, e.y)
        seed = np.median(self.img[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3].reshape(-1, 3), axis=0).astype(np.uint8)
        region, err = select_region(self.img, seed, self.tol.get())
        self.mode.set("rub")
        if region is None:
            self.status.config(text=err)
            return
        fit = line_fit(self.img, region)
        if diagnose:
            report = diagnose_text(self.img, region, fit, getattr(self, "path", None))
            win = tk.Toplevel(self.root)
            win.title("Diagnosis (select all, copy, paste to Claude)")
            box = tk.Text(win, width=100, height=18, wrap="word")
            box.pack(fill="both", expand=True)
            box.insert("1.0", report)
            self.status.config(text="Diagnosis ready. Copy the text and send it.")
            return
        if fit is None:
            self.status.config(text="That area is too small to analyse. Raise Tolerance and try again.")
            return
        if not fit["ok"]:
            self.status.config(text=f"No separable text signal ({fit['bg'] - fit['lo']:.1f} levels vs noise {fit['noise']:.1f}). "
                                    "Press Diagnose highlight and send me the numbers.")
            return
        self.push()
        self.img = reveal_region(self.img, region, fit, self.rstr.get() / 100)
        self.redraw()
        self.status.config(text=f"Revealed: text signal {fit['bg'] - fit['lo']:.0f} levels over noise {fit['noise']:.1f}. "
                                "Too harsh? Undo, lower Reveal strength, and click again.")

    # ---------- box rub ----------
    def box_preview(self, e):
        self.canvas.delete("boxprev")
        self.canvas.create_rectangle(self.ox + self.drag0[0] * self.zoom, self.oy + self.drag0[1] * self.zoom, e.x, e.y,
                                     outline="#ff4d4d", dash=(4, 3), width=2, tags="boxprev")

    def box_finish(self, e):
        x, y = self.to_img(e.x, e.y)
        a, self.drag0 = self.drag0, None
        self.canvas.delete("boxprev")
        rect = (min(a[0], x), min(a[1], y), max(a[0], x), max(a[1], y))
        if rect[2] - rect[0] < 20 or rect[3] - rect[1] < 12:
            self.status.config(text="That box is too small. Drag a bigger rectangle.")
            return
        if self.mode.get() == "paperbox":
            self.pbox = rect
        else:
            self.bbox = rect
        if self.bbox is None:
            self.status.config(text="Paper box saved. Now press '1. Box the highlight' and draw the highlight box.")
            self.redraw()
            return
        self.bprep, msg = prepare_box(self.img, self.bbox, self.pbox, self.tol.get(), self.uneven.get())
        self.mode.set("boxrub" if self.bprep else "box")
        self.status.config(text=msg)
        self.redraw()

    def box_begin(self, e):
        p = self.bprep
        if p is None:
            self.status.config(text="First press '1. Box the highlight' and draw a box around it.")
            return
        x0, y0, x1, y1 = p["box"]
        self.b_img0 = self.img[y0:y1, x0:x1].copy()
        self.b_rem0 = p["removed"].copy()
        self.b_acc = np.zeros(p["removed"].shape, np.float32)
        self.b_last = self.to_img(e.x, e.y)
        self.box_stamp(*self.b_last)
        self.redraw()

    def box_stamp(self, cx, cy):
        p = self.bprep
        x0, y0, _, _ = p["box"]
        h, w = p["orig"].shape[:2]
        cx, cy = cx - x0, cy - y0
        r = max(self.brush.get() // 2, 1)
        a0, a1, b0, b1 = max(cx - r, 0), min(cx + r + 1, w), max(cy - r, 0), min(cy + r + 1, h)
        if a0 >= a1 or b0 >= b1:
            return
        yy, xx = np.ogrid[b0:b1, a0:a1]
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / r
        hard = 1 - 0.9 * self.soft.get() / 100
        acc = self.b_acc[b0:b1, a0:a1]
        np.maximum(acc, np.clip((1 - d) / (1 - hard + 1e-6), 0, 1).astype(np.float32), out=acc)
        R = np.minimum(self.b_rem0[b0:b1, a0:a1] + acc * self.strength.get() / 100, 1.0)
        p["removed"][b0:b1, a0:a1] = R
        k = (R * p["M"][b0:b1, a0:a1])[..., None]                     # only highlight pixels carry weight
        self.img[y0 + b0:y0 + b1, x0 + a0:x0 + a1] = (p["orig"][b0:b1, a0:a1] * (1 - k) + p["target"][b0:b1, a0:a1] * k).astype(np.uint8)

    def box_move(self, e):
        x, y = self.to_img(e.x, e.y)
        lx, ly = self.b_last
        n = max(int(math.hypot(x - lx, y - ly) / max(self.brush.get() * 0.2, 1)), 1)
        for i in range(1, n + 1):
            self.box_stamp(int(lx + (x - lx) * i / n), int(ly + (y - ly) * i / n))
        self.b_last = (x, y)
        if time.time() - self._t > 0.03:
            self._t = time.time()
            self.redraw()

    def box_stroke_end(self):
        x0, y0, x1, y1 = self.bprep["box"]
        self.history.append(("bpatch", self.bprep["id"], y0, y1, x0, x1, self.b_img0, self.b_rem0))
        if len(self.history) > 12:
            self.history.pop(0)
        self.b_acc = self.b_rem0 = self.b_img0 = None
        self.redraw()
        self.status.config(text="Pass done. Rub the same spot again for another layer. Only the highlight inside the box changes.")

    def box_reveal_all(self):
        p = self.bprep
        if p is None:
            self.status.config(text="First press '1. Box the highlight' and draw a box around it.")
            return
        x0, y0, x1, y1 = p["box"]
        self.history.append(("bpatch", p["id"], y0, y1, x0, x1, self.img[y0:y1, x0:x1].copy(), p["removed"].copy()))
        p["removed"][:] = 1.0
        k = p["M"][..., None]
        self.img[y0:y1, x0:x1] = (p["orig"] * (1 - k) + p["target"] * k).astype(np.uint8)
        self.redraw()
        self.status.config(text="Revealed everything inside the box. Undo takes it back.")

    # ---------- rub to reveal ----------
    def start_pick(self, which):
        if self.img is None:
            return
        self.mode.set(which)
        self.status.config(text={"pick_hl": "Click a plain part of the HIGHLIGHT (no text on it).",
                                 "pick_paper": "Click clean background next to the highlight (skip this if the page is white).",
                                 "autorev": "Click anywhere on the highlight. The app works out the brush type and reverses it.",
                                 "reveal": "Click a plain part of the highlight. The app finds the text/background line and stretches it.",
                                 "diag": "Click a plain part of the highlight to measure how much text signal it holds.",
                                 "box": "Drag a box around the highlight. Everything outside the box stays exactly as it is.",
                                 "paperbox": "Drag a box over clean paper next to the highlight. That shows the app what the result should look like."}[which])

    def pick(self, e, which):
        x, y = self.to_img(e.x, e.y)
        c = np.median(self.img[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3].reshape(-1, 3), axis=0).astype(np.float32)
        if which == "hl":
            self.hl = c
        else:
            self.paper = c
        self.mode.set("rub")
        passes = math.ceil(100 / max(self.strength.get(), 1))
        self.status.config(text=f"Picked colour (BGR) {c.astype(int).tolist()}. Now rub over the highlight: "
                                f"about {passes} passes remove it fully. Drag again for each layer.")

    def rub_begin(self, e):
        if self.hl is None:
            self.status.config(text="First press '1. Pick highlight colour' and click the highlight.")
            return
        if self.rub_orig is None or self.rub_orig.shape != self.img.shape:
            self.rub_orig = self.img.copy()     # rubbing always recomputes from this untouched copy
            self.removed = np.zeros(self.img.shape[:2], np.float32)
            self.rub_sid += 1
        self.rub_img0 = self.img.copy()         # state before this stroke (for Undo)
        self.rub_rem0 = self.removed.copy()
        self.rub_base = self.rub_img0
        self.rub_box = None
        self.rub_acc = np.zeros(self.img.shape[:2], np.float32)
        self.rub_prm = layer_params(self.hl, self.paper, self.blend.get(), self.opacity.get() / 100)
        self.rub_last = self.to_img(e.x, e.y)
        self.rub_stamp(*self.rub_last)
        self.redraw()

    def rub_stamp(self, cx, cy):
        h, w = self.img.shape[:2]
        r = max(self.brush.get() // 2, 1)
        x0, x1, y0, y1 = max(cx - r, 0), min(cx + r + 1, w), max(cy - r, 0), min(cy + r + 1, h)
        if x0 >= x1 or y0 >= y1:
            return
        yy, xx = np.ogrid[y0:y1, x0:x1]
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / r
        hard = 1 - 0.9 * self.soft.get() / 100
        wgt = np.clip((1 - d) / (1 - hard + 1e-6), 0, 1).astype(np.float32)
        acc = self.rub_acc[y0:y1, x0:x1]
        np.maximum(acc, wgt, out=acc)           # one stroke removes at most one layer at each pixel
        R = np.minimum(self.rub_rem0[y0:y1, x0:x1] + acc * self.strength.get() / 100, 1.5)
        self.removed[y0:y1, x0:x1] = R
        self.img[y0:y1, x0:x1] = rub_roi(self.rub_orig[y0:y1, x0:x1], R, self.blend.get(), self.rub_prm)
        b = self.rub_box
        self.rub_box = [x0, y0, x1, y1] if b is None else [min(b[0], x0), min(b[1], y0), max(b[2], x1), max(b[3], y1)]

    def rub_move(self, e):
        x, y = self.to_img(e.x, e.y)
        lx, ly = self.rub_last
        n = max(int(math.hypot(x - lx, y - ly) / max(self.brush.get() * 0.2, 1)), 1)
        for i in range(1, n + 1):
            self.rub_stamp(int(lx + (x - lx) * i / n), int(ly + (y - ly) * i / n))
        self.rub_last = (x, y)
        if time.time() - self._t > 0.03:
            self._t = time.time()
            self.redraw()

    def rub_end(self):
        if self.rub_box:
            x0, y0, x1, y1 = self.rub_box
            self.history.append(("patch", self.rub_sid, y0, y1, x0, x1,
                                 self.rub_img0[y0:y1, x0:x1].copy(), self.rub_rem0[y0:y1, x0:x1].copy()))
            if len(self.history) > 12:
                self.history.pop(0)
        self.rub_base = self.rub_acc = self.rub_img0 = self.rub_rem0 = None
        self.redraw()
        self.status.config(text="Pass done. Drag over the same spot again to remove another layer (Undo removes a pass).")

    def on_down(self, e):
        if self.img is None or self.show_orig:
            return
        m = self.mode.get()
        if m == "autorev":
            self.autorev(e)
            return
        if m in ("reveal", "diag"):
            self.reveal(e, m == "diag")
            return
        if m in ("box", "paperbox"):
            self.drag0 = self.to_img(e.x, e.y)
            return
        if m == "boxrub":
            self.box_begin(e)
            return
        if m in ("pick_hl", "pick_paper"):
            self.pick(e, "hl" if m == "pick_hl" else "paper")
            return
        if m == "rub":
            self.rub_begin(e)
            return
        if self.mode.get() == "auto":
            x, y = self.to_img(e.x, e.y)
            patch = self.img[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3].reshape(-1, 3)
            seed = np.median(patch, axis=0).astype(np.uint8)
            self.last_seed = seed.copy()
            new = remove_highlight(self.img, seed, self.tol.get())
            if np.array_equal(new, self.img):
                self.status.config(text="Nothing recoverable there (a solid highlight hides its content for good).")
                return
            self.push()
            self.img = new
            self.redraw()
        else:
            self.stroke = [self.to_img(e.x, e.y)]
            self.last = (e.x, e.y)

    def on_drag(self, e):
        if self.drag0 is not None:
            self.box_preview(e)
            return
        if self.b_acc is not None:
            self.box_move(e)
            return
        if self.rub_base is not None:
            self.rub_move(e)
            return
        if self.img is None or self.mode.get() != "paint" or not self.stroke:
            return
        self.stroke.append(self.to_img(e.x, e.y))
        r = max(int(self.brush.get() * self.zoom / 2), 1)
        self.canvas.create_line(*self.last, e.x, e.y, fill="red", width=r * 2,
                                capstyle="round", stipple="gray50")
        self.last = (e.x, e.y)

    def on_up(self, e):
        if self.drag0 is not None:
            self.box_finish(e)
            return
        if self.b_acc is not None:
            self.box_stroke_end()
            return
        if self.rub_base is not None:
            self.rub_end()
            return
        if self.img is None or self.mode.get() != "paint" or not self.stroke:
            return
        h, w = self.img.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        pts, thick = self.stroke, self.brush.get()
        if len(pts) == 1:
            cv2.circle(mask, pts[0], max(thick // 2, 1), 255, -1)
        for a, b in zip(pts, pts[1:]):
            cv2.line(mask, a, b, 255, thick)
        self.stroke = []
        self.push()
        self.img = cv2.inpaint(self.img, mask, 5, cv2.INPAINT_TELEA)
        self.redraw()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "batch":
        raise SystemExit(cli(sys.argv[2:]))
    root = tk.Tk()
    App(root)
    root.mainloop()