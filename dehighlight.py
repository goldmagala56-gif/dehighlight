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
import io
import math
import os
import re
import time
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
    region = cv2.morphologyEx(core, cv2.MORPH_CLOSE, k)            # also covers the text sitting inside the highlight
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


class App:
    def __init__(self, root):
        self.root = root
        root.title("Dehighlight")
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
        self.hl = None                          # picked highlight colour (BGR)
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
        tk.Button(bar, text="Batch folder...", command=self.batch).pack(side="left", padx=2)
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
        for label, var, lo, hi in (("Removed per pass %", self.strength, 2, 40), ("Softness", self.soft, 0, 100), ("Opacity guess %", self.opacity, 30, 98)):
            tk.Label(bar3, text=label).pack(side="left")
            tk.Scale(bar3, from_=lo, to=hi, orient="horizontal", variable=var, length=110).pack(side="left", padx=(2, 10))
        tk.Button(bar3, text="AUTO-REVERSE highlight", bg="#2f6fed", fg="white",
                  command=lambda: self.start_pick("autorev")).pack(side="left", padx=6)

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

    # ---------- rub to reveal ----------
    def start_pick(self, which):
        if self.img is None:
            return
        self.mode.set(which)
        self.status.config(text={"pick_hl": "Click a plain part of the HIGHLIGHT (no text on it).",
                                 "pick_paper": "Click clean background next to the highlight (skip this if the page is white).",
                                 "autorev": "Click anywhere on the highlight. The app works out the brush type and reverses it."}[which])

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
    root = tk.Tk()
    App(root)
    root.mainloop()