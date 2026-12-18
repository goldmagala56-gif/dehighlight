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
import math
import os
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk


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
        self.status.config(text=f"Opened {path}")
        self.fit()

    def save_file(self):
        if self.img is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=".png",
                                            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if not path:
            return
        ok, buf = cv2.imencode("." + path.rsplit(".", 1)[-1].lower(), self.img)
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
        self.history.append(self.img.copy())
        if len(self.history) > 30:
            self.history.pop(0)

    def undo(self):
        if self.history:
            self.img = self.history.pop()
            self.redraw()

    def reset(self):
        if self.img is None:
            return
        self.push()
        self.img = self.orig.copy()
        self.redraw()

    def on_down(self, e):
        if self.img is None or self.show_orig:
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
        if self.img is None or self.mode.get() != "paint" or not self.stroke:
            return
        self.stroke.append(self.to_img(e.x, e.y))
        r = max(int(self.brush.get() * self.zoom / 2), 1)
        self.canvas.create_line(*self.last, e.x, e.y, fill="red", width=r * 2,
                                capstyle="round", stipple="gray50")
        self.last = (e.x, e.y)

    def on_up(self, e):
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