/* Deep reveal: stretches whatever is left under a highlight, inside the box.
   Load AFTER the main <script> in index.html. */
(() => {
  const VIEWS = ['combined', 'red', 'green', 'blue', 'fine detail'];
  let view = 0, lastBox = null;

  const btn = document.createElement('button');
  btn.textContent = 'Deep reveal';
  btn.className = 'primary';
  $('boxp').prepend(btn);

  // Spread the darkest..brightest values over 0..255
  function stretch(v) {
    const s = Float32Array.from(v).sort();
    let lo = s[Math.floor(s.length * .005)], hi = s[Math.floor(s.length * .995)];
    if (hi <= lo) { lo = s[0]; hi = s[s.length - 1]; }
    const d = Math.max(hi - lo, 1e-3);
    return v.map(x => clamp((x - lo) / d, 0, 1) * 255);
  }

  function deep() {
    if (!cur || !boxA) { toast('Draw a box INSIDE the highlight first.'); return; }
    const [x0, y0, x1, y1] = boxA, rw = x1 - x0, rh = y1 - y0, N = rw * rh;

    // Always work from the untouched pixels of this box
    let orig = bprep && bprep.box === boxA ? bprep.orig : null;
    if (!orig) {
      orig = new Uint8ClampedArray(N * 4);
      for (let y = 0; y < rh; y++)
        orig.set(cur.data.subarray(((y0 + y) * W + x0) * 4, ((y0 + y) * W + x1) * 4), y * rw * 4);
    }

    const colours = new Set();
    for (let i = 0; i < N; i++)
      colours.add(orig[i * 4] << 16 | orig[i * 4 + 1] << 8 | orig[i * 4 + 2]);
    if (colours.size === 1) {
      toast('Solid: every pixel is identical. Nothing is left to reveal here.', 4500);
      return;
    }

    if (lastBox !== boxA) { view = 0; lastBox = boxA; }
    const name = VIEWS[view];
    let v = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      const k = i * 4;
      v[i] = view >= 1 && view <= 3 ? orig[k + view - 1] : (orig[k] + orig[k + 1] + orig[k + 2]) / 3;
    }
    if (view === 4) {                       // remove uneven shading
      const bg = smooth(v, rw, rh, 12);
      v = v.map((x, i) => x - bg[i]);
    }
    v = stretch(v);
    view = (view + 1) % VIEWS.length;

    const target = new Float32Array(N * 3);
    for (let i = 0; i < N; i++) target.fill(v[i], i * 3, i * 3 + 3);

    const before = copy(cur);
    before.brem = bprep && bprep.box === boxA ? new Float32Array(bprep.removed) : new Float32Array(N);
    bprep = { box: boxA, rw, rh, orig, target, M: new Float32Array(N).fill(1),
              removed: new Float32Array(N).fill(1), paper: [255, 255, 255], id: Math.random() };
    before.bid = bprep.id;
    hist.push(before); if (hist.length > 8) hist.shift(); fwd = [];

    for (let y = 0; y < rh; y++)
      for (let x = 0; x < rw; x++) boxPix(cur.data, W, bprep, y * rw + x, x, y, 1);
    wc.getContext('2d').putImageData(cur, 0, 0);
    det = null; dirty = true;
    setMode('brb'); render();
    toast(`View: ${name} (${colours.size} colours). Tap again for the next view. Speckle only means nothing readable.`, 5000);
  }
  btn.onclick = deep;

  // Fix: allow drawing a new box when the old one has expired
  const down = cv.onpointerdown;
  cv.onpointerdown = e => { if (mode === 'brb' && !bprep) setMode('box'); down(e); };
})();