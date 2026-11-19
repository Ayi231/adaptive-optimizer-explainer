/* Adaptive Optimizers — a scroll-driven explainer with a 3D optimizer lab.
   Plain JavaScript, no dependencies, no build step.
   1. Core math (pure; loadable in Node for tests)
   2. Helpers   3. 3D scene   4. Overlays   5. Lab   6. Story (and the title screen)   8. Scroll, loop, init */
(function () {
  'use strict';

  /* ==================================================================
     1. Core math
     ================================================================== */
  var BETA2 = 0.999;                 // Adam second-moment decay
  var EPS = 1e-8;                    // Adam epsilon
  var DEFAULT_START_UV = [-3.2, 1.5];// default start in valley coordinates (along, across)
  var LIMIT = 4;                     // parameter axes fixed to [-4, 4] x [-4, 4]
  var DIVERGE_AT = 1e6;

  // L(θ) = ½ θᵀHθ, H = R(φ) diag(1, κ) R(φ)ᵀ: curvature 1 along the valley, κ across it.
  // The start point is stored in valley coordinates, so it rotates with the bowl.
  function makeGeometry(kappa, deg, startUV) {
    var uv = startUV || DEFAULT_START_UV;
    var phi = deg * Math.PI / 180, c = Math.cos(phi), s = Math.sin(phi);
    return {
      kappa: kappa, deg: deg, phi: phi, c: c, s: s,
      a: c * c + kappa * s * s, b: c * s * (1 - kappa), d: s * s + kappa * c * c,
      startUV: [uv[0], uv[1]],
      start: [uv[0] * c - uv[1] * s, uv[0] * s + uv[1] * c]
    };
  }
  function worldToUV(deg, p) {
    var phi = deg * Math.PI / 180, c = Math.cos(phi), s = Math.sin(phi);
    return [p[0] * c + p[1] * s, -p[0] * s + p[1] * c];
  }
  function gradient(geo, p) { return [geo.a * p[0] + geo.b * p[1], geo.b * p[0] + geo.d * p[1]]; }
  function lossAt(geo, p) { var g = gradient(geo, p); return 0.5 * (p[0] * g[0] + p[1] * g[1]); }

  // Every run starts with zero gradient history.
  function initState(kind, geo) {
    return { kind: kind, p: geo.start.slice(), m: [0, 0], v: [0, 0], prodB1: 1, prodB2: 1, t: 0 };
  }

  // Pure: the update the optimizer WOULD apply from `st` with hp = { lr, beta }.
  // Never mutates `st`; Step commits `next`, so previewing never advances a run.
  function preview(st, geo, hp) {
    var g = gradient(geo, st.p), lr = hp.lr, b = hp.beta, i;
    var next = { kind: st.kind, p: null, m: st.m.slice(), v: st.v.slice(), prodB1: st.prodB1, prodB2: st.prodB2, t: st.t + 1 };
    var delta = [0, 0];
    if (st.kind === 'gd') {
      for (i = 0; i < 2; i++) delta[i] = -lr * g[i];                       // Δθ = −ηg
    } else if (st.kind === 'mom') {
      for (i = 0; i < 2; i++) {
        next.m[i] = b * st.m[i] + (1 - b) * g[i];                          // m ← βm + (1−β)g
        delta[i] = -lr * next.m[i];                                        // Δθ = −ηm
      }
    } else {
      next.prodB1 = st.prodB1 * b;          // product of the β₁ values actually used
      next.prodB2 = st.prodB2 * BETA2;
      var c1 = 1 - next.prodB1, c2 = 1 - next.prodB2;
      for (i = 0; i < 2; i++) {
        next.m[i] = b * st.m[i] + (1 - b) * g[i];
        next.v[i] = BETA2 * st.v[i] + (1 - BETA2) * g[i] * g[i];
        delta[i] = -lr * (next.m[i] / c1) / (Math.sqrt(next.v[i] / c2) + EPS); // coordinate-wise
      }
    }
    next.p = [st.p[0] + delta[0], st.p[1] + delta[1]];
    return { g: g, delta: delta, next: next };
  }

  function isDiverged(st) {
    var x = st.p[0], y = st.p[1];
    return !(isFinite(x) && isFinite(y)) || Math.abs(x) > DIVERGE_AT || Math.abs(y) > DIVERGE_AT;
  }

  var Core = {
    BETA2: BETA2, EPS: EPS, DEFAULT_START_UV: DEFAULT_START_UV, LIMIT: LIMIT,
    makeGeometry: makeGeometry, worldToUV: worldToUV, gradient: gradient, lossAt: lossAt,
    initState: initState, preview: preview, isDiverged: isDiverged
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = Core;
  if (typeof document === 'undefined') return;

  /* ==================================================================
     2. Helpers
     ================================================================== */
  var D2R = Math.PI / 180;
  var KINDS = ['gd', 'mom', 'adam'];
  var NAMES = { gd: 'Gradient Descent', mom: 'Momentum', adam: 'Adam' };
  var SHORT = { gd: 'GD', mom: 'Momentum', adam: 'Adam' };
  var LR_VALUES = [0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08,
    0.09, 0.1, 0.11, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5];
  var LEVELS = [];                                  // shared contour levels (loss values)
  for (var lk = 0; lk < 14; lk++) LEVELS.push(0.0125 * Math.pow(2, lk));
  var PALETTE = ['#ffffd9', '#edf8b1', '#c7e9b4', '#7fcdbb', '#41b6c4', '#1d91c0', '#225ea8', '#253494', '#081d58'];
  var CASING = '#0b1324';
  var reduceMotion = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  var COLORS = { gd: '#ff4d6d', mom: '#b197fc', adam: '#ff9f1c' };

  function $(id) { return document.getElementById(id); }
  function clamp(x, a, b) { return x < a ? a : x > b ? b : x; }
  function lerp(a, b, t) { return a + (b - a) * t; }
  function smooth(t) { t = clamp(t, 0, 1); return t * t * (3 - 2 * t); }
  function assign(t) {
    for (var i = 1; i < arguments.length; i++) {
      var s = arguments[i];
      for (var k in s) if (Object.prototype.hasOwnProperty.call(s, k)) t[k] = s[k];
    }
    return t;
  }
  function setText(el, txt) { if (el && el.textContent !== txt) el.textContent = txt; }
  function inDomain(p) { return Math.abs(p[0]) <= LIMIT && Math.abs(p[1]) <= LIMIT; }

  var SUP = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' };
  function fmt(x) {
    if (!isFinite(x)) return '∞';
    var ax = Math.abs(x);
    if (ax === 0) return '0';
    if (ax >= 1e5 || ax < 1e-3) {
      var parts = x.toExponential(1).split('e');
      return parts[0] + '×10' + parts[1].replace('+', '').split('').map(function (ch) { return SUP[ch] || ch; }).join('');
    }
    if (ax >= 1000) return String(Math.round(x));
    return x.toPrecision(3);
  }

  function hexToRgb(h) {
    h = h.replace('#', '');
    return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
  }
  var PAL_RGB = PALETTE.map(hexToRgb);
  function bandRGB(k) {                           // k = LEVELS.length means "outside every contour"
    var x = (k / LEVELS.length) * (PAL_RGB.length - 1);
    var i = Math.min(Math.floor(x), PAL_RGB.length - 2), f = x - i, a = PAL_RGB[i], b = PAL_RGB[i + 1];
    return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
  }
  function rgbCss(c, k) { k = k == null ? 1 : k; return 'rgb(' + (c[0] * k | 0) + ',' + (c[1] * k | 0) + ',' + (c[2] * k | 0) + ')'; }
  // Continuous version of the band index, for smooth shading between contour levels.
  function bandF(L) { return L <= LEVELS[0] ? Math.max(0, L / LEVELS[0]) : clamp(Math.log(L / LEVELS[0]) / Math.LN2 + 1, 0, LEVELS.length); }
  function lossRGB(L) { return bandRGB(bandF(L)); }

  // Liang–Barsky clipping of segment p→q to rectangle R = {x0, y0, x1, y1}.
  function clipSeg(p, q, R) {
    var x0 = p[0], y0 = p[1], dx = q[0] - x0, dy = q[1] - y0, t0 = 0, t1 = 1;
    var P = [-dx, dx, -dy, dy], Q = [x0 - R.x0, R.x1 - x0, y0 - R.y0, R.y1 - y0];
    for (var i = 0; i < 4; i++) {
      if (P[i] === 0) { if (Q[i] < 0) return null; }
      else {
        var t = Q[i] / P[i];
        if (P[i] < 0) { if (t > t1) return null; if (t > t0) t0 = t; }
        else { if (t < t0) return null; if (t < t1) t1 = t; }
      }
    }
    return { a: [x0 + t0 * dx, y0 + t0 * dy], b: [x0 + t1 * dx, y0 + t1 * dy], endClipped: t1 < 1 };
  }
  var PRECT = { x0: -LIMIT, y0: -LIMIT, x1: LIMIT, y1: LIMIT };

  /* ==================================================================
     3. 3D scene — orthographic camera, height = loss, painter's algorithm.
        Seen from straight above with zero lift it is exactly the 2D contour map.
     ================================================================== */
  var HS = 2.3;          // height of the bowl's rim, in θ units
  var GRID_N = 36;       // surface mesh resolution
  var ZOOM_MAX = 8;      // lab zoom range: 1× (whole chart) to 8×
  var grids = {};

  function lossGrid(geo) {
    var key = geo.kappa + '|' + geo.deg;
    if (grids[key]) return grids[key];
    if (Object.keys(grids).length > 16) grids = {};
    var N = GRID_N, st = 2 * LIMIT / N, W = N + 1, g = new Float64Array(W * W);
    for (var j = 0; j <= N; j++) for (var i = 0; i <= N; i++) g[j * W + i] = lossAt(geo, [-LIMIT + i * st, -LIMIT + j * st]);
    grids[key] = g;
    return g;
  }

  // Keep the part of a cell polygon with L ≤ cap (the bowl is cut off at the cap).
  function clipPoly(P, cap) {
    var out = [];
    for (var k = 0; k < P.length; k++) {
      var A = P[k], B = P[(k + 1) % P.length], ain = A[2] <= cap, bin = B[2] <= cap;
      if (ain) out.push(A);
      if (ain !== bin) {
        var t = (cap - A[2]) / (B[2] - A[2]);
        out.push([A[0] + t * (B[0] - A[0]), A[1] + t * (B[1] - A[1]), cap]);
      }
    }
    return out;
  }
  function marchCell(P, c, rim, out) {
    var pts = [];
    for (var e = 0; e < 4; e++) {
      var A = P[e], B = P[(e + 1) % 4];
      if ((A[2] < c) !== (B[2] < c)) {
        var t = (c - A[2]) / (B[2] - A[2]);
        pts.push([A[0] + t * (B[0] - A[0]), A[1] + t * (B[1] - A[1])]);
      }
    }
    if (pts.length >= 2) out.push([pts[0], pts[1], c, rim]);
    if (pts.length === 4) out.push([pts[2], pts[3], c, rim]);
  }

  function Scene(canvas, fit) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.fit = fit;                       // 'tight' (fills the canvas) or 'stable' (no breathing while orbiting)
    this.pad = fit === 'tight' ? 36 : 16;
    this.yaw = -90; this.pitch = 90; this.lift = 0;
    this.zoom = 1; this.off = [0, 0, 0];  // zoom factor and pan (world offset of the view center)
    this.inset = [0, 0, 0, 0];            // 'tight' fit: px kept clear on the left, top, right, bottom
    this.geo = null; this.cap = 1;
    this.w = 0; this.h = 0; this.dpr = 1;
    this.base = document.createElement('canvas');
    this.baseKey = '';
    this.update();
  }

  Scene.prototype.resize = function (w, h) {
    w = Math.max(10, Math.floor(w)); h = Math.max(10, Math.floor(h));
    var dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    if (w === this.w && h === this.h && dpr === this.dpr) return false;
    this.w = w; this.h = h; this.dpr = dpr;
    this.canvas.width = Math.round(w * dpr); this.canvas.height = Math.round(h * dpr);
    this.canvas.style.width = w + 'px'; this.canvas.style.height = h + 'px';
    this.base.width = this.canvas.width; this.base.height = this.canvas.height;
    this.baseKey = '';
    this.update();
    return true;
  };

  Scene.prototype.set = function (o) { assign(this, o); this.update(); };

  Scene.prototype.update = function () {
    var a = this.pitch * D2R, y = this.yaw * D2R, sa = Math.sin(a), ca = Math.cos(a), sy = Math.sin(y), cy = Math.cos(y);
    this.c = [ca * cy, ca * sy, sa];          // toward the camera
    this.r = [-sy, cy, 0];                    // screen right
    this.u = [-sa * cy, -sa * sy, ca];        // screen up
    this.Hz = HS * this.lift;
    // Pan is limited so that zoom 1 always shows the whole chart and the view never leaves it.
    var room = 1 - 1 / this.zoom, o = this.off;
    o[0] = clamp(o[0], -LIMIT * room, LIMIT * room);
    o[1] = clamp(o[1], -LIMIT * room, LIMIT * room);
    o[2] = clamp(o[2], -this.Hz / 2 * room, this.Hz / 2 * room);
    this.T = [o[0], o[1], this.Hz / 2 + o[2]];
    if (!this.w) return;
    var s, cx = this.w / 2, cyy = this.h / 2;
    if (this.fit === 'tight') {
      var mnx = Infinity, mxx = -Infinity, mny = Infinity, mxy = -Infinity, self = this;
      function grow(dx, dy, dz) {
        var px = dx * self.r[0] + dy * self.r[1], py = dx * self.u[0] + dy * self.u[1] + dz * self.u[2];
        mnx = Math.min(mnx, px); mxx = Math.max(mxx, px); mny = Math.min(mny, py); mxy = Math.max(mxy, py);
      }
      for (var i = 0; i < 8; i++) grow(i & 1 ? LIMIT : -LIMIT, i & 2 ? LIMIT : -LIMIT, (i & 4 ? this.Hz : 0) - this.Hz / 2);
      var I = this.inset, W = Math.max(40, this.w - I[0] - I[2]), Hh = Math.max(40, this.h - I[1] - I[3]);
      s = Math.min((W - 2 * this.pad) / (mxx - mnx), (Hh - 2 * this.pad) / (mxy - mny));
      cx = I[0] + W / 2 - s * (mnx + mxx) / 2;
      cyy = I[1] + Hh / 2 + s * (mny + mxy) / 2;
    } else {
      // Yaw-independent bounds (no breathing while orbiting), tightening to the real
      // extent as the camera approaches straight-down so the 2D map fills the plot.
      var tt = smooth((this.pitch - 62) / 26), ext = LIMIT * (Math.abs(this.r[0]) + Math.abs(this.r[1]));
      var Bx = lerp(LIMIT * Math.SQRT2, ext, tt);
      var By = lerp(LIMIT * Math.SQRT2, ext, tt) * sa + this.Hz / 2 * ca;
      var pad = lerp(this.pad, 34, tt);          // the flat map needs room for its tick labels
      s = Math.min((this.w / 2 - pad) / Bx, (this.h / 2 - pad) / By);
    }
    this.s = Math.max(1, s) * this.zoom; this.cx = cx; this.cy = cyy;
  };

  // Zoom by factor k, keeping the point under (sx, sy) fixed on screen.
  Scene.prototype.zoomAt = function (k, sx, sy) {
    var z = clamp(this.zoom * k, 1, ZOOM_MAX);
    k = z / this.zoom;
    if (Math.abs(k - 1) < 1e-6) return false;
    var a = (sx - this.cx) / this.s, b = -(sy - this.cy) / this.s, f = 1 - 1 / k, r = this.r, u = this.u;
    this.off = [this.off[0] + f * (a * r[0] + b * u[0]), this.off[1] + f * (a * r[1] + b * u[1]), this.off[2] + f * b * u[2]];
    this.zoom = z;
    this.update();
    return true;
  };
  // Pan by a screen drag of (dx, dy) pixels.
  Scene.prototype.panBy = function (dx, dy) {
    var a = dx / this.s, b = -dy / this.s, r = this.r, u = this.u;
    this.off = [this.off[0] - a * r[0] - b * u[0], this.off[1] - a * r[1] - b * u[1], this.off[2] - b * u[2]];
    this.update();
  };

  Scene.prototype.proj = function (x, y, z) {
    var dx = x - this.T[0], dy = y - this.T[1], dz = z - this.T[2], r = this.r, u = this.u, c = this.c;
    return [this.cx + this.s * (dx * r[0] + dy * r[1]), this.cy - this.s * (dx * u[0] + dy * u[1] + dz * u[2]), dx * c[0] + dy * c[1] + dz * c[2]];
  };
  Scene.prototype.zOf = function (L) { return this.Hz * Math.min(L, this.cap) / this.cap; };
  Scene.prototype.surf = function (p, extra) { return this.proj(p[0], p[1], this.zOf(lossAt(this.geo, p)) + (extra || 0)); };
  Scene.prototype.floor = function (p) { return this.proj(p[0], p[1], 0); };

  // Screen point → θ on the visible surface (or on the floor map). Null if off the plot.
  Scene.prototype.pick = function (sx, sy) {
    if (!this.geo) return null;
    var a = (sx - this.cx) / this.s, b = -(sy - this.cy) / this.s, r = this.r, u = this.u, c = this.c, T = this.T, self = this;
    var P0 = [T[0] + a * r[0] + b * u[0], T[1] + a * r[1] + b * u[1], T[2] + a * r[2] + b * u[2]];
    if (c[2] < 1e-3) return null;
    function at(t) { return [P0[0] - t * c[0], P0[1] - t * c[1], P0[2] - t * c[2]]; }
    // 0 = outside the bowl's footprint, 1 = air above the surface, 2 = inside (below the surface)
    function state(p) { if (!inDomain(p)) return 0; var L = lossAt(self.geo, p); if (L > self.cap) return 0; return p[2] <= self.zOf(L) ? 2 : 1; }
    function solid(p) { return state(p) === 2; }
    var tFloor = P0[2] / c[2];
    if (this.Hz > 1e-3) {
      // Only an air → surface crossing counts: the see-through outside of a near wall is skipped,
      // so clicks land on the surface you can actually see.
      var tTop = (P0[2] - this.Hz) / c[2], N = 200, prev = tTop, prevState = state(at(tTop));
      for (var i = 1; i <= N; i++) {
        var t = tTop + (tFloor - tTop) * i / N, stt = state(at(t));
        if (stt === 2 && prevState === 1) {
          var lo = prev, hi = t;
          for (var k = 0; k < 24; k++) { var m = (lo + hi) / 2; if (solid(at(m))) hi = m; else lo = m; }
          var h = at(hi);
          return [h[0], h[1]];
        }
        prev = t; prevState = stt;
      }
    }
    var f = at(tFloor);
    return inDomain(f) ? [f[0], f[1]] : null;
  };

  Scene.prototype.renderBase = function () {
    if (!this.geo || !this.w) return;
    var key = [this.w, this.h, this.dpr, this.yaw.toFixed(2), this.pitch.toFixed(2), this.lift.toFixed(3),
      this.geo.kappa, this.geo.deg, this.cap.toFixed(4), this.s.toFixed(3), this.cx.toFixed(1), this.cy.toFixed(1), !!this.noAxes, this.T.map(function (t) { return t.toFixed(4); })].join('|');
    if (key === this.baseKey) return;
    this.baseKey = key;
    var ctx = this.base.getContext('2d');
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.w, this.h);
    this.drawFloor(ctx);
    if (this.Hz > 0.02) this.drawSurface(ctx);
    if (!this.noAxes) this.drawAxes(ctx);
  };

  Scene.prototype.blit = function () {
    var ctx = this.ctx;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.w, this.h);
    ctx.drawImage(this.base, 0, 0, this.w, this.h);
    return ctx;
  };

  // The floor is the filled 2D contour map (the same levels in every plot), drawn through an affine map.
  Scene.prototype.drawFloor = function (ctx) {
    var s = this.s, r = this.r, u = this.u, geo = this.geo, i;
    ctx.save();
    var T = this.T;
    ctx.transform(s * r[0], -s * u[0], s * r[1], -s * u[1],
      this.cx - s * (T[0] * r[0] + T[1] * r[1]), this.cy + s * (T[0] * u[0] + T[1] * u[1] + T[2] * u[2]));
    ctx.beginPath(); ctx.rect(-LIMIT, -LIMIT, 2 * LIMIT, 2 * LIMIT); ctx.clip();
    // In coordinates (u, √κ·v) the loss is ½r², so a radial gradient paints it exactly.
    ctx.save();
    ctx.rotate(geo.phi);
    ctx.scale(1, 1 / Math.sqrt(geo.kappa));
    ctx.fillStyle = floorGradient(ctx);
    ctx.fillRect(-60, -60 * Math.sqrt(geo.kappa), 120, 120 * Math.sqrt(geo.kappa));
    ctx.restore();
    ctx.lineWidth = 1 / s;
    ctx.strokeStyle = 'rgba(255,255,255,0.45)';
    for (i = 0; i < LEVELS.length; i++) {
      ctx.beginPath();
      ctx.ellipse(0, 0, Math.sqrt(2 * LEVELS[i]), Math.sqrt(2 * LEVELS[i] / geo.kappa), geo.phi, 0, Math.PI * 2);
      ctx.stroke();
    }
    if (this.lift > 0) { ctx.fillStyle = 'rgba(3,7,20,' + (0.55 * Math.min(1, this.lift)).toFixed(3) + ')'; ctx.fillRect(-LIMIT, -LIMIT, 2 * LIMIT, 2 * LIMIT); }
    ctx.restore();
    var C = [[-LIMIT, -LIMIT], [LIMIT, -LIMIT], [LIMIT, LIMIT], [-LIMIT, LIMIT]].map(this.floor, this);
    ctx.beginPath(); ctx.moveTo(C[0][0], C[0][1]);
    for (i = 1; i < 4; i++) ctx.lineTo(C[i][0], C[i][1]);
    ctx.closePath();
    ctx.strokeStyle = 'rgba(200,215,240,0.45)'; ctx.lineWidth = 1; ctx.stroke();
  };

  var GRAD_R = Math.sqrt(2 * LEVELS[LEVELS.length - 1]);
  function floorGradient(ctx) {
    var gr = ctx.createRadialGradient(0, 0, 0, 0, 0, GRAD_R);
    for (var i = 0; i <= 70; i++) {
      var f = i / 70 * LEVELS.length;
      var L = f <= 1 ? LEVELS[0] * f : LEVELS[0] * Math.pow(2, f - 1);
      gr.addColorStop(Math.min(1, Math.sqrt(2 * L) / GRAD_R), rgbCss(bandRGB(f)));
    }
    return gr;
  }

  Scene.prototype.cells = function () {
    var key = this.geo.kappa + '|' + this.geo.deg + '|' + this.cap;
    if (this._cellKey === key) return this._cells;
    var geo = this.geo, cap = this.cap, N = GRID_N, st = 2 * LIMIT / N, G = lossGrid(geo), W = N + 1;
    var levels = LEVELS.filter(function (L) { return L < cap * 0.995; });
    var cells = [];
    for (var j = 0; j < N; j++) for (var i = 0; i < N; i++) {
      var x0 = -LIMIT + i * st, y0 = -LIMIT + j * st, x1 = x0 + st, y1 = y0 + st;
      var v0 = G[j * W + i], v1 = G[j * W + i + 1], v2 = G[(j + 1) * W + i + 1], v3 = G[(j + 1) * W + i];
      if (v0 > cap && v1 > cap && v2 > cap && v3 > cap) continue;
      var corners = [[x0, y0, v0], [x1, y0, v1], [x1, y1, v2], [x0, y1, v3]];
      var poly = (v0 <= cap && v1 <= cap && v2 <= cap && v3 <= cap) ? corners : clipPoly(corners, cap);
      if (poly.length < 3) continue;
      var cm = [(x0 + x1) / 2, (y0 + y1) / 2], Lc = Math.min(lossAt(geo, cm), cap);
      var segs = [];
      for (var k = 0; k < levels.length; k++) marchCell(corners, levels[k], false, segs);
      marchCell(corners, cap, true, segs);                       // the bowl's rim
      cells.push({ poly: poly, g: gradient(geo, cm), rgb: lossRGB(Lc), segs: segs });
    }
    this._cellKey = key; this._cells = cells;
    return cells;
  };

  Scene.prototype.drawSurface = function (ctx) {
    var cells = this.cells(), kz = this.Hz / this.cap, c = this.c, items = new Array(cells.length), n, k;
    for (n = 0; n < cells.length; n++) {
      var cl = cells[n], pp = [], ds = 0;
      for (k = 0; k < cl.poly.length; k++) { var q = cl.poly[k], P = this.proj(q[0], q[1], kz * q[2]); pp.push(P); ds += P[2]; }
      items[n] = { cl: cl, pp: pp, d: ds / pp.length };
    }
    items.sort(function (a, b) { return a.d - b.d; });
    ctx.lineJoin = 'round';
    // Headlight: mostly from above, a little toward the camera, so lit faces read well at any yaw.
    var lv = [0.55 * c[0] + 0.2 * this.r[0], 0.55 * c[1] + 0.2 * this.r[1], 0.55 * c[2] + 0.85], ll = Math.hypot(lv[0], lv[1], lv[2]);
    var LIGHT = [lv[0] / ll, lv[1] / ll, lv[2] / ll];
    for (n = 0; n < items.length; n++) {
      var it = items[n], cl2 = it.cl, p2 = it.pp;
      var nx = -kz * cl2.g[0], ny = -kz * cl2.g[1], nl = Math.hypot(nx, ny, 1);
      var lam = (nx * LIGHT[0] + ny * LIGHT[1] + LIGHT[2]) / nl;
      var facing = (nx * c[0] + ny * c[1] + c[2]) / nl;
      var back = facing < 0;           // outside of a wall that rises toward the camera
      var sh = 0.5 + 0.55 * Math.max(0, lam);
      var col = rgbCss(cl2.rgb, Math.min(1.08, sh));
      ctx.beginPath(); ctx.moveTo(p2[0][0], p2[0][1]);
      for (k = 1; k < p2.length; k++) ctx.lineTo(p2[k][0], p2[k][1]);
      ctx.closePath();
      if (back) {
        // see-through, so the near wall never hides the valley floor or the paths
        ctx.globalAlpha = 0.16; ctx.fillStyle = col; ctx.fill(); ctx.globalAlpha = 1;
      } else {
        ctx.fillStyle = col; ctx.fill();
        ctx.strokeStyle = col; ctx.lineWidth = 0.9; ctx.stroke();      // hide hairline seams
      }
      if (cl2.segs.length) {
        var rims = [];
        ctx.beginPath();
        for (k = 0; k < cl2.segs.length; k++) {
          var sg = cl2.segs[k];
          if (sg[3]) { rims.push(sg); continue; }
          if (back) continue;
          var A = this.proj(sg[0][0], sg[0][1], kz * sg[2]), B = this.proj(sg[1][0], sg[1][1], kz * sg[2]);
          ctx.moveTo(A[0], A[1]); ctx.lineTo(B[0], B[1]);
        }
        ctx.strokeStyle = 'rgba(255,255,255,0.5)'; ctx.lineWidth = 1; ctx.stroke();
        if (rims.length) {
          ctx.beginPath();
          for (k = 0; k < rims.length; k++) {
            var A2 = this.proj(rims[k][0][0], rims[k][0][1], this.Hz), B2 = this.proj(rims[k][1][0], rims[k][1][1], this.Hz);
            ctx.moveTo(A2[0], A2[1]); ctx.lineTo(B2[0], B2[1]);
          }
          ctx.strokeStyle = 'rgba(255,255,255,0.85)'; ctx.lineWidth = 1.6; ctx.stroke();
        }
      }
    }
  };

  // Ticks on the two floor edges nearest the camera; a loss axis at the farthest corner.
  Scene.prototype.drawAxes = function (ctx) {
    var self = this, C = this.floor([0, 0]);
    function depth(x, y) { return self.proj(x, y, 0)[2]; }
    var y0 = depth(0, LIMIT) > depth(0, -LIMIT) + 1e-6 ? LIMIT : -LIMIT;
    var x0 = depth(LIMIT, 0) > depth(-LIMIT, 0) + 1e-6 ? LIMIT : -LIMIT;
    ctx.fillStyle = 'rgba(214,224,240,0.85)';
    ctx.strokeStyle = 'rgba(214,224,240,0.6)';
    ctx.lineWidth = 1;
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    function axis(isX) {
      var mid = isX ? self.floor([0, y0]) : self.floor([x0, 0]);
      var dx = mid[0] - C[0], dy = mid[1] - C[1], dl = Math.hypot(dx, dy);
      if (dl < 1) { dx = isX ? 0 : -1; dy = isX ? 1 : 0; dl = 1; }
      dx /= dl; dy /= dl;
      ctx.font = '11px system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
      for (var t = -LIMIT; t <= LIMIT; t += 2) {
        var P = isX ? self.floor([t, y0]) : self.floor([x0, t]);
        ctx.beginPath(); ctx.moveTo(P[0], P[1]); ctx.lineTo(P[0] + dx * 5, P[1] + dy * 5); ctx.stroke();
        if (!isX && t === y0) continue;              // shared corner: θ₁'s label already sits there
        ctx.fillText(t < 0 ? '−' + Math.abs(t) : String(t), P[0] + dx * 15, P[1] + dy * 15);
      }
      ctx.font = 'italic 14px Georgia, "Times New Roman", serif';
      var Q = isX ? self.floor([2.9, y0]) : self.floor([x0, 2.9]);
      ctx.fillText(isX ? 'θ₁' : 'θ₂', Q[0] + dx * 30, Q[1] + dy * 30);
    }
    axis(true); axis(false);
    if (this.Hz > 0.05) {
      var best = null;
      [[-LIMIT, -LIMIT], [LIMIT, -LIMIT], [LIMIT, LIMIT], [-LIMIT, LIMIT]].forEach(function (q) {
        var d = depth(q[0], q[1]);
        if (!best || d < best.d) best = { q: q, d: d };
      });
      var A = this.floor(best.q), B = this.proj(best.q[0], best.q[1], this.Hz);
      ctx.globalAlpha = Math.min(1, this.lift);
      ctx.beginPath(); ctx.moveTo(A[0], A[1]); ctx.lineTo(B[0], B[1]); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(B[0] - 4, B[1]); ctx.lineTo(B[0] + 4, B[1]); ctx.stroke();
      ctx.font = '11px system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
      ctx.textAlign = 'left';
      ctx.fillText('loss ' + fmt(this.cap), B[0] + 7, B[1]);
      ctx.fillText('0', A[0] + 7, A[1] - 2);
      ctx.globalAlpha = 1;
    }
  };

  /* ==================================================================
     4. Overlays (drawn on top of the cached surface)
     ================================================================== */
  var LABEL_FONT = '600 12px system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
  var GRAD_LEN = 1.15;        // −∇L arrow: fixed display length, in θ units
  var MIN_ARROW_PX = 22;      // Δθ arrows shorter than this are magnified (and labelled ×k)

  // Every helper multiplies by the canvas's current alpha, so a fade applied around it holds.
  function strokeCased(ctx, color, width, dash, alpha) {
    var a0 = ctx.globalAlpha;
    alpha = (alpha == null ? 1 : alpha) * a0;
    ctx.setLineDash([]);
    ctx.strokeStyle = CASING; ctx.globalAlpha = 0.8 * alpha; ctx.lineWidth = width + 2.5; ctx.stroke();
    ctx.globalAlpha = alpha; ctx.setLineDash(dash || []); ctx.strokeStyle = color; ctx.lineWidth = width; ctx.stroke();
    ctx.setLineDash([]); ctx.globalAlpha = a0;
  }

  function drawArrowPx(ctx, P, Q, color, style, head) {
    var dx = Q[0] - P[0], dy = Q[1] - P[1], len = Math.hypot(dx, dy);
    if (len < 0.5) return;
    var ux = dx / len, uy = dy / len, hs = style === 'solid' ? 10 : 9;
    var shaftEnd = head && len > hs ? [Q[0] - ux * hs * 0.6, Q[1] - uy * hs * 0.6] : Q;
    ctx.lineCap = 'round';
    ctx.beginPath(); ctx.moveTo(P[0], P[1]); ctx.lineTo(shaftEnd[0], shaftEnd[1]);
    if (style === 'solid') strokeCased(ctx, color, 3); else strokeCased(ctx, color, 2, [5, 4]);
    if (!head) return;
    var w = hs * 0.55, bx = Q[0] - ux * hs, by = Q[1] - uy * hs;
    ctx.beginPath();
    ctx.moveTo(bx - uy * w, by + ux * w); ctx.lineTo(Q[0], Q[1]); ctx.lineTo(bx + uy * w, by - ux * w);
    ctx.lineJoin = 'round';
    if (style === 'solid') {
      ctx.closePath();
      var a0 = ctx.globalAlpha;
      ctx.strokeStyle = CASING; ctx.lineWidth = 2.5; ctx.globalAlpha = 0.8 * a0; ctx.stroke(); ctx.globalAlpha = a0;
      ctx.fillStyle = color; ctx.fill();
    } else strokeCased(ctx, color, 2);
  }

  function haloText(ctx, txt, x, y, color, align) {
    ctx.font = LABEL_FONT;
    ctx.textAlign = align || 'center'; ctx.textBaseline = 'middle'; ctx.lineJoin = 'round';
    ctx.lineWidth = 3.5; ctx.strokeStyle = CASING; ctx.strokeText(txt, x, y);
    ctx.fillStyle = color; ctx.fillText(txt, x, y);
  }
  function labelBox(ctx, txt, tip, u) {
    ctx.font = LABEL_FONT;
    var w = ctx.measureText(txt).width + 4, h = 14, off = 5 + Math.abs(u[0]) * w / 2 + Math.abs(u[1]) * h / 2;
    return { x: tip[0] + u[0] * off, y: tip[1] + u[1] * off, w: w, h: h };
  }
  function drawStar(ctx, P) {
    ctx.beginPath();
    for (var i = 0; i < 10; i++) {
      var ang = -Math.PI / 2 + i * Math.PI / 5, rad = i % 2 ? 3.6 : 8.5;
      var x = P[0] + rad * Math.cos(ang), y = P[1] + rad * Math.sin(ang);
      if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
    }
    ctx.closePath(); ctx.lineJoin = 'round';
    ctx.lineWidth = 2.5; ctx.strokeStyle = CASING; ctx.stroke();
    ctx.fillStyle = '#ffffff'; ctx.fill();
  }
  function drawStart(ctx, P) {
    ctx.lineWidth = 4; ctx.strokeStyle = CASING; ctx.strokeRect(P[0] - 5.5, P[1] - 5.5, 11, 11);
    ctx.lineWidth = 2; ctx.strokeStyle = '#ffffff'; ctx.strokeRect(P[0] - 5.5, P[1] - 5.5, 11, 11);
  }
  function drawDot(ctx, P, color, r) {
    ctx.beginPath(); ctx.arc(P[0], P[1], r, 0, Math.PI * 2);
    ctx.fillStyle = color; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = CASING; ctx.stroke();
  }
  function drawRing(ctx, P, color) {
    ctx.beginPath(); ctx.arc(P[0], P[1], 5.5, 0, Math.PI * 2);
    var a0 = ctx.globalAlpha;
    ctx.lineWidth = 4; ctx.strokeStyle = CASING; ctx.globalAlpha = 0.8 * a0; ctx.stroke(); ctx.globalAlpha = a0;
    ctx.lineWidth = 2; ctx.strokeStyle = color; ctx.stroke();
  }

  // Trail of iterates. Segments are clipped to the parameter box; segments with both ends
  // off the chart are dropped, so a diverging run doesn't paint stripes across the plot.
  function drawTrail(sc, ctx, pts, color, o) {
    o = o || {};
    if (pts.length > 1) {
      ctx.beginPath();
      var pen = false;
      for (var i = 1; i < pts.length; i++) {
        if (!inDomain(pts[i - 1]) && !inDomain(pts[i])) { pen = false; continue; }
        var c = clipSeg(pts[i - 1], pts[i], PRECT);
        if (!c) { pen = false; continue; }
        var A = sc.surf(c.a), B = sc.surf(c.b);
        if (!pen) ctx.moveTo(A[0], A[1]);
        ctx.lineTo(B[0], B[1]);
        pen = !c.endClipped;
      }
      ctx.lineJoin = 'round'; ctx.lineCap = 'round';
      strokeCased(ctx, color, o.width || 2.5, null, o.alpha);
    }
    if (o.dots && pts.length <= 160) {
      var a0 = ctx.globalAlpha;
      ctx.globalAlpha = a0 * (o.alpha == null ? 1 : o.alpha);
      for (var j = 0; j < pts.length - 1; j++) {
        if (!inDomain(pts[j])) continue;
        var P = sc.surf(pts[j]);
        ctx.beginPath(); ctx.arc(P[0], P[1], 2.3, 0, Math.PI * 2);
        ctx.fillStyle = color; ctx.fill(); ctx.lineWidth = 1; ctx.strokeStyle = CASING; ctx.stroke();
      }
      ctx.globalAlpha = a0;
    }
  }

  // Vertical drop line from the point on the surface to its spot on the floor map.
  function drawDrop(sc, ctx, p, color) {
    if (sc.Hz < 0.1 || !inDomain(p)) return;
    var A = sc.surf(p), B = sc.floor(p);
    ctx.beginPath(); ctx.moveTo(A[0], A[1]); ctx.lineTo(B[0], B[1]);
    ctx.setLineDash([3, 3]); ctx.strokeStyle = 'rgba(255,255,255,0.75)'; ctx.lineWidth = 1.2; ctx.stroke(); ctx.setLineDash([]);
    ctx.beginPath(); ctx.ellipse(B[0], B[1], 4, 4 * Math.max(0.3, Math.sin(sc.pitch * D2R)), 0, 0, Math.PI * 2);
    var a0 = ctx.globalAlpha;                  // respect any fade already applied
    ctx.fillStyle = color; ctx.globalAlpha = a0 * 0.85; ctx.fill(); ctx.globalAlpha = a0;
  }

  // A contour ring lifted to its height on the surface (used by the story).
  function drawRing3D(sc, ctx, L, color, width) {
    var geo = sc.geo, ra = Math.sqrt(2 * L), rb = Math.sqrt(2 * L / geo.kappa), z = sc.zOf(L), pen = false;
    ctx.beginPath();
    for (var i = 0; i <= 160; i++) {
      var t = i / 160 * Math.PI * 2, lx = ra * Math.cos(t), ly = rb * Math.sin(t);
      var x = lx * geo.c - ly * geo.s, y = lx * geo.s + ly * geo.c;
      if (!inDomain([x, y])) { pen = false; continue; }
      var P = sc.proj(x, y, z);
      if (!pen) ctx.moveTo(P[0], P[1]); else ctx.lineTo(P[0], P[1]);
      pen = true;
    }
    strokeCased(ctx, color, width || 2.5);
  }

  // The two arrows that answer the explainer's question, both starting at the dot:
  // dashed = −∇L (fixed length), solid = the actual next update (true scale unless labelled ×k).
  function drawUpdateArrows(sc, ctx, p, pr, color, showGrad) {
    var g = pr.g, gl = Math.hypot(g[0], g[1]), d = pr.delta, dl = Math.hypot(d[0], d[1]);
    if (gl < 1e-12) return 1;
    var P = sc.surf(p), scale = 1, tip = null, Tq = null, headQ = false;
    if (dl > 1e-12) {
      var land = pr.next.p;
      if (inDomain(land)) drawRing(ctx, sc.surf(land), color);
      var Q0 = sc.surf(land), len = Math.hypot(Q0[0] - P[0], Q0[1] - P[1]);
      if (len < MIN_ARROW_PX) scale = len > 1e-6 ? Math.min(1e4, MIN_ARROW_PX / len) : 1;
      tip = [p[0] + d[0] * scale, p[1] + d[1] * scale];
      var cq = clipSeg(p, tip, PRECT);
      if (cq) { Tq = sc.surf(cq.b); headQ = !cq.endClipped; }
    }
    var gTip = [p[0] - g[0] / gl * GRAD_LEN, p[1] - g[1] / gl * GRAD_LEN], cg = clipSeg(p, gTip, PRECT);
    var Tg = cg ? sc.surf(cg.b) : null, headG = cg ? !cg.endClipped : false;
    var lenQ = Tq ? Math.hypot(Tq[0] - P[0], Tq[1] - P[1]) : 0, lenG = Tg ? Math.hypot(Tg[0] - P[0], Tg[1] - P[1]) : 0;
    // Longer arrow first, shorter on top, so collinear arrows (always for GD) stay distinguishable.
    function solid() { if (Tq) drawArrowPx(ctx, P, Tq, color, 'solid', headQ); }
    function dashed() { if (Tg && showGrad !== false) drawArrowPx(ctx, P, Tg, '#ffffff', 'dashed', headG); }
    if (lenQ >= lenG) { solid(); dashed(); } else { dashed(); solid(); }
    // labels, pushed apart if they collide
    var boxes = [];
    if (Tq && lenQ > 4) {
      var uq = [(Tq[0] - P[0]) / lenQ, (Tq[1] - P[1]) / lenQ];
      boxes.push({ b: labelBox(ctx, scale > 1 ? 'Δθ ×' + (scale < 10 ? scale.toFixed(1) : Math.round(scale)) : 'Δθ', Tq, uq), color: color });
      boxes[boxes.length - 1].text = scale > 1 ? 'Δθ ×' + (scale < 10 ? scale.toFixed(1) : Math.round(scale)) : 'Δθ';
    }
    if (Tg && lenG > 4 && showGrad !== false) {
      var ug = [(Tg[0] - P[0]) / lenG, (Tg[1] - P[1]) / lenG];
      boxes.push({ b: labelBox(ctx, '−∇L', Tg, ug), color: '#ffffff', text: '−∇L', u: ug });
    }
    if (boxes.length === 2) {
      var a = boxes[0].b, b = boxes[1].b;
      if (Math.abs(a.x - b.x) < (a.w + b.w) / 2 + 4 && Math.abs(a.y - b.y) < (a.h + b.h) / 2 + 2) {
        var n = [-boxes[1].u[1], boxes[1].u[0]], side = (a.x - b.x) * n[0] + (a.y - b.y) * n[1] >= 0 ? 1 : -1;
        var pa = (Math.abs(n[0]) * a.w + Math.abs(n[1]) * a.h) / 2 + 3, pb = (Math.abs(n[0]) * b.w + Math.abs(n[1]) * b.h) / 2 + 3;
        a.x += side * n[0] * pa; a.y += side * n[1] * pa; b.x -= side * n[0] * pb; b.y -= side * n[1] * pb;
      }
    }
    boxes.forEach(function (bx) { haloText(ctx, bx.text, bx.b.x, bx.b.y, bx.color); });
    return scale;
  }

  function drawOffChart(sc, ctx, p, color, diverged) {
    var m = Math.max(Math.abs(p[0]), Math.abs(p[1])) || 1;
    var q = [p[0] / m * (LIMIT - 0.15), p[1] / m * (LIMIT - 0.15)], q2 = [q[0] * 0.8, q[1] * 0.8];
    var E = sc.surf(q), F = sc.surf(q2), dx = E[0] - F[0], dy = E[1] - F[1], l = Math.hypot(dx, dy) || 1, ux = dx / l, uy = dy / l;
    ctx.beginPath();
    ctx.moveTo(E[0] + ux * 9, E[1] + uy * 9);
    ctx.lineTo(E[0] - ux * 6 - uy * 7, E[1] - uy * 6 + ux * 7);
    ctx.lineTo(E[0] - ux * 6 + uy * 7, E[1] - uy * 6 - ux * 7);
    ctx.closePath();
    ctx.fillStyle = color; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = CASING; ctx.stroke();
    haloText(ctx, diverged ? 'diverged' : 'off chart', E[0] - ux * 34, E[1] - uy * 22, '#ffffff');
  }

  function drawPickCursor(sc, ctx, p, text) {
    var P = sc.surf(p);
    ctx.beginPath(); ctx.arc(P[0], P[1], 7, 0, Math.PI * 2);
    ctx.moveTo(P[0] - 12, P[1]); ctx.lineTo(P[0] - 4, P[1]); ctx.moveTo(P[0] + 4, P[1]); ctx.lineTo(P[0] + 12, P[1]);
    ctx.moveTo(P[0], P[1] - 12); ctx.lineTo(P[0], P[1] - 4); ctx.moveTo(P[0], P[1] + 4); ctx.lineTo(P[0], P[1] + 12);
    strokeCased(ctx, '#ffffff', 1.6);
    drawDrop(sc, ctx, p, '#ffffff');
    var left = P[0] > sc.w - 140;
    haloText(ctx, text, P[0] + (left ? -14 : 14), P[1] - 14, '#ffffff', left ? 'right' : 'left');
  }

  function angleToNegGrad(pr) {
    var g = pr.g, d = pr.delta, gl = Math.hypot(g[0], g[1]), dl = Math.hypot(d[0], d[1]);
    if (gl < 1e-12 || dl < 1e-15) return null;
    var cos = -(d[0] * g[0] + d[1] * g[1]) / (gl * dl);
    return Math.acos(clamp(cos, -1, 1)) / D2R;
  }

  function capFor(geo) { return Math.max(1.5 * lossAt(geo, geo.start), 2); }

  /* ==================================================================
     5. Lab — three synchronized 3D plots
     ================================================================== */
  var MAX_STEPS = 600, DONE_LOSS = 1e-9, AT_MIN_LOSS = 1e-6;
  var DEFAULTS = { lr: 0.05, kappa: 10, beta: 0.9, rot: 0, speed: 8, overlay: false, startUV: DEFAULT_START_UV.slice() };
  var CAM_3D = { yaw: -62, pitch: 42, lift: 1 }, CAM_TOP = { yaw: -90, pitch: 90, lift: 0 };
  var settings = assign({}, DEFAULTS, { startUV: DEFAULT_START_UV.slice() });
  var sim = { geo: null, geo0: null, cap: 1, runs: [], step: 0, playing: false, lastT: 0, acc: 0, tween: null };
  var labCam = assign({}, CAM_3D), last3D = assign({}, CAM_3D), camAnim = null, viewMode = '3d';
  var labZoom = { zoom: 1, off: [0, 0, 0] };     // shared by all three plots
  var views = [];
  var labDirty = true;
  var vis = { story: true, lab: true };

  function hp() { return { lr: settings.lr, beta: settings.beta }; }

  function newRun(kind) {
    var st = initState(kind, sim.geo), ref = initState(kind, sim.geo0);
    return {
      kind: kind, state: st, trail: [st.p.slice()], prevP: st.p, diverged: false, pr: null, arrowScale: 1,
      ref: { state: ref, trail: [ref.p.slice()], diverged: false }
    };
  }

  // Clears paths, step counters and optimizer histories; keeps every setting.
  function resetRuns() {
    sim.geo = makeGeometry(settings.kappa, settings.rot, settings.startUV);
    sim.geo0 = makeGeometry(settings.kappa, 0, settings.startUV);   // reference for the rotation overlay
    sim.cap = capFor(sim.geo);
    sim.runs = KINDS.map(newRun);
    sim.step = 0; sim.tween = null; sim.acc = 0;
    syncLabScenes();
    renderLabNow();
  }

  function syncLabScenes() {
    views.forEach(function (v) {
      v.scene.set({ yaw: labCam.yaw, pitch: labCam.pitch, lift: labCam.lift, geo: sim.geo, cap: sim.cap, zoom: labZoom.zoom, off: labZoom.off.slice() });
    });
    if (views.length) labZoom.off = views[0].scene.off.slice();     // the scene clamps the pan
  }

  /* ---------- zoom (shared by all three plots) ---------- */
  function zoomLab(k, v, sx, sy) {
    var sc = (v || views[0]).scene;
    if (sx === undefined) { sx = sc.w / 2; sy = sc.h / 2; }
    if (!sc.zoomAt(k, sx, sy)) return;
    labZoom.zoom = sc.zoom; labZoom.off = sc.off.slice();
    afterZoom();
  }
  function panLab(dx, dy, v) {
    var sc = v.scene;
    sc.panBy(dx, dy);
    labZoom.off = sc.off.slice();
    afterZoom();
  }
  function resetZoom() {
    labZoom.zoom = 1; labZoom.off = [0, 0, 0];
    afterZoom();
  }
  function afterZoom() {
    syncLabScenes();
    labDirty = true; requestFrame();
    var z = labZoom.zoom, txt = (z < 9.95 ? z.toFixed(1) : Math.round(z)) + '×';
    views.forEach(function (v) {
      setText(v.zoomOut, txt);
      v.zoomBtns.out.disabled = z <= 1.001;
      v.zoomBtns.fit.disabled = z <= 1.001;
      v.zoomBtns['in'].disabled = z >= ZOOM_MAX - 0.001;
      v.box.classList.toggle('is-zoomed', z > 1.001);
    });
  }
  var hintTimer = 0;
  function showZoomHint(v) {
    views.forEach(function (o) { o.box.classList.toggle('show-hint', o === v); });
    clearTimeout(hintTimer);
    hintTimer = setTimeout(function () { views.forEach(function (o) { o.box.classList.remove('show-hint'); }); }, 1400);
  }
  var IS_MAC = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent || '');
  // Enlarge: one plot takes two thirds of the width, the other two stack beside it.
  var focusKind = null;
  function setFocus(kind) {
    focusKind = kind;
    var plots = document.querySelector('.plots');
    if (kind) plots.setAttribute('data-focus', kind); else plots.removeAttribute('data-focus');
    views.forEach(function (v) {
      var on = v.kind === kind;
      v.fig.classList.toggle('is-focus', on);
      v.enlarge.setAttribute('aria-pressed', on ? 'true' : 'false');
      v.enlarge.textContent = on ? 'Side by side' : 'Enlarge';
      v.enlarge.title = on ? 'Show the three plots at equal size' : 'Make this plot large; the other two shrink beside it';
    });
    labDirty = true; requestFrame();
  }
  function buildEnlarge(v) {
    var b = document.createElement('button');
    b.type = 'button'; b.className = 'enlarge';
    b.addEventListener('click', function () { setFocus(focusKind === v.kind ? null : v.kind); });
    v.enlarge = b;
    v.fig.querySelector('figcaption').appendChild(b);
  }

  function buildZoomUI(v) {
    buildEnlarge(v);
    var ui = document.createElement('div');
    ui.className = 'zoom-ui';
    ui.setAttribute('role', 'group');
    ui.setAttribute('aria-label', 'Zoom (all three plots)');
    v.zoomBtns = {};
    [['in', '+', 'Zoom in'], ['out', '−', 'Zoom out'], ['fit', '⤢', 'Fit the whole chart']].forEach(function (b) {
      var el = document.createElement('button');
      el.type = 'button'; el.className = 'zoom-btn'; el.textContent = b[1];
      el.setAttribute('aria-label', b[2]); el.title = b[2];
      el.addEventListener('click', function () {
        if (b[0] === 'fit') resetZoom(); else zoomLab(b[0] === 'in' ? 1.5 : 1 / 1.5, v);
      });
      v.zoomBtns[b[0]] = el;
      ui.appendChild(el);
    });
    v.zoomOut = document.createElement('output');
    v.zoomOut.className = 'zoom-level';
    ui.insertBefore(v.zoomOut, v.zoomBtns.fit);
    v.box.appendChild(ui);
    var hint = document.createElement('p');
    hint.className = 'zoom-hint';
    hint.setAttribute('aria-hidden', 'true');
    hint.textContent = (IS_MAC ? '⌘' : 'Ctrl') + ' + scroll, or pinch, to zoom';
    v.box.appendChild(hint);
  }

  function stepAll() {
    if (sim.step >= MAX_STEPS) return false;
    var h = hp();
    sim.runs.forEach(function (run) {
      run.prevP = run.state.p;
      if (!run.diverged) {
        var pr = preview(run.state, sim.geo, h);
        run.state = pr.next; run.trail.push(pr.next.p);
        if (isDiverged(run.state)) run.diverged = true;
      }
      var ref = run.ref;
      if (!ref.diverged) {
        var rp = preview(ref.state, sim.geo0, h);
        ref.state = rp.next; ref.trail.push(rp.next.p);
        if (isDiverged(ref.state)) ref.diverged = true;
      }
    });
    sim.step++;
    return true;
  }

  function allDone() {
    if (sim.step >= MAX_STEPS) return true;
    return sim.runs.every(function (r) { return r.diverged || lossAt(sim.geo, r.state.p) < DONE_LOSS; });
  }

  function play() {
    pendingPlay = false;
    if (allDone()) resetRuns();
    sim.playing = true; sim.lastT = 0; sim.acc = 1; sim.tween = null;
    updatePlayButton(); requestFrame();
  }
  function pause(msg) {
    var was = sim.playing;
    sim.playing = false; updatePlayButton();
    if (was && msg) announce(msg);
    renderLabNow();
  }
  function togglePlay() {
    if (sim.playing) pause('Paused at step ' + sim.step + '.');
    else { play(); announce('Playing.'); }
  }
  function stepOnce() {
    pendingPlay = false;
    if (sim.playing) pause();
    if (!stepAll()) { announce('Step limit reached. Press Reset to start again.'); return; }
    var dur = reduceMotion ? 0 : 260;
    sim.tween = { t0: performance.now(), dur: dur };
    renderLabNow();
    setTimeout(function () { if (sim.tween && performance.now() - sim.tween.t0 >= sim.tween.dur) renderLabNow(); }, dur + 40);
    announceStep();
  }
  function doReset() {
    pendingPlay = false;
    pause(); resetRuns();
    announce('Reset. Paths, step counters and optimizer histories cleared; settings kept.');
  }
  function updatePlayButton() {
    $('btn-play').innerHTML = sim.playing
      ? '<span aria-hidden="true" class="ico">❚❚</span> Pause'
      : '<span aria-hidden="true" class="ico">▶</span> Play';
  }

  function setStart(p) {
    var q = [clamp(p[0], -LIMIT + 0.05, LIMIT - 0.05), clamp(p[1], -LIMIT + 0.05, LIMIT - 0.05)];
    settings.startUV = worldToUV(settings.rot, q);
    pendingPlay = false;
    resetRuns();
    syncChips();
    announce('Start moved to θ = (' + q[0].toFixed(2) + ', ' + q[1].toFixed(2) + '), loss ' + fmt(lossAt(sim.geo, sim.geo.start)) + '. Histories cleared.');
  }
  function resetStart() {
    settings.startUV = DEFAULT_START_UV.slice();
    resetRuns(); syncChips();
    announce('Start reset to the default point.');
  }

  function setView(mode) {
    if (mode === viewMode) return;
    if (viewMode === '3d') last3D = { yaw: labCam.yaw, pitch: labCam.pitch, lift: labCam.lift };
    viewMode = mode;
    animateCam(mode === 'top' ? CAM_TOP : last3D);
    var b = $('btn-view');
    b.setAttribute('aria-pressed', mode === 'top' ? 'true' : 'false');
    b.textContent = mode === 'top' ? '3D view' : 'Top view (2D)';
    views.forEach(function (v) { v.canvas.classList.toggle('is-top', mode === 'top'); });
  }
  function animateCam(to) {
    if (reduceMotion) { assign(labCam, to); syncLabScenes(); renderLabNow(); return; }
    camAnim = { from: assign({}, labCam), to: assign({}, to), t0: performance.now(), dur: 750 };
    requestFrame();
  }
  function stepCamAnim(now) {
    var a = smooth((now - camAnim.t0) / camAnim.dur);
    labCam.yaw = lerp(camAnim.from.yaw, camAnim.to.yaw, a);
    labCam.pitch = lerp(camAnim.from.pitch, camAnim.to.pitch, a);
    labCam.lift = lerp(camAnim.from.lift, camAnim.to.lift, a);
    if (a >= 1) camAnim = null;
    syncLabScenes();
    labDirty = true;
  }

  function setupLabViews() {
    KINDS.forEach(function (kind) {
      var fig = $('plot-' + kind), canvas = fig.querySelector('canvas'), box = fig.querySelector('.canvas-box');
      var v = { kind: kind, fig: fig, canvas: canvas, box: box, scene: new Scene(canvas, 'stable'), fields: {}, hover: null };
      var els = fig.querySelectorAll('[data-f]');
      for (var i = 0; i < els.length; i++) v.fields[els[i].getAttribute('data-f')] = els[i];
      views.push(v);
      buildZoomUI(v);
      bindPlotPointer(v);
    });
    afterZoom();
    setFocus(null);
    function size() {
      var changed = false;
      views.forEach(function (v) { if (v.scene.resize(v.box.clientWidth, v.box.clientHeight)) changed = true; });
      if (changed) renderLabNow();
    }
    size();
    if ('ResizeObserver' in window) { var ro = new ResizeObserver(size); views.forEach(function (v) { ro.observe(v.box); }); }
    window.addEventListener('resize', size);
  }

  // Click (or tap) a plot to move the shared start. Drag to orbit all three views together
  // (Shift-drag, or any drag in top view, pans when zoomed). Ctrl/⌘ + wheel or a pinch zooms.
  function bindPlotPointer(v) {
    var c = v.canvas, down = null, touches = {}, pinch = null;
    function local(e) { var r = c.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }
    function nTouch() { return Object.keys(touches).length; }
    function pinchInfo() {
      var ids = Object.keys(touches), a = touches[ids[0]], b = touches[ids[1]], r = c.getBoundingClientRect();
      return { d: Math.max(1, Math.hypot(a[0] - b[0], a[1] - b[1])), mx: (a[0] + b[0]) / 2 - r.left, my: (a[1] + b[1]) / 2 - r.top };
    }
    c.addEventListener('pointerdown', function (e) {
      if (e.button !== 0) return;
      touches[e.pointerId] = [e.clientX, e.clientY];
      try { c.setPointerCapture(e.pointerId); } catch (err) { /* ignore */ }
      if (nTouch() === 2) {                 // second finger: pinch-zoom instead of a click or an orbit
        down = null; c.classList.remove('dragging'); clearHover();
        pinch = pinchInfo();
        return;
      }
      down = { x: e.clientX, y: e.clientY, lx: e.clientX, ly: e.clientY, yaw: labCam.yaw, pitch: labCam.pitch, drag: false,
        pan: e.shiftKey || viewMode === 'top' };
    });
    c.addEventListener('pointermove', function (e) {
      if (touches[e.pointerId]) touches[e.pointerId] = [e.clientX, e.clientY];
      if (pinch && nTouch() === 2) {
        var p2 = pinchInfo();
        zoomLab(p2.d / pinch.d, v, p2.mx, p2.my);
        panLab(p2.mx - pinch.mx, p2.my - pinch.my, v);
        pinch = p2;
        return;
      }
      if (down) {
        var dx = e.clientX - down.x, dy = e.clientY - down.y;
        if (Math.hypot(dx, dy) > 6) down.moved = true;       // a drag is never a click, even when it can't orbit or pan
        if (!down.drag && down.moved && !camAnim && (down.pan ? labZoom.zoom > 1.001 : viewMode === '3d')) {
          down.drag = true; c.classList.add('dragging'); clearHover();
        }
        if (down.drag) {
          if (down.pan) panLab(e.clientX - down.lx, e.clientY - down.ly, v);
          else {
            labCam.yaw = down.yaw - dx * 0.45;
            labCam.pitch = clamp(down.pitch + dy * 0.35, 12, 89);
            syncLabScenes(); labDirty = true; requestFrame();
          }
          down.lx = e.clientX; down.ly = e.clientY;
        }
        return;
      }
      var L = local(e), p = v.scene.pick(L[0], L[1]);
      views.forEach(function (o) { o.hover = o === v ? p : null; });
      c.classList.toggle('can-pick', !!p);
      labDirty = true; requestFrame();
    });
    function end(e, cancelled) {
      delete touches[e.pointerId];
      if (pinch) { if (nTouch() < 2) pinch = null; return; }
      if (!down) return;
      var wasDrag = down.drag || down.moved;
      down = null; c.classList.remove('dragging');
      if (!wasDrag && !cancelled) {
        var L = local(e), p = v.scene.pick(L[0], L[1]);
        if (p) setStart(p);
      }
    }
    c.addEventListener('pointerup', function (e) { end(e, false); });
    c.addEventListener('pointercancel', function (e) { end(e, true); });
    c.addEventListener('pointerleave', function () { if (!down) clearHover(); });
    c.addEventListener('wheel', function (e) {
      if (!(e.ctrlKey || e.metaKey)) { showZoomHint(v); return; }     // a plain wheel keeps scrolling the page
      e.preventDefault();
      var dy = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 300 : 1);
      var L = local(e);
      zoomLab(Math.exp(-clamp(dy, -60, 60) * 0.006), v, L[0], L[1]);
    }, { passive: false });
    c.addEventListener('keydown', function (e) {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      var step = e.shiftKey ? 0.6 : 0.2, s = sim.geo.start, handled = true;
      if (e.key === 'ArrowLeft') setStart([s[0] - step, s[1]]);
      else if (e.key === 'ArrowRight') setStart([s[0] + step, s[1]]);
      else if (e.key === 'ArrowUp') setStart([s[0], s[1] + step]);
      else if (e.key === 'ArrowDown') setStart([s[0], s[1] - step]);
      else if (e.key === '+' || e.key === '=') zoomLab(1.25, v);
      else if (e.key === '-' || e.key === '_') zoomLab(0.8, v);
      else if (e.key === '0') resetZoom();
      else if ((e.key === '[' || e.key === ']') && viewMode === '3d') { labCam.yaw += e.key === '[' ? -15 : 15; syncLabScenes(); renderLabNow(); }
      else if ((e.key === '{' || e.key === '}') && viewMode === '3d') { labCam.pitch = clamp(labCam.pitch + (e.key === '}' ? 8 : -8), 12, 89); syncLabScenes(); renderLabNow(); }
      else handled = false;
      if (handled) e.preventDefault();
    });
  }
  function clearHover() { views.forEach(function (o) { o.hover = null; }); labDirty = true; requestFrame(); }

  function renderLabNow() {
    if (!views.length || !sim.runs.length) return;
    if (!vis.lab) { sim.tween = null; labDirty = true; return; }
    renderLab(performance.now());
    if (sim.playing || sim.tween || camAnim) requestFrame();
  }

  function renderLab(now) {
    labDirty = false;
    var a = null;
    if (sim.tween) {
      var raw = sim.tween.dur > 0 ? (now - sim.tween.t0) / sim.tween.dur : 1;
      if (raw >= 1) sim.tween = null; else a = smooth(Math.max(0, raw));
    }
    var h = hp();
    sim.runs.forEach(function (run) { run.pr = run.diverged ? null : preview(run.state, sim.geo, h); });
    views.forEach(function (v, i) { if (v.scene.w) drawLabView(v, sim.runs[i], a); });
    updateReadouts(); updateGlobal();
  }

  function drawLabView(v, run, tweenA) {
    var sc = v.scene, col = COLORS[run.kind];
    sc.renderBase();
    var ctx = sc.blit();
    drawStar(ctx, sc.floor([0, 0]));
    if (inDomain(sim.geo.start)) drawStart(ctx, sc.surf(sim.geo.start));

    var tp = run.trail, pts = tp, dotP = run.state.p, tweening = tweenA !== null && tp.length >= 2;
    if (tweening) {
      dotP = [lerp(run.prevP[0], run.state.p[0], tweenA), lerp(run.prevP[1], run.state.p[1], tweenA)];
      pts = tp.slice(0, tp.length - 1).concat([dotP]);
    }
    drawTrail(sc, ctx, pts, col, { dots: true });

    if (settings.overlay && settings.rot !== 0 && run.ref.trail.length > 1) {
      var c = sim.geo.c, s = sim.geo.s;
      var rp = run.ref.trail.map(function (p) { return [p[0] * c - p[1] * s, p[0] * s + p[1] * c]; });
      drawDottedOverlay(sc, ctx, rp);
    }

    var inside = inDomain(dotP);
    run.arrowScale = 1;
    if (inside && !run.diverged && !tweening && run.pr) run.arrowScale = drawUpdateArrows(sc, ctx, dotP, run.pr, col, true);
    if (inside && !run.diverged) { drawDrop(sc, ctx, dotP, col); drawDot(ctx, sc.surf(dotP), col, 6.5); }
    if (!inside) drawOffChart(sc, ctx, dotP, col, run.diverged);
    if (v.hover) drawPickCursor(sc, ctx, v.hover, 'start here · loss ' + fmt(lossAt(sim.geo, v.hover)));
  }

  // The rotated 0° run, drawn as white dots along its path.
  function drawDottedOverlay(sc, ctx, pts) {
    for (var i = 0; i < pts.length; i++) {
      if (!inDomain(pts[i])) continue;
      var P = sc.surf(pts[i]);
      ctx.beginPath(); ctx.arc(P[0], P[1], 2.2, 0, Math.PI * 2);
      ctx.fillStyle = '#ffffff'; ctx.fill(); ctx.lineWidth = 1; ctx.strokeStyle = CASING; ctx.stroke();
    }
  }

  function runStatus(run, L) {
    if (run.diverged) return { cls: 'bad', text: 'Diverged: stopped at step ' + run.state.t + '. Axes stay fixed.' };
    if (!inDomain(run.state.p)) return { cls: 'warn', text: 'Off chart: still running. Axes stay fixed.' };
    if (run.state.t === 0) return { cls: '', text: run.kind === 'gd' ? 'Ready: no history to track' : 'Ready: gradient history is zero' };
    if (L < AT_MIN_LOSS) return { cls: 'good', text: 'At the minimum (loss < 10⁻⁶)' };
    if (sim.step >= MAX_STEPS) return { cls: '', text: 'Step limit reached' };
    return { cls: '', text: '' };
  }

  function updateReadouts() {
    views.forEach(function (v, i) {
      var run = sim.runs[i], f = v.fields, st = run.state, L = lossAt(sim.geo, st.p);
      setText(f.step, String(st.t));
      setText(f.loss, fmt(L));
      var aria = NAMES[run.kind] + ' 3D loss surface. Step ' + st.t + ', loss ' + fmt(L) + '.';
      if (!run.pr) {
        setText(f.mag, '—'); setText(f.angle, '—'); setText(f.dl, '—'); f.dl.className = '';
      } else {
        var d = run.pr.delta, dl = Math.hypot(d[0], d[1]), ang = angleToNegGrad(run.pr);
        var dL = lossAt(sim.geo, run.pr.next.p) - L;
        setText(f.mag, fmt(dl));
        setText(f.angle, ang === null ? '—' : Math.round(ang) + '°');
        setText(f.dl, (dL > 0 ? '+' : dL < 0 ? '−' : '') + fmt(Math.abs(dL)));
        f.dl.className = dL < 0 ? 'down' : dL > 0 ? 'up' : '';
        aria += ' Next update length ' + fmt(dl) + (ang === null ? '' : ', ' + Math.round(ang) + ' degrees from steepest descent') +
          ', loss would ' + (dL <= 0 ? 'fall' : 'rise') + ' by ' + fmt(Math.abs(dL)) + '. Click or use arrow keys to move the start.';
      }
      var k = run.arrowScale;
      setText(f.scale, k > 1 ? 'Δθ arrow drawn ×' + (k < 10 ? k.toFixed(1) : Math.round(k)) + ' (too short to see)' : '');
      var stt = runStatus(run, L);
      setText(f.status, stt.text);
      f.status.className = 'status ' + stt.cls;
      if (v.canvas.getAttribute('aria-label') !== aria) v.canvas.setAttribute('aria-label', aria);
    });
  }
  function updateGlobal() {
    setText($('global-step'), String(sim.step));
    var s = sim.geo.start;
    setText($('start-out'), '(' + s[0].toFixed(2) + ', ' + s[1].toFixed(2) + ')');
    syncChips();
  }

  var announceTimer = 0;
  function announce(msg) {
    var el = $('live');
    clearTimeout(announceTimer); el.textContent = '';
    announceTimer = setTimeout(function () { el.textContent = msg; }, 30);
  }
  function announceStep() {
    var h = hp();
    announce('Step ' + sim.step + '. ' + sim.runs.map(function (run) {
      if (run.diverged) return SHORT[run.kind] + ' diverged';
      var pr = preview(run.state, sim.geo, h), ang = angleToNegGrad(pr);
      return SHORT[run.kind] + ' loss ' + fmt(lossAt(sim.geo, run.state.p)) + (ang === null ? '' : ', next step ' + Math.round(ang) + '° from steepest descent');
    }).join('; ') + '.');
  }

  /* ---------- controls ---------- */
  function syncControls() {
    $('lr').value = String(Math.max(0, LR_VALUES.indexOf(settings.lr)));
    $('kappa').value = String(settings.kappa);
    $('beta').value = String(settings.beta);
    $('rot').value = String(settings.rot);
    $('overlay').checked = !!settings.overlay;
    $('speed').value = String(settings.speed);
    syncOutputs();
  }
  function syncOutputs() {
    var lrTxt = String(settings.lr), kTxt = String(settings.kappa), bTxt = settings.beta.toFixed(2);
    var rTxt = (settings.rot < 0 ? '−' + Math.abs(settings.rot) : settings.rot) + '°';
    setText($('lr-out'), lrTxt); setText($('kappa-out'), kTxt); setText($('beta-out'), bTxt); setText($('rot-out'), rTxt);
    $('lr').setAttribute('aria-valuetext', 'eta ' + lrTxt);
    $('kappa').setAttribute('aria-valuetext', 'kappa ' + kTxt);
    $('beta').setAttribute('aria-valuetext', 'beta ' + bTxt);
    $('rot').setAttribute('aria-valuetext', settings.rot + ' degrees');
  }

  function bindControls() {
    $('lr').max = String(LR_VALUES.length - 1);
    $('lr').addEventListener('input', function () { settings.lr = LR_VALUES[+this.value]; syncOutputs(); renderLabNow(); });      // keeps history
    $('kappa').addEventListener('input', function () { settings.kappa = +this.value; syncOutputs(); resetRuns(); });            // geometry → restart
    $('beta').addEventListener('input', function () { settings.beta = +this.value; syncOutputs(); renderLabNow(); });           // keeps history; preview only
    $('rot').addEventListener('input', function () { settings.rot = +this.value; syncOutputs(); resetRuns(); });                // geometry → restart
    $('overlay').addEventListener('change', function () { settings.overlay = this.checked; renderLabNow(); });
    $('speed').addEventListener('change', function () { settings.speed = +this.value; });
    $('btn-play').addEventListener('click', togglePlay);
    $('btn-step').addEventListener('click', stepOnce);
    $('btn-reset').addEventListener('click', doReset);
    $('btn-view').addEventListener('click', function () { setView(viewMode === '3d' ? 'top' : '3d'); });
    $('btn-start').addEventListener('click', resetStart);

    document.addEventListener('keydown', function (e) {
      if (e.altKey || e.ctrlKey || e.metaKey) return;
      var t = e.target, tag = t && t.tagName ? t.tagName : '';
      var isRange = tag === 'INPUT' && t.type === 'range';
      if ((tag === 'INPUT' && !isRange) || tag === 'SELECT' || tag === 'TEXTAREA' || tag === 'BUTTON' || tag === 'A' || (t && t.isContentEditable)) return;
      if (!labInView()) return;            // shortcuts only while the lab is on screen
      if (e.key === ' ' || e.key === 'Spacebar') { e.preventDefault(); togglePlay(); }
      else if (e.key === 'n' || e.key === 'N') { e.preventDefault(); stepOnce(); }
      else if (e.key === 'r' || e.key === 'R') { e.preventDefault(); doReset(); }
    });

    Array.prototype.forEach.call(document.querySelectorAll('[data-lab-tab]'), function (b) {
      b.addEventListener('click', function () { goLabStep(+b.getAttribute('data-lab-tab'), !labFullyInView()); });
    });
  }
  // Picking a preset brings the whole lab (presets to controls) into view if part of it is off screen.
  function labFullyInView() {
    var r = $('lab-panel').getBoundingClientRect();
    return r.top > -4 && r.bottom < window.innerHeight + 4;
  }
  function labInView() {
    var r = $('lab-panel').getBoundingClientRect();
    return r.bottom > 80 && r.top < window.innerHeight - 80;
  }

  /* ---------- experiments (chosen with the preset buttons) ---------- */
  // Each preset explains its settings in plain words (setup), why the effect happens (why),
  // what to watch (look) and the general lesson (takeaway). The strings are authored HTML.
  var HISTORY_STEPS = 9;
  var LAB_STEPS = [
    {
      id: 'free', title: 'Free play',
      setup: [
        ['κ = 10', 'the valley is 10× steeper across than along its floor'],
        ['η = 0.05', 'the learning rate: how big each step is'],
        ['β = 0.9', 'memory: Momentum and Adam keep 90% of their running average at each step']
      ],
      why: [
        'All three plots show the same valley and the same start. At each dot, two arrows answer this page’s question: the <b>dashed</b> one points steepest downhill from that spot, and the <b>solid</b> one is the step that optimizer is about to take.',
        'When the two arrows line up, the optimizer is simply following the local slope. When they split apart, it’s using something more: a memory of earlier slopes (<span class="t-mom">Momentum</span> and <span class="t-adam">Adam</span>), or a separate step size for each axis (<span class="t-adam">Adam</span>).'
      ],
      look: 'Click anywhere on a bowl to start there. From high on a wall, <span class="t-gd">GD</span> drops straight down the slope, while the other two take different routes to the ★.',
      takeaway: '“Angle to −∇L” under each plot measures how far the next step turns away from steepest descent.',
      chips: [
        { label: 'Default start', resetStart: true },
        { label: 'Near the valley floor', note: 'gentle slope', start: [-3.6, 0.15] },
        { label: 'High on a wall', note: 'steep slope', start: [-1, 1.2] }
      ]
    },
    {
      id: 'zigzag', num: 1, title: 'Zigzag in a narrow valley',
      setup: [
        ['κ = 20', 'a very narrow valley: its walls are 20× steeper than its floor'],
        ['η = 0.09', 'big steps'],
        ['β = 0.9', 'the usual memory for Momentum and Adam']
      ],
      why: [
        '<span class="t-gd">GD</span>’s step is η × slope. On a steep wall the slope is large, so a big η throws GD <em>past</em> the bottom of the valley and up the opposite wall. There the slope points back, so it overshoots the other way: a zigzag.',
        'Whether the zigzag dies out depends on <b>η × steepness</b>. Here that is 0.09 × 20 = 1.8. Below 2, each bounce is smaller than the last. At exactly 2 (η = 0.10) the bounces never shrink, and above 2 (η = 0.11) each one is bigger, so GD flies off the chart.',
        '<span class="t-mom">Momentum</span> steps along an average, and the back-and-forth pushes cancel in that average, so its zigzag fades. <span class="t-adam">Adam</span> divides by the slope’s typical size, so its steps stay about η long however steep the wall is.'
      ],
      look: 'GD’s arrows flipping across the valley on every step, while Momentum and Adam settle onto the floor and head for the ★.',
      takeaway: 'The steepest direction sets the largest safe learning rate. Averaging (Momentum) and per-axis rescaling (Adam) make an optimizer more forgiving of a big η.',
      settings: { kappa: 20, lr: 0.09, beta: 0.9, rot: 0, overlay: false },
      play: true,
      chips: [
        { label: 'η = 0.05', note: '× 20 = 1: one hop to the floor', set: { lr: 0.05 }, restart: true, play: true },
        { label: 'η = 0.09', note: '1.8: a zigzag that fades', set: { lr: 0.09 }, restart: true, play: true },
        { label: 'η = 0.10', note: '2: bounces forever', set: { lr: 0.1 }, restart: true, play: true },
        { label: 'η = 0.11', note: '2.2: flies off', set: { lr: 0.11 }, restart: true, play: true }
      ]
    },
    {
      id: 'history', num: 2, title: 'History steers the step',
      setup: [
        ['κ = 10, η = 0.05', 'the valley and step size from the story above'],
        ['step ' + HISTORY_STEPS, 'paused just after Momentum crossed the valley floor'],
        ['β = 0.9', 'each Momentum step is 90% old heading, 10% new slope']
      ],
      why: [
        '<span class="t-mom">Momentum</span> doesn’t step along the slope directly. It keeps a running average <i>m</i> of past slopes and steps along that. β sets how much of the past it keeps.',
        'For the last few steps Momentum was rolling down the wall, so <i>m</i> still points that way. It has just crossed the floor, where the slope now points back, but <i>m</i> hasn’t caught up. Like a ball rolling up the far side of a dip, it keeps going the way it was heading, even though that is now uphill.',
        'The chips change β for the <em>next</em> step only. The history stays the same: you’re choosing how much to trust it. Nothing moves until you press Step.'
      ],
      look: 'Momentum’s “Angle to −∇L” and “Next ΔL”. Past 90° the step goes uphill and ΔL turns red: about 108° at β = 0.9, about 60° (still downhill) at 0.5, and 0° at β = 0.',
      takeaway: 'A step depends on where the optimizer has been, not just where it is. That’s how Momentum can point away from −∇L, even uphill for a moment, and still reach the ★.',
      settings: { kappa: 10, lr: 0.05, beta: 0.9, rot: 0, overlay: false },
      preSteps: HISTORY_STEPS,
      play: false,
      chips: [
        { label: 'β = 0', note: 'forget the past', set: { beta: 0 } },
        { label: 'β = 0.5', note: 'half memory', set: { beta: 0.5 } },
        { label: 'β = 0.9', note: 'mostly memory', set: { beta: 0.9 } },
        { label: 'β = 0.99', note: 'almost all memory', set: { beta: 0.99 } },
        { label: 'Step', note: 'take the previewed step', step: true },
        { label: 'Back to step ' + HISTORY_STEPS, reload: true }
      ]
    },
    {
      id: 'rotate', num: 3, title: 'Rotate the bowl',
      setup: [
        ['45°', 'the valley and the start are turned together'],
        ['θ₁, θ₂', 'the parameter axes stay where they are'],
        ['white dots', 'the path from the unturned valley, turned 45° to match']
      ],
      why: [
        'Turning the valley is like turning the sheet of paper it’s drawn on. <span class="t-gd">GD</span> and <span class="t-mom">Momentum</span> only use the slope’s direction and size, and those turn with the paper, so their whole path turns too and lands right on the white dots.',
        '<span class="t-adam">Adam</span> works one axis at a time: it measures how big the slope usually is along θ₁ and along θ₂, and rescales each separately. Unturned, θ₁ runs along the gentle floor and θ₂ across the steep walls, so each axis has one clear job. Turned 45°, each axis sees a mix of steep and gentle, the rescaling no longer fits the valley, and Adam’s path changes shape, not just angle.'
      ],
      look: 'Adam’s path drifting off the white dots while GD and Momentum stay on them. Compare 30°, 45° and −60°.',
      takeaway: 'Adam’s per-axis scaling helps most when the steep and gentle directions line up with the parameter axes. GD and Momentum don’t care which way the valley points.',
      settings: { kappa: 10, lr: 0.05, beta: 0.9, rot: 45, overlay: true },
      play: true,
      chips: [
        { label: '0°', note: 'no turn: nothing to compare', set: { rot: 0 }, restart: true, play: true },
        { label: '30°', set: { rot: 30 }, restart: true, play: true },
        { label: '45°', set: { rot: 45 }, restart: true, play: true },
        { label: '−60°', set: { rot: -60 }, restart: true, play: true }
      ]
    }
  ];
  var labStep = -1;

  function activateLabStep(i) {
    labStep = i;
    var st = LAB_STEPS[i];
    if (st.settings) {
      sim.playing = false;
      settings = assign({}, settings, st.settings, { startUV: DEFAULT_START_UV.slice() });
      syncControls();
      labZoom.zoom = 1; labZoom.off = [0, 0, 0];
      resetRuns();
      afterZoom();
      for (var k = 0; k < (st.preSteps || 0); k++) stepAll();
      // Auto-play only where the reader can see it: if the explanation pushed the plots
      // below the fold, wait until they scroll into view.
      pendingPlay = false;
      if (st.play && plotsInView()) play();
      else { pendingPlay = !!st.play; updatePlayButton(); }
      if (viewMode !== '3d') setView('3d');
      announce((st.num ? 'Experiment ' + st.num + ' loaded: ' : '') + st.title + '.');
    }
    showGuide(st);
    renderLabNow();
  }

  var pendingPlay = false;
  function plotsInView() {
    var r = document.querySelector('.plots').getBoundingClientRect(), vh = window.innerHeight;
    return r.top < vh * 0.6 && r.bottom > vh * 0.35;
  }
  function checkPendingPlay() {
    if (pendingPlay && plotsInView()) { pendingPlay = false; if (!sim.playing && sim.step === 0) play(); }
  }

  function showGuide(st) {
    setText($('guide-title'), (st.num ? 'Experiment ' + st.num + ' · ' : '') + st.title);
    $('guide-setup').innerHTML = st.setup.map(function (r) { return '<div><dt>' + r[0] + '</dt><dd>' + r[1] + '</dd></div>'; }).join('');
    $('guide-why').innerHTML = st.why.map(function (t) { return '<p>' + t + '</p>'; }).join('');
    $('guide-look').innerHTML = st.look;
    $('guide-takeaway').innerHTML = '<b>Takeaway</b> ' + st.takeaway;
    var box = $('guide-chips');
    box.innerHTML = '';
    st.chips.forEach(function (chip) {
      var b = document.createElement('button');
      b.type = 'button';
      b.className = 'chip' + (chip.set ? '' : ' chip-action');
      var l = document.createElement('b'); l.textContent = chip.label; b.appendChild(l);
      if (chip.note) { var n = document.createElement('span'); n.textContent = chip.note; b.appendChild(n); }
      if (chip.set) b.setAttribute('aria-pressed', 'false');
      b._chip = chip;
      b.addEventListener('click', function () { applyChip(chip); });
      box.appendChild(b);
    });
    Array.prototype.forEach.call(document.querySelectorAll('[data-lab-tab]'), function (t) {
      t.setAttribute('aria-pressed', +t.getAttribute('data-lab-tab') === labStep ? 'true' : 'false');
    });
    syncChips();
    Array.prototype.forEach.call(document.querySelectorAll('.g-col'), function (c) { c.scrollTop = 0; });
    updateMoreHints();
  }

  // On wide screens each explanation column has a capped height and scrolls on its own;
  // a fade at the bottom says there is more to read.
  function updateMoreHints() {
    Array.prototype.forEach.call(document.querySelectorAll('.g-col'), function (c) {
      c.classList.toggle('more', c.scrollHeight - c.scrollTop - c.clientHeight > 4);
    });
  }

  function applyChip(chip) {
    if (chip.reload) { activateLabStep(labStep); return; }
    if (chip.step) { stepOnce(); return; }
    if (chip.resetStart) { resetStart(); return; }
    if (chip.start) { setStart(chip.start); return; }
    var geomChanged = false;
    if (chip.set) {
      if ('kappa' in chip.set && chip.set.kappa !== settings.kappa) geomChanged = true;
      if ('rot' in chip.set && chip.set.rot !== settings.rot) geomChanged = true;
      assign(settings, chip.set);
      syncControls();
    }
    if (chip.restart || geomChanged) { sim.playing = false; resetRuns(); }
    if (chip.play) play();
    renderLabNow();
  }

  function syncChips() {
    var btns = $('guide-chips').querySelectorAll('button[aria-pressed]');
    for (var i = 0; i < btns.length; i++) {
      var set = btns[i]._chip.set, on = true;
      for (var k in set) if (settings[k] !== set[k]) on = false;
      var want = on ? 'true' : 'false';
      if (btns[i].getAttribute('aria-pressed') !== want) btns[i].setAttribute('aria-pressed', want);
    }
  }

  // Preset buttons load an experiment. From elsewhere on the page (links, deep links) also bring the lab into view.
  function goLabStep(i, scroll) {
    activateLabStep(i);
    if (scroll) $('lab-panel').scrollIntoView({ behavior: reduceMotion ? 'auto' : 'smooth', block: 'start' });
  }

  /* ==================================================================
     6. Story — one sticky figure that eases from a 2D map into 3D.
        Everything in it is driven by scroll position, so scrolling back plays it in reverse.
     ================================================================== */
  var STORY_HP = { lr: 0.05, beta: 0.9 };
  // Camera at the start of each step. It glides between them as you scroll, so the view turns a
  // little in every section (the last entry is the end of the final step: a slow 70° turn).
  var STORY_KEYS = [
    { yaw: -98, pitch: 90, lift: 0 },   // 01 the map
    { yaw: -90, pitch: 90, lift: 0 },   // 02 contours
    { yaw: -84, pitch: 90, lift: 0 },   // 03 lift-off
    { yaw: -56, pitch: 38, lift: 1 },   // 04 the gradient
    { yaw: -70, pitch: 46, lift: 1 },   // 05 GD
    { yaw: -44, pitch: 34, lift: 1 },   // 06 Momentum
    { yaw: -80, pitch: 52, lift: 1 },   // 07 Adam
    { yaw: -62, pitch: 40, lift: 1 },   // 08 all three
    { yaw: 8, pitch: 46, lift: 1 }
  ];
  var STORY_MAP = { yaw: -90, pitch: 90, lift: 0 }, STORY_3D = { yaw: -64, pitch: 40, lift: 1 };
  var REVEAL_N = 130;
  var story = { scene: null, stage: null, steps: [], s: 0, sv: 0, mix: 0, mixV: 0, introOverlap: 0, lastT: 0, i: -1, runs: {}, geo: null, cap: 1, Ls: 0, hover: null, dirty: true };

  function setupStory() {
    var canvas = $('story-canvas');
    story.stage = canvas.parentNode;
    story.scene = new Scene(canvas, 'tight');
    story.steps = Array.prototype.slice.call(document.querySelectorAll('.story .step'));
    story.geo = makeGeometry(10, 0);
    story.cap = capFor(story.geo);
    story.Ls = lossAt(story.geo, story.geo.start);
    KINDS.forEach(function (k) {
      var st = initState(k, story.geo), list = [st];
      for (var i = 0; i < 260; i++) { st = preview(st, story.geo, STORY_HP).next; list.push(st); }
      story.runs[k] = list;
    });
    story.scene.set({ geo: story.geo, cap: story.cap });
    function size() {
      placeCards();
      var intro = document.querySelector('.intro');
      story.introOverlap = intro && window.innerWidth >= 900
        ? Math.max(0, intro.getBoundingClientRect().right - story.stage.getBoundingClientRect().left + 12) : 0;
      if (story.scene.resize(story.stage.clientWidth, story.stage.clientHeight)) { story.dirty = true; requestFrame(); }
    }
    size();
    if ('ResizeObserver' in window) {
      var ro = new ResizeObserver(size);
      ro.observe(story.stage);
    }
    window.addEventListener('resize', size);
    canvas.addEventListener('pointermove', function (e) {
      var r = canvas.getBoundingClientRect();
      story.hover = story.scene.pick(e.clientX - r.left, e.clientY - r.top);
      story.dirty = true; requestFrame();
    });
    canvas.addEventListener('pointerleave', function () { story.hover = null; story.dirty = true; requestFrame(); });
  }

  // Each card sticks while its section scrolls by: centered beside the figure on wide screens,
  // under the figure on phones. A card too tall for the space slides up just enough to fit.
  function placeCards() {
    var vh = window.innerHeight, narrow = window.innerWidth < 900;
    story.steps.forEach(function (el) {
      var card = el.querySelector('.card'), room = narrow ? vh * 0.68 : vh - 24;
      // Type scales with the column (CSS); a card that would still be too tall shrinks to fit.
      card.style.fontSize = '';
      var h = card.offsetHeight;
      for (var k = 0; k < 3 && h > room; k++) {
        card.style.fontSize = Math.max(13, parseFloat(getComputedStyle(card).fontSize) * Math.max(0.6, room / h)) + 'px';
        h = card.offsetHeight;
      }
      var want = narrow ? vh * 0.56 + 10 : (vh - h) / 2;
      card.style.top = Math.round(Math.max(10, Math.min(want, vh - h - 12))) + 'px';
    });
  }

  function storyCam(s) {
    if (reduceMotion) {                        // no turning: only the lift from map to 3D
      var t = smooth(s - 2);
      return { yaw: lerp(STORY_MAP.yaw, STORY_3D.yaw, t), pitch: lerp(STORY_MAP.pitch, STORY_3D.pitch, t), lift: t };
    }
    var n = STORY_KEYS.length - 1, i = clamp(Math.floor(s), 0, n - 1), f = smooth(s - i), A = STORY_KEYS[i], B = STORY_KEYS[i + 1];
    return { yaw: lerp(A.yaw, B.yaw, f), pitch: lerp(A.pitch, B.pitch, f), lift: lerp(A.lift, B.lift, f) };
  }

  // Scroll progress f (0…1 through a section) → how many optimizer steps are drawn (fractional).
  // The power curve spends more scrolling on the early, more interesting steps.
  function revealAt(f, span) { return REVEAL_N * Math.pow(clamp((f - 0.04) / span, 0, 1), 1.7); }

  // Position along a precomputed run at fractional step x: the dot slides along each update.
  function runAt(list, x) {
    var i = Math.min(Math.floor(x), list.length - 2), t = clamp(x - i, 0, 1), a = list[i].p, b = list[i + 1].p;
    return { i: i, t: t, p: [lerp(a[0], b[0], t), lerp(a[1], b[1], t)] };
  }

  // Smooth the scroll position a little so wheel notches glide instead of jumping.
  function advanceStory(now) {
    if (reduceMotion) { story.sv = story.s; story.mixV = story.mix; return false; }
    var dt = clamp(now - (story.lastT || now), 0, 64), k = 1 - Math.exp(-dt / 90);
    story.lastT = now;
    story.sv += (story.s - story.sv) * k;
    if (Math.abs(story.s - story.sv) < 4e-4) story.sv = story.s;
    story.mixV += (story.mix - story.mixV) * k;
    if (Math.abs(story.mix - story.mixV) < 1e-3) story.mixV = story.mix;
    return story.sv !== story.s || story.mixV !== story.mix;
  }

  /* ---------- title screen: the same figure loops 2D map → 3D valley → 2D map ---------- */
  var INTRO_T = 30000;                         // one slow, idle loop, in ms
  var INTRO_STILL = { yaw: -64, pitch: 40, lift: 1 };
  function introPhase(now) { return (now % INTRO_T) / INTRO_T; }
  function introCam(now) {
    if (reduceMotion) return INTRO_STILL;
    var u = introPhase(now);
    // The map tilts up into 3D gradually while the optimizers make their way down,
    // drifts a little, then settles back onto the flat map as the paths fade.
    var down = smooth((u - 0.78) / 0.17);
    var lift = smooth((u - 0.06) / 0.56) * (1 - down);
    return { yaw: -90 + 40 * smooth((u - 0.06) / 0.72) * (1 - down), pitch: lerp(90, 40, lift), lift: lift };
  }
  // How much of each path to show, and how visible, at this point in the loop.
  function introReveal(now) {
    if (reduceMotion) return { x: REVEAL_N, a: 1 };
    var u = introPhase(now);
    return { x: REVEAL_N * Math.pow(clamp(u / 0.7, 0, 1), 1.5), a: 1 - smooth((u - 0.86) / 0.11) };
  }
  // Fade the landscape out toward its own outline with an elliptical mask, so its square edges
  // and corners melt into the page. edgeAlpha is how much survives at the rim (1 = no mask).
  function softEdges(sc, ctx, edgeAlpha) {
    var mnx = Infinity, mxx = -Infinity, mny = Infinity, mxy = -Infinity;
    for (var k = 0; k < 8; k++) {
      var P = sc.proj(k & 1 ? LIMIT : -LIMIT, k & 2 ? LIMIT : -LIMIT, k & 4 ? sc.Hz : 0);
      mnx = Math.min(mnx, P[0]); mxx = Math.max(mxx, P[0]); mny = Math.min(mny, P[1]); mxy = Math.max(mxy, P[1]);
    }
    var rw = (mxx - mnx) / 2, rh = (mxy - mny) / 2;
    if (rw < 10 || rh < 10) return;
    ctx.save();
    ctx.globalCompositeOperation = 'destination-in';
    ctx.translate((mnx + mxx) / 2, (mny + mxy) / 2);
    ctx.scale(1, rh / rw);
    var g = ctx.createRadialGradient(0, 0, 0, 0, 0, rw);
    g.addColorStop(0, 'rgba(0,0,0,1)');
    g.addColorStop(0.5, 'rgba(0,0,0,1)');
    g.addColorStop(0.92, 'rgba(0,0,0,' + edgeAlpha.toFixed(3) + ')');
    g.addColorStop(1, 'rgba(0,0,0,' + edgeAlpha.toFixed(3) + ')');
    ctx.fillStyle = g;
    ctx.fillRect(-sc.w * 4, -sc.h * 8, sc.w * 8, sc.h * 16);
    ctx.restore();
  }
  function lerpYaw(a, b, t) { var d = ((b - a) % 360 + 540) % 360 - 180; return a + d * t; }
  function blendCam(A, B, t) {
    return { yaw: lerpYaw(A.yaw, B.yaw, t), pitch: lerp(A.pitch, B.pitch, t), lift: lerp(A.lift, B.lift, t) };
  }

  var STORY_CAPTIONS = [
    'Top view: each color band is a range of loss. Hover to read it.',
    'Bright ring: every point on it has loss {L}.',
    'Height = loss. The rings are horizontal slices of the bowl.',
    'Dashed arrow: −∇L, steepest downhill from the start.',
    '', '', '',
    'Same start, same η, same β: three different paths to the ★.'
  ];

  function renderStory(now) {
    story.dirty = false;
    var sc = story.scene;
    if (!sc.w) return;
    now = now || performance.now();
    var sv = story.sv, i = clamp(Math.floor(sv), 0, story.steps.length - 1), f = sv - i;
    var mix = smooth(story.mixV);              // 0 = title screen, 1 = story
    var cam = mix < 1 ? blendCam(introCam(now), storyCam(sv), mix) : storyCam(sv);
    // Title screen: keep clear of the title text, sit a little smaller, and drop the axes.
    var room = 1 - mix, pad = 0.03 * Math.min(sc.w, sc.h) * room;
    var inset = [story.introOverlap * room + pad, pad, pad, pad];
    sc.set(cam); sc.set({ inset: inset, noAxes: mix < 0.5 });
    story.stage.style.setProperty('--box', mix.toFixed(3));
    sc.renderBase();
    var ctx = sc.blit();
    // Title screen: the landscape's outer edges melt into the page, so only the bowl and the
    // race stand out. The mask lifts as the story begins.
    if (mix < 1) softEdges(sc, ctx, mix);
    var geo = story.geo, start = geo.start;
    var caption = (STORY_CAPTIONS[i] || '').replace('{L}', fmt(story.Ls));
    drawStar(ctx, sc.floor([0, 0]));
    if (mix < 1) {
      // the title-screen race (it restarts every loop) fades out as the story begins
      var rv = introReveal(now), at3 = [];
      ctx.save();
      ctx.globalAlpha = rv.a * (1 - mix);
      KINDS.forEach(function (k) {
        var list = story.runs[k], at = runAt(list, rv.x), pts = [];
        for (var q = 0; q <= at.i; q++) pts.push(list[q].p);
        if (at.t > 0) pts.push(at.p);
        drawTrail(sc, ctx, pts, COLORS[k], { width: 2.6 });
        at3.push([k, at.p]);
      });
      at3.forEach(function (e) { drawDot(ctx, sc.surf(e[1]), COLORS[e[0]], 6.5); });
      ctx.restore();
      if (mix < 0.5) caption = '';
    }
    if (i >= 1 && i <= 3) {
      // Step 02: the highlighted ring sweeps out from the minimum to the start as you scroll.
      var Lr = i === 1 ? story.Ls * Math.pow(smooth(f / 0.6), 1.6) : story.Ls;
      if (Lr > 1e-3) {
        drawRing3D(sc, ctx, Lr, '#ffffff', 2.6);
        var top = sc.surf([0, Math.sqrt(2 * Lr / geo.kappa)]);
        haloText(ctx, 'loss ' + fmt(Lr), top[0], top[1] - 14, '#ffffff');
        if (i === 1) caption = Lr < story.Ls * 0.999 ? 'Every point on the bright ring has loss ' + fmt(Lr) + '. Keep scrolling.' : caption;
      }
    }
    drawStart(ctx, sc.surf(start));
    if (i <= 3) {
      if (i === 3) {
        var pr = preview(initState('gd', geo), geo, STORY_HP);
        ctx.save(); ctx.globalAlpha = smooth(f / 0.25);
        drawUpdateArrows(sc, ctx, start, { g: pr.g, delta: [0, 0], next: pr.next }, '#ffffff', true);
        ctx.restore();
      }
      ctx.save(); ctx.globalAlpha = mix;           // the white marker appears as the story takes over
      drawDrop(sc, ctx, start, '#ffffff');
      drawDot(ctx, sc.surf(start), '#ffffff', 6);
      ctx.restore();
    } else {
      var focus = i === 4 ? 'gd' : i === 5 ? 'mom' : i === 6 ? 'adam' : null;
      var upto = focus ? KINDS.indexOf(focus) : 2;
      var x = focus ? revealAt(f, 0.82) : revealAt(f, 0.6);
      for (var k = 0; k <= upto; k++) {
        var kind = KINDS[k], list = story.runs[kind], col = COLORS[kind];
        var ghost = focus && kind !== focus;
        if (ghost) {
          var all = [];
          for (var j = 0; j <= REVEAL_N; j++) all.push(list[j].p);
          drawTrail(sc, ctx, all, col, { dots: false, alpha: 0.35 });
          continue;
        }
        var at = runAt(list, x), pts = [];
        for (var q = 0; q <= at.i; q++) pts.push(list[q].p);
        if (at.t > 0) pts.push(at.p);
        drawTrail(sc, ctx, pts, col, { dots: true });
        var stt = list[at.i], pr2 = preview(stt, geo, STORY_HP);
        if (focus) drawUpdateArrows(sc, ctx, stt.p, pr2, col, true);
        drawDrop(sc, ctx, at.p, col);
        drawDot(ctx, sc.surf(at.p), col, 6.5);
        if (focus) {
          var ang = angleToNegGrad(pr2);
          caption = NAMES[kind] + ' · step ' + at.i + ' · next step ' + (ang === null ? '—' : Math.round(ang) + '°') +
            ' from −∇L · loss ' + fmt(lossAt(geo, stt.p)) + (at.i === 0 ? ' · scroll to run it' : '');
        }
      }
      if (!focus && x < REVEAL_N) caption = 'Step ' + Math.floor(x) + ' · scroll to race all three. Same start, same η, same β.';
    }
    if (story.hover && mix >= 1) {
      var L = lossAt(geo, story.hover);
      drawPickCursor(sc, ctx, story.hover, 'loss ' + fmt(L));
    }
    setText($('story-caption'), caption);
  }

  function updateStoryScroll() {
    var vh = window.innerHeight, trig = vh * 0.5, s = 0;
    for (var i = 0; i < story.steps.length; i++) {
      var r = story.steps[i].getBoundingClientRect();
      if (r.top <= trig) s = i + clamp((trig - r.top) / r.height, 0, 0.999);
    }
    // each card's bottom bar shows how far its section has played
    story.steps.forEach(function (el, k) {
      var bar = el._bar || (el._bar = el.querySelector('.progress span'));
      if (bar) bar.style.transform = 'scaleX(' + clamp(s - k, 0, 1).toFixed(3) + ')';
    });
    // The hand-off happens while the first card rises through the bottom third of the screen,
    // so the title-screen visual is gone before the card settles.
    var top0 = story.steps[0].getBoundingClientRect().top;
    var mixNow = clamp((vh - top0) / (0.35 * vh), 0, 1);
    if (s !== story.s || mixNow !== story.mix) {
      story.s = s; story.mix = mixNow;
      if (reduceMotion) { story.sv = s; story.mixV = mixNow; }
      story.dirty = true;
      requestFrame();
    }
    var cue = document.querySelector('.scroll-cue');
    if (cue) cue.classList.toggle('is-hidden', window.scrollY > vh * 0.08);
    var legendEl = $('story-legend');
    if (legendEl && Math.floor(s) === 0) legendEl.setAttribute('data-show', '0');
    var idx = Math.floor(s);
    if (idx !== story.i) {
      story.i = idx;
      story.steps.forEach(function (el, k) { el.classList.toggle('is-active', k === idx); });
      $('story-canvas').setAttribute('aria-label', STORY_ARIA[idx] || '');
      var legend = $('story-legend');
      if (legend) legend.setAttribute('data-show', idx >= 4 ? String(idx === 7 ? 3 : idx - 3) : '0');
    }
  }

  var STORY_ARIA = [
    'Top-down contour map of the loss: a long elliptical valley with the minimum at the center and the start point at the left.',
    'A highlighted contour ring grows from the minimum out to the start point; every point on the final ring has loss 16.4.',
    'The map tilts and rises into a 3D bowl-shaped valley; height is loss.',
    'A dashed arrow at the start shows the negative gradient, pointing mostly across the valley.',
    'Gradient Descent drops into the valley and then creeps along its floor. Scrolling moves it forward or back.',
    'Momentum overshoots the valley floor and swings back; its update arrow can point away from the negative gradient.',
    'Adam starts with a 45-degree diagonal step and follows a different path from Momentum.',
    'All three paths from the same start race to the minimum while the 3D bowl turns as you scroll.'
  ];

  /* ==================================================================
     8. Scroll, animation loop, init
     ================================================================== */
  var rafId = 0, scrollQueued = false;
  function requestFrame() { if (!rafId) rafId = requestAnimationFrame(tick); }

  function tick(now) {
    rafId = 0;
    if (window.scrollY !== lastScrollY) onScroll();      // belt and braces: catch scrolls without events
    if (sim.playing) {
      if (!sim.lastT) sim.lastT = now;
      sim.acc += (now - sim.lastT) / 1000 * settings.speed;
      sim.lastT = now;
      var n = Math.floor(sim.acc);
      if (n > 0) { sim.acc -= n; n = Math.min(n, 4); for (var i = 0; i < n; i++) stepAll(); }
      if (allDone()) pause(sim.step >= MAX_STEPS ? 'Stopped at the step limit.' : 'All runs finished.');
      labDirty = true;
    }
    if (camAnim) stepCamAnim(now);
    if (sim.tween) labDirty = true;
    if (labDirty && vis.lab) renderLab(now);
    if (!vis.lab) sim.tween = null;
    var sAnim = advanceStory(now);
    var introAnim = vis.story && story.mixV < 1 && !reduceMotion;      // the title-screen loop
    if (vis.story && (story.dirty || sAnim || introAnim)) renderStory(now);
    if (sim.playing || sim.tween || camAnim || sAnim || introAnim) requestFrame();
  }

  var lastScrollY = -1;
  function onScroll() {
    scrollQueued = false;
    lastScrollY = window.scrollY;
    updateStoryScroll();
    checkPendingPlay();
  }

  function observeVisibility() {
    if (!('IntersectionObserver' in window)) return;
    var map = [['story', $('story')], ['lab', $('lab-panel')]];
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        for (var k = 0; k < map.length; k++) if (map[k][1] === en.target) vis[map[k][0]] = en.isIntersecting;
      });
      labDirty = true; story.dirty = true; requestFrame();
    }, { rootMargin: '80px' });
    map.forEach(function (m) { if (m[1]) io.observe(m[1]); });
    // Steps crossing the viewport also re-run the scroll logic.
    var io2 = new IntersectionObserver(function () { onScroll(); }, { threshold: [0, 0.25, 0.5, 0.75, 1] });
    Array.prototype.forEach.call(document.querySelectorAll('.step'), function (el) { io2.observe(el); });
  }

  function readColors() {
    var cs = getComputedStyle(document.documentElement);
    KINDS.forEach(function (k) { var v = cs.getPropertyValue('--c-' + k).trim(); if (v) COLORS[k] = v; });
  }

  function init() {
    readColors();
    setupStory();
    setupLabViews();
    bindControls();
    syncControls();
    resetRuns();
    updatePlayButton();
    activateLabStep(0);
    observeVisibility();
    window.addEventListener('scroll', function () {
      if (pendingPlay) checkPendingPlay();
      if (!scrollQueued) { scrollQueued = true; requestAnimationFrame(onScroll); }
    }, { passive: true });
    window.addEventListener('resize', onScroll);
    window.addEventListener('resize', updateMoreHints);
    Array.prototype.forEach.call(document.querySelectorAll('.g-col'), function (c) {
      c.addEventListener('scroll', updateMoreHints, { passive: true });
    });
    onScroll();
    // Deep links: #experiment-1 … #experiment-3 open that experiment.
    function fromHash() {
      var m = /^#experiment-([123])$/.exec(location.hash);
      if (m) goLabStep(+m[1], true);
    }
    fromHash();
    window.addEventListener('hashchange', fromHash);
    requestFrame();
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
