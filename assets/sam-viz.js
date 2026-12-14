/* Two small animations on the course page, drawn from the term project's 500 m cells (sam-cells.js).
   1. Land surface temperature, then the Getis-Ord Gi* hot and cold spots sweeping in.
   2. The idea behind GWR: a neighbourhood of 56 cells moves over the map and a weighted NDVI-LST line is refitted.
   They pause when off screen; with "reduce motion" each draws one still picture. */
(function () {
  'use strict';
  var D = window.SAM_CELLS;
  if (!D) { return; }

  var cells = [];
  for (var i = 0; i < D.v.length; i += 5) {
    cells.push({ x: D.v[i], y: D.v[i + 1], t: D.v[i + 2] / 100, n: D.v[i + 3] / 1000, g: D.v[i + 4] });
  }
  var temps = cells.map(function (c) { return c.t; }).sort(function (a, b) { return a - b; });
  var T0 = temps[Math.floor(temps.length * 0.02)], T1 = temps[Math.floor(temps.length * 0.98)];
  var TMIN = temps[0], TMAX = temps[temps.length - 1];
  var hot = cells.filter(function (c) { return c.g >= 2; }).length;
  var cold = cells.filter(function (c) { return c.g <= -2; }).length;
  var reduce = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;

  var LST = ['#2c7bb6', '#abd9e9', '#ffffbf', '#fdae61', '#d7191c'];
  var GREEN = ['#8c6d46', '#cdbb8a', '#a6d96a', '#35a853', '#0b6e3a'];
  var GI = { '-3': '#2166ac', '-2': '#67a9cf', '-1': '#9fc3dd', '0': '#2b3a57', '1': '#f4c4ae', '2': '#ef8a62', '3': '#c32f3b' };

  function hex(h) { return [1, 3, 5].map(function (k) { return parseInt(h.substr(k, 2), 16); }); }
  function ramp(stops) {
    var rgb = stops.map(hex);
    return function (u) {
      u = Math.max(0, Math.min(1, u)) * (rgb.length - 1);
      var k = Math.min(rgb.length - 2, Math.floor(u)), f = u - k;
      return 'rgb(' + [0, 1, 2].map(function (j) { return Math.round(rgb[k][j] + (rgb[k + 1][j] - rgb[k][j]) * f); }).join(',') + ')';
    };
  }
  var lstColour = ramp(LST), greenColour = ramp(GREEN);
  cells.forEach(function (c) { c.lst = lstColour((c.t - T0) / (T1 - T0)); c.green = greenColour((c.n - 0.1) / 0.5); });

  function fit(canvas) {
    var r = canvas.getBoundingClientRect(), dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.max(1, Math.round(r.width * dpr));
    canvas.height = Math.max(1, Math.round(r.height * dpr));
    var ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx: ctx, w: r.width, h: r.height };
  }

  function mapFrame(x, y, w, h) {
    var s = Math.min(w / D.w, h / D.h);
    return { s: s, x: x + (w - s * D.w) / 2, y: y + (h - s * D.h) / 2 };
  }
  function px(m, c) { return m.x + c.x * m.s; }
  function py(m, c) { return m.y + (D.h - 1 - c.y) * m.s; }

  /* ---------- 1. temperature to hot and cold spots ---------- */
  function hotSpots(canvas, tag) {
    var v;
    function draw(t) {
      var ctx = v.ctx, m = mapFrame(14, 14, v.w - 28, v.h - 44), cycle = t % 10, sweep, size = m.s * 0.92;
      // 0-2.5 s temperature, 2.5-5 s sweep to Gi*, 5-9 s hold, 9-10 s sweep back
      if (cycle < 2.5) { sweep = 0; } else if (cycle < 5) { sweep = (cycle - 2.5) / 2.5; } else if (cycle < 9) { sweep = 1; } else { sweep = 1 - (cycle - 9); }
      var edge = m.x + sweep * D.w * m.s;
      ctx.clearRect(0, 0, v.w, v.h);
      cells.forEach(function (c) {
        var x = px(m, c);
        ctx.fillStyle = x < edge ? GI[c.g] : c.lst;
        ctx.fillRect(x, py(m, c), size, size);
      });
      if (sweep > 0 && sweep < 1) {
        ctx.strokeStyle = 'rgba(103,232,249,.9)'; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(edge, m.y - 4); ctx.lineTo(edge, m.y + D.h * m.s + 4); ctx.stroke();
      }
      // legend for whichever picture is mostly showing
      var gi = sweep > 0.5, keys = gi ? [['#c32f3b', 'hot'], ['#2b3a57', 'not significant'], ['#2166ac', 'cold']]
        : [['#2c7bb6', Math.round(T0) + ' °C'], ['#ffffbf', Math.round((T0 + T1) / 2) + ' °C'], ['#d7191c', Math.round(T1) + ' °C']];
      var lx = 16;
      ctx.font = '11px ui-monospace, Consolas, monospace'; ctx.textBaseline = 'middle';
      keys.forEach(function (k) {
        ctx.fillStyle = k[0]; ctx.fillRect(lx, v.h - 20, 10, 10);
        ctx.fillStyle = '#8fa3c2'; ctx.fillText(k[1], lx + 15, v.h - 15);
        lx += 30 + ctx.measureText(k[1]).width;
      });
      var label = gi ? 'Gi*: ' + hot + ' hot · ' + cold + ' cold' : 'LST · May–June 2026';
      if (tag.textContent !== label) { tag.textContent = label; }
    }
    return { canvas: canvas, resize: function () { v = fit(canvas); }, draw: draw, still: 7 };
  }

  /* ---------- 2. a moving neighbourhood with its own regression line ---------- */
  function localFit(canvas, tag) {
    var v, back, layout;
    var K = 56;
    function panels() {
      var stacked = v.w < 420;
      return stacked
        ? { map: mapFrame(10, 8, v.w - 20, v.h * 0.55), plot: { x: 40, y: v.h * 0.6, w: v.w - 56, h: v.h * 0.4 - 34 } }
        : { map: mapFrame(10, 12, v.w * 0.5 - 16, v.h - 24), plot: { x: v.w * 0.5 + 36, y: 26, w: v.w * 0.5 - 52, h: v.h - 72 } };
    }
    function sx(p, n) { return p.x + Math.max(0, Math.min(1, (n - 0.05) / 0.65)) * p.w; }
    function sy(p, t) { return p.y + p.h - (t - TMIN) / (TMAX - TMIN) * p.h; }
    function background() {
      // the whole map and every cell in the scatter, faint, drawn once
      back = document.createElement('canvas'); back.width = canvas.width; back.height = canvas.height;
      var ctx = back.getContext('2d'), dpr = canvas.width / v.w;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      var m = layout.map, p = layout.plot, size = m.s * 0.92;
      ctx.globalAlpha = 0.55;
      cells.forEach(function (c) { ctx.fillStyle = c.green; ctx.fillRect(px(m, c), py(m, c), size, size); });
      ctx.globalAlpha = 0.12; ctx.fillStyle = '#8fa3c2';
      cells.forEach(function (c) { ctx.fillRect(sx(p, c.n) - 1, sy(p, c.t) - 1, 2, 2); });
      ctx.globalAlpha = 1;
      ctx.strokeStyle = 'rgba(143,163,194,.45)'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(p.x, p.y + p.h); ctx.lineTo(p.x + p.w, p.y + p.h); ctx.stroke();
      ctx.fillStyle = '#8fa3c2'; ctx.font = '10.5px ui-monospace, Consolas, monospace';
      ctx.textAlign = 'center'; ctx.fillText('NDVI', p.x + p.w / 2, p.y + p.h + 26);
      ctx.fillText('0.05', p.x, p.y + p.h + 14); ctx.fillText('0.70', p.x + p.w, p.y + p.h + 14);
      ctx.textAlign = 'right'; ctx.fillText(Math.round(TMAX) + '°', p.x - 6, p.y + 8); ctx.fillText(Math.round(TMIN) + '°', p.x - 6, p.y + p.h);
    }
    function draw(t) {
      var ctx = v.ctx, m = layout.map, p = layout.plot;
      var cx = D.w * (0.5 + 0.30 * Math.sin(t * 0.27)), cy = D.h * (0.46 + 0.33 * Math.sin(t * 0.19 + 1.3));
      var near = cells.map(function (c) { var dx = c.x - cx, dy = c.y - cy; return [dx * dx + dy * dy, c]; })
        .sort(function (a, b) { return a[0] - b[0]; }).slice(0, K);
      var h2 = near[K - 1][0] || 1, sw = 0, mn = 0, mt = 0;
      near.forEach(function (d) { d[2] = Math.pow(1 - Math.min(1, d[0] / (h2 * 1.0001)), 2); sw += d[2]; mn += d[2] * d[1].n; mt += d[2] * d[1].t; });
      mn /= sw; mt /= sw;
      var num = 0, den = 0, lo = 1, hi = 0;
      near.forEach(function (d) { num += d[2] * (d[1].n - mn) * (d[1].t - mt); den += d[2] * (d[1].n - mn) * (d[1].n - mn); lo = Math.min(lo, d[1].n); hi = Math.max(hi, d[1].n); });
      var slope = den > 0 ? num / den : 0;

      ctx.clearRect(0, 0, v.w, v.h);
      ctx.drawImage(back, 0, 0, v.w, v.h);
      var size = m.s * 0.92;
      near.forEach(function (d) { ctx.fillStyle = d[1].green; ctx.fillRect(px(m, d[1]), py(m, d[1]), size, size); });
      ctx.strokeStyle = '#67e8f9'; ctx.lineWidth = 2; ctx.beginPath();
      ctx.arc(m.x + (cx + 0.5) * m.s, m.y + (D.h - 0.5 - cy) * m.s, Math.sqrt(h2) * m.s + 2, 0, 2 * Math.PI); ctx.stroke();
      near.forEach(function (d) {
        ctx.fillStyle = 'rgba(103,232,249,' + (0.25 + 0.75 * d[2]).toFixed(2) + ')';
        ctx.beginPath(); ctx.arc(sx(p, d[1].n), sy(p, d[1].t), 2.6, 0, 2 * Math.PI); ctx.fill();
      });
      ctx.strokeStyle = '#fbbf24'; ctx.lineWidth = 2.5; ctx.beginPath();
      ctx.moveTo(sx(p, lo), sy(p, mt + slope * (lo - mn))); ctx.lineTo(sx(p, hi), sy(p, mt + slope * (hi - mn))); ctx.stroke();
      var label = (slope < 0 ? '−' : '+') + Math.abs(slope * 0.1).toFixed(1) + ' °C per +0.1 NDVI';
      if (tag.textContent !== label) { tag.textContent = label; }
    }
    return { canvas: canvas, resize: function () { v = fit(canvas); layout = panels(); background(); }, draw: draw, still: 4 };
  }

  var P = window.SAM_PROJECT;                         // sam-project.js: yearly spots and the 18 composites
  function setTag(tag, label) { if (tag && tag.textContent !== label) { tag.textContent = label; } }
  var MONO = 'ui-monospace, Consolas, monospace';

  /* ---------- 3. hot and cold spots year by year, then the ones that persist ---------- */
  function yearBySpot(canvas, tag) {
    var v, years = P.years, STEP = 1.2, HOLD = 4;
    var list = P.cells.map(function (c) {
      var s = c[2], present = s.length - (s.split('0').length - 1);
      return { x: c[0], y: c[1], s: s, hot: (s.split('2').length - 1) / present >= 0.75, cold: (s.split('3').length - 1) / present >= 0.75 };
    });
    var counts = years.map(function (_, i) {
      return [list.filter(function (c) { return c.s.charAt(i) === '2'; }).length, list.filter(function (c) { return c.s.charAt(i) === '3'; }).length];
    });
    var keptHot = list.filter(function (c) { return c.hot; }).length, keptCold = list.filter(function (c) { return c.cold; }).length;
    function draw(t) {
      var ctx = v.ctx, cycle = t % (years.length * STEP + HOLD), end = cycle >= years.length * STEP;
      var k = end ? years.length - 1 : Math.floor(cycle / STEP);
      var s = Math.min((v.w - 28) / P.w, (v.h - 62) / P.h), mx = (v.w - s * P.w) / 2, my = 10 + (v.h - 62 - s * P.h) / 2;
      ctx.clearRect(0, 0, v.w, v.h);
      list.forEach(function (c) {
        var code = c.s.charAt(k), colour;
        if (end) { colour = c.hot ? '#ff5964' : c.cold ? '#3b9bff' : '#22304c'; }
        else if (code === '0') { return; }
        else { colour = code === '2' ? '#c32f3b' : code === '3' ? '#2166ac' : '#2b3a57'; }
        ctx.fillStyle = colour;
        ctx.fillRect(mx + c.x * s, my + (P.h - 1 - c.y) * s, s * 0.92, s * 0.92);
      });
      var left = 18, width = v.w - 36, step = width / (years.length - 1), y = v.h - 30;
      ctx.strokeStyle = 'rgba(143,163,194,.4)'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(left + width, y); ctx.stroke();
      ctx.font = '10px ' + MONO; ctx.textAlign = 'center'; ctx.textBaseline = 'alphabetic';
      years.forEach(function (yr, i) {
        var on = end || i === k;
        ctx.fillStyle = on ? '#67e8f9' : '#3b4a6b';
        ctx.beginPath(); ctx.arc(left + i * step, y, on && !end ? 5 : 3.5, 0, 2 * Math.PI); ctx.fill();
        ctx.fillStyle = on && !end ? '#e6f7ff' : '#8fa3c2';
        ctx.fillText("’" + String(yr).slice(2), left + i * step, y + 18);
      });
      ctx.textAlign = 'left';
      setTag(tag, end ? '≥75% of years: ' + keptHot + ' hot · ' + keptCold + ' cold'
        : 'May–June ' + years[k] + ': ' + counts[k][0] + ' hot · ' + counts[k][1] + ' cold');
    }
    return { canvas: canvas, resize: function () { v = fit(canvas); }, draw: draw, still: years.length * STEP + 1 };
  }

  /* ---------- 4. the 18 composites: built-up minus cropland, and the effect of vegetation ---------- */
  function composites(canvas, tag) {
    var v, C = P.composites, STEP = 0.6, HOLD = 4.5;
    var SHORT = { winter: 'Win', spring: 'Spr', 'pre-monsoon': 'PreM', monsoon: 'Mon', 'post-monsoon': 'PostM' };
    var top = Math.max.apply(null, C.map(function (c) { return c.hi; })), bottom = Math.min.apply(null, C.map(function (c) { return c.lo; }));
    var worst = Math.min.apply(null, C.map(function (c) { return c.v; }));
    var cooler = C.filter(function (c) { return c.hi < 0; }).length, warmer = C.filter(function (c) { return c.lo > 0; }).length;
    function colourOf(c) { return c.hi < 0 ? '#67a9cf' : c.lo > 0 ? '#ef8a62' : '#9aa8bf'; }
    function draw(t) {
      var ctx = v.ctx, cycle = t % (C.length * STEP + HOLD), end = cycle >= C.length * STEP;
      var k = end ? C.length - 1 : Math.floor(cycle / STEP), grow = end ? 1 : Math.min(1, (cycle / STEP - k) * 1.8);
      var left = 34, width = v.w - left - 8, slot = width / C.length, bar = Math.max(4, slot * 0.62);
      var y1 = 26, h1 = (v.h - 92) * 0.66, y2 = y1 + h1 + 24, h2 = (v.h - 92) * 0.34;
      function yd(d) { return y1 + (top - d) / (top - bottom) * h1; }
      function yv(e) { return y2 + e / worst * h2; }
      ctx.clearRect(0, 0, v.w, v.h);
      ctx.font = '10px ' + MONO; ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
      ctx.fillStyle = '#8fa3c2';
      ctx.fillText('built-up minus cropland, °C', left, y1 - 14);
      ctx.fillText('NDVI effect, °C per +0.1', left, y2 - 10);
      ctx.strokeStyle = 'rgba(143,163,194,.5)'; ctx.lineWidth = 1;
      [yd(0), y2].forEach(function (y) { ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(left + width, y); ctx.stroke(); });
      ctx.textAlign = 'right';
      [Math.ceil(bottom), 0, Math.floor(top)].forEach(function (d) { ctx.fillText((d > 0 ? '+' : '') + d, left - 5, yd(d)); });
      [0, Math.ceil(worst)].forEach(function (e) { ctx.fillText(String(e), left - 5, yv(e)); });
      C.forEach(function (c, i) {
        if (i > k) { return; }
        var x = left + i * slot + slot / 2, g = i === k && !end ? grow : 1;
        ctx.globalAlpha = end || i === k ? 1 : 0.7;
        ctx.fillStyle = colourOf(c);
        ctx.fillRect(x - bar / 2, Math.min(yd(0), yd(c.d * g)), bar, Math.abs(yd(c.d * g) - yd(0)));
        ctx.strokeStyle = '#e6edf7'; ctx.lineWidth = 1;
        if (g === 1) { ctx.beginPath(); ctx.moveTo(x, yd(c.lo)); ctx.lineTo(x, yd(c.hi)); ctx.stroke(); }
        ctx.strokeStyle = 'rgba(53,168,83,.5)'; ctx.beginPath(); ctx.moveTo(x, y2); ctx.lineTo(x, yv(c.v * g)); ctx.stroke();
        ctx.fillStyle = '#4ade80'; ctx.beginPath(); ctx.arc(x, yv(c.v * g), Math.min(4, bar / 2), 0, 2 * Math.PI); ctx.fill();
        ctx.globalAlpha = 1;
        ctx.save(); ctx.translate(x, v.h - 4); ctx.rotate(-Math.PI / 2);
        ctx.fillStyle = i === k && !end ? '#e6f7ff' : '#8fa3c2'; ctx.textAlign = 'left'; ctx.font = '9px ' + MONO;
        ctx.fillText(SHORT[c.s] + ' ' + String(c.y).slice(2), 0, 0); ctx.restore();
      });
      var c = C[k];
      setTag(tag, end ? 'cooler ' + cooler + ' · warmer ' + warmer + ' · neither ' + (C.length - cooler - warmer)
        : c.y + ' ' + c.s + ': ' + (c.d > 0 ? '+' : '−') + Math.abs(c.d).toFixed(1) + ' °C');
    }
    return { canvas: canvas, resize: function () { v = fit(canvas); }, draw: draw, still: C.length * STEP + 1 };
  }

  /* ---------- run ---------- */
  var scenes = [];
  var a = document.getElementById('gi-map'), b = document.getElementById('gwr-map');
  var c = document.getElementById('years-map'), d = document.getElementById('season-chart');
  if (a) { scenes.push(hotSpots(a, document.getElementById('gi-tag'))); }
  if (b) { scenes.push(localFit(b, document.getElementById('gwr-tag'))); }
  if (c && P) { scenes.push(yearBySpot(c, document.getElementById('years-tag'))); }
  if (d && P) { scenes.push(composites(d, document.getElementById('season-tag'))); }

  scenes.forEach(function (s) {
    s.resize();
    s.draw(s.still);
    s.visible = !('IntersectionObserver' in window);
    s.clock = 0;
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(function (es) { s.visible = es[0].isIntersecting; }).observe(s.canvas);
    }
  });

  var timer;
  window.addEventListener('resize', function () {
    clearTimeout(timer);
    timer = setTimeout(function () { scenes.forEach(function (s) { s.resize(); s.draw(reduce ? s.still : s.clock); }); }, 150);
  });

  if (reduce) { return; }
  var last = 0;
  requestAnimationFrame(function frame(now) {
    var dt = now - last;
    if (dt >= 33) {                                   // about 30 frames a second is plenty
      last = now;
      scenes.forEach(function (s) { if (s.visible) { s.clock += Math.min(dt, 100) / 1000; s.draw(s.clock); } });
    }
    requestAnimationFrame(frame);
  });
}());
