/* Living field. One clock, one canvas, no stacked loops across Streamlit reruns.
   Tune intensity here. */
var PULSE_CONFIG = {
  glow: 0.22,
  particles: 28,
  grain: 0.05,
  ecgOpacity: 0.07
};

(function () {
  var doc, win;
  try { doc = window.parent.document; win = window.parent; }
  catch (e) { return; }

  var reduce = win.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var coarse = win.matchMedia("(pointer: coarse)").matches;

  function readRisk() {
    var node = doc.getElementById("pulse-risk");
    var hue = node ? parseFloat(node.dataset.hue) : 82;
    var bpm = node ? parseFloat(node.dataset.bpm || "72") : 72;
    if (!isFinite(hue)) hue = 82;
    if (!isFinite(bpm)) bpm = 72;
    return { hue: hue, bpm: bpm };
  }

  if (win.__pulseWatch) win.__pulseWatch.disconnect();
  var watchQueued = false;
  win.__pulseWatch = new MutationObserver(function () {
    if (watchQueued) return;
    watchQueued = true;
    win.requestAnimationFrame(function () {
      watchQueued = false;
      if (win.__pulse) win.__pulse.sync();
    });
  });
  win.__pulseWatch.observe(doc.body, { childList: true, subtree: true, attributes: true, attributeFilter: ["data-hue"] });

  if (win.__pulse && win.__pulse.version === 5) {
    win.__pulse.sync();
    return;
  }
  if (win.__pulse && win.__pulse.stop) win.__pulse.stop();

  var state = readRisk();
  var bpm = state.bpm;
  var hue = state.hue;
  var running = !doc.hidden && !reduce;
  var tier = coarse ? 1 : 2;
  var canvas = doc.getElementById("pulse-field");
  if (!canvas) {
    canvas = doc.createElement("canvas");
    canvas.id = "pulse-field";
    canvas.setAttribute("aria-hidden", "true");
    canvas.style.cssText = "position:fixed;inset:0;width:100%;height:100%;z-index:0;pointer-events:none;";
    var host = doc.querySelector(".stApp") || doc.body;
    host.prepend(canvas);
  }
  var ctx = canvas.getContext("2d", { alpha: true });
  var w = 0, h = 0, dpr = 1;
  var spots = [];
  var frames = 0, fpsMark = performance.now(), fps = 60;
  var raf = 0;

  function resize() {
    dpr = Math.min(win.devicePixelRatio || 1, tier > 1 ? 1.5 : 1);
    w = win.innerWidth;
    h = win.innerHeight;
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
    canvas.style.width = w + "px";
    canvas.style.height = h + "px";
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function accent() {
    if (hue < 20) return [251, 101, 119];
    if (hue < 55) return [251, 191, 36];
    return [200, 245, 96];
  }

  function seed() {
    var n = tier === 0 ? 0 : (tier === 1 ? Math.floor(PULSE_CONFIG.particles * 0.4) : PULSE_CONFIG.particles);
    spots = [];
    for (var i = 0; i < n; i++) {
      spots.push({
        x: Math.random() * w,
        y: Math.random() * h,
        r: 1.2 + Math.random() * 2.2,
        vx: -0.15 + Math.random() * 0.3,
        vy: -0.25 - Math.random() * 0.35,
        p: Math.random()
      });
    }
  }

  function beatAmount(now) {
    var period = 60000 / bpm;
    var phase = (now % period) / period;
    var lub = Math.exp(-Math.pow((phase - 0.04) * 16, 2));
    var dub = 0.62 * Math.exp(-Math.pow((phase - 0.2) * 20, 2));
    return { phase: phase, amp: lub + dub };
  }

  function onHome() {
    return !!doc.querySelector(".noir-hero");
  }

  function paintStill() {
    if (!w) resize();
    var rgb = accent();
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#07080a";
    ctx.fillRect(0, 0, w, h);
    var placed = [[0.22, 0.3, 86], [0.74, 0.24, 98], [0.62, 0.68, 78], [0.16, 0.76, 72]];
    for (var i = 0; i < placed.length; i++) {
      var bx = w * placed[i][0];
      var by = h * placed[i][1];
      var rad = placed[i][2];
      var g = ctx.createRadialGradient(bx, by, 0, bx, by, rad);
      var alpha = i % 2 === 0 ? 0.16 : 0.11;
      g.addColorStop(0, "rgba(" + rgb[0] + "," + rgb[1] + "," + rgb[2] + "," + alpha + ")");
      g.addColorStop(1, "rgba(" + rgb[0] + "," + rgb[1] + "," + rgb[2] + ",0)");
      ctx.fillStyle = g;
      ctx.fillRect(bx - rad, by - rad, rad * 2, rad * 2);
    }
    doc.documentElement.style.setProperty("--beat", "0");
    doc.documentElement.style.setProperty("--bpm", String(Math.round(bpm)));
    doc.documentElement.style.setProperty("--risk-hue", String(hue));
  }

  function draw(now) {
    var beat = beatAmount(now);
    var rgb = accent();
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#07080a";
    ctx.fillRect(0, 0, w, h);

    var blobs = tier === 0 ? 6 : 14;
    for (var i = 0; i < blobs; i++) {
      var ang = now * 0.00008 + i;
      var bx = w * (0.2 + 0.6 * (0.5 + 0.5 * Math.sin(ang * 1.3 + i)));
      var by = h * (0.15 + 0.7 * (0.5 + 0.5 * Math.cos(ang * 0.9 + i * 0.7)));
      var rad = (90 + 40 * Math.sin(ang)) * (1 + beat.amp * 0.08);
      var g = ctx.createRadialGradient(bx, by, 0, bx, by, rad);
      var alpha = PULSE_CONFIG.glow * (0.45 + beat.amp * 0.55) * (i % 3 === 0 ? 1 : 0.55);
      g.addColorStop(0, "rgba(" + rgb[0] + "," + rgb[1] + "," + rgb[2] + "," + alpha + ")");
      g.addColorStop(1, "rgba(" + rgb[0] + "," + rgb[1] + "," + rgb[2] + ",0)");
      ctx.fillStyle = g;
      ctx.fillRect(bx - rad, by - rad, rad * 2, rad * 2);
    }

    if (tier > 0) {
      var baseY = h * 0.72;
      var head = beat.phase * w;
      ctx.beginPath();
      ctx.lineWidth = 1.25;
      for (var x = 0; x <= w; x += 4) {
        var u = (x / w + now * 0.00004) % 1;
        var spike = Math.exp(-Math.pow(((u - 0.5) * 18), 2)) * 28;
        var y = baseY + Math.sin(u * Math.PI * 8) * 3 - spike;
        if (x === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = "rgba(" + rgb[0] + "," + rgb[1] + "," + rgb[2] + "," + PULSE_CONFIG.ecgOpacity + ")";
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(head, baseY - 28 * Math.exp(-Math.pow(((beat.phase - 0.5) * 18), 2)), 3.2, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(200,245,96," + (0.35 + beat.amp * 0.65) + ")";
      ctx.fill();
    }

    var cell = accent();
    for (var p = 0; p < spots.length; p++) {
      var s = spots[p];
      s.x += s.vx;
      s.y += s.vy;
      s.vx *= 0.98;
      s.vy = s.vy * 0.98 - 0.01;
      if (s.y < -8) s.y = h + 8;
      if (s.x < -8) s.x = w + 8;
      if (s.x > w + 8) s.x = -8;
      ctx.beginPath();
      ctx.ellipse(s.x, s.y, s.r * 1.4, s.r, 0.4, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(" + cell[0] + "," + cell[1] + "," + cell[2] + ",0.45)";
      ctx.fill();
    }

    doc.documentElement.style.setProperty("--beat", beat.amp.toFixed(3));
    doc.documentElement.style.setProperty("--bpm", String(Math.round(bpm)));
    doc.documentElement.style.setProperty("--risk-hue", String(hue));
  }

  function loop(now) {
    if (!running || !onHome()) {
      running = false;
      paintStill();
      return;
    }
    frames++;
    if (now - fpsMark > 1000) {
      fps = frames;
      frames = 0;
      fpsMark = now;
      if (fps && fps < 42 && tier > 0) {
        tier -= 1;
        seed();
      }
    }
    draw(now);
    raf = win.requestAnimationFrame(loop);
  }

  function start() {
    if (reduce) {
      doc.documentElement.style.setProperty("--beat", "0");
      doc.documentElement.style.setProperty("--bpm", String(Math.round(bpm)));
      return;
    }
    doc.documentElement.classList.add("pulse-live");
    resize();
    seed();
    win.__pulse.sync();
  }

  win.addEventListener("resize", function () {
    resize();
    if (!onHome()) paintStill();
  });
  doc.addEventListener("visibilitychange", function () {
    if (doc.hidden || reduce || !onHome()) {
      running = false;
      if (raf) win.cancelAnimationFrame(raf);
      if (!doc.hidden) paintStill();
      return;
    }
    running = true;
    raf = win.requestAnimationFrame(loop);
  });

  if (!reduce && !sessionStorage.getItem("pulse-intro")) {
    sessionStorage.setItem("pulse-intro", "1");
    var veil = doc.createElement("div");
    veil.id = "pulse-intro";
    veil.setAttribute("role", "presentation");
    veil.innerHTML = '<svg viewBox="0 0 240 40" aria-hidden="true"><path d="M0 20 H70 L82 20 L90 6 L100 34 L108 20 H240"/></svg>';
    doc.body.appendChild(veil);
    var kill = function () { if (veil.parentNode) veil.parentNode.removeChild(veil); };
    veil.addEventListener("click", kill);
    win.setTimeout(kill, 1200);
  }

  win.__pulse = {
    version: 5,
    stop: function () {
      running = false;
      if (raf) win.cancelAnimationFrame(raf);
    },
    sync: function () {
      var next = readRisk();
      hue = next.hue;
      bpm = next.bpm;
      if (reduce) {
        paintStill();
        return;
      }
      if (onHome() && !doc.hidden) {
        if (!running) {
          running = true;
          raf = win.requestAnimationFrame(loop);
        }
        return;
      }
      running = false;
      if (raf) win.cancelAnimationFrame(raf);
      raf = 0;
      paintStill();
    }
  };
  start();
})();
