// Visuals for the check-in results page, matching the PDF (app/agents/report_visuals.py).
// SVG built with createElementNS and textContent only: no innerHTML, no external libraries.
(() => {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  const s = (tag, attrs = {}, text) => {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (text != null) n.textContent = text;
    return n;
  };
  const reduceMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // Soft hills under a morning sky. Same shapes as the PDF banner.
  function hills(w, h, idPrefix) {
    const g = s("g");
    const sky = s("linearGradient", { id: `${idPrefix}sky`, x1: 0, y1: 1, x2: 0, y2: 0 });
    sky.append(s("stop", { offset: "0", class: "sky-low" }), s("stop", { offset: "1", class: "sky-high" }));
    const defs = s("defs");
    defs.append(sky);
    g.append(defs, s("rect", { width: w, height: h, fill: `url(#${idPrefix}sky)` }));
    const sx = w * 0.74, sy = h * 0.66;
    [[0.30, 0.10], [0.22, 0.16], [0.15, 0.28]].forEach(([r, o]) =>
      g.append(s("circle", { cx: sx, cy: h - sy, r: h * r, class: "sun-glow", "fill-opacity": o })));
    g.append(s("circle", { cx: sx, cy: h - sy, r: h * 0.085, class: "sun" }));
    [[0.44, "hill1", 0], [0.32, "hill2", 1.3], [0.18, "hill3", 2.6]].forEach(([base, cls, ph]) => {
      let d = `M0 ${h}`;
      for (let j = 0; j <= 40; j++) {
        const x = (w * j) / 40;
        const y = h * base + h * 0.07 * Math.sin((j / 40) * 2 * Math.PI * 1.6 + ph) + h * 0.035 * Math.sin((j / 40) * 2 * Math.PI * 3.7 + ph * 2);
        d += ` L${x.toFixed(1)} ${(h - y).toFixed(1)}`;
      }
      g.append(s("path", { d: `${d} L${w} ${h} Z`, class: cls }));
    });
    return g;
  }

  function hero() {
    const svg = s("svg", { viewBox: "0 0 800 200", preserveAspectRatio: "xMidYMid slice", "aria-hidden": "true", class: "hero-art" });
    svg.append(hills(800, 200, "hero"));
    return svg;
  }

  // Segmented half-circle with the score in the middle.
  function gauge(g) {
    const svg = s("svg", { viewBox: "0 0 200 128", role: "img",
      "aria-label": g.complete ? `${g.name}: ${g.score} of ${g.max}, ${g.band}` : `${g.name}: short screen, ${g.band}` });
    const cx = 100, cy = 104, r1 = 84, r2 = 64, segs = 12;
    const filled = g.complete ? Math.round((segs * g.score) / g.max) : 0;
    for (let i = 0; i < segs; i++) {
      const a0 = Math.PI - (i * Math.PI) / segs - 0.025, a1 = Math.PI - ((i + 1) * Math.PI) / segs + 0.025;
      const p = (a, r) => `${(cx + r * Math.cos(a)).toFixed(2)} ${(cy - r * Math.sin(a)).toFixed(2)}`;
      svg.append(s("path", { d: `M${p(a0, r1)} A${r1} ${r1} 0 0 1 ${p(a1, r1)} L${p(a1, r2)} A${r2} ${r2} 0 0 0 ${p(a0, r2)} Z`,
        class: i < filled ? "seg on" : "seg", style: i < filled ? `--t:${(0.35 + (0.65 * i) / segs).toFixed(2)}` : "" }));
    }
    svg.append(s("text", { x: cx, y: cy - 14, class: "gauge-num", "text-anchor": "middle" }, g.complete ? String(g.score) : "short"),
      s("text", { x: cx, y: cy + 2, class: "gauge-of", "text-anchor": "middle" }, g.complete ? `of ${g.max}` : "screen"));
    if (g.complete && !reduceMotion()) {
      svg.querySelectorAll(".seg.on").forEach((seg, i) => seg.animate([{ opacity: 0 }, { opacity: 1 }],
        { duration: 400, delay: 200 + i * 60, fill: "backwards", easing: "ease-out" }));
    }
    return svg;
  }

  // Item x frequency dot matrix: the chosen answer is a filled dot, the rest are rings.
  const COLS = ["Not at all", "Several days", "Over half", "Nearly every day"];
  function dots(items) {
    const table = document.createElement("table");
    table.className = "dots";
    const head = table.createTHead().insertRow();
    const th0 = document.createElement("th");
    th0.scope = "col";
    th0.className = "sr";
    th0.textContent = "Experience";
    head.append(th0);
    COLS.forEach((c) => { const th = document.createElement("th"); th.scope = "col"; th.textContent = c; head.append(th); });
    const body = table.createTBody();
    items.forEach((it, i) => {
      const tr = body.insertRow();
      const td = document.createElement("th");
      td.scope = "row";
      td.textContent = `${i + 1}. ${it.label}`;
      tr.append(td);
      for (let j = 0; j < 4; j++) {
        const cell = tr.insertCell();
        if (it.value == null) { if (j === 0) { cell.colSpan = 4; cell.className = "na"; cell.textContent = "not asked"; } break; }
        const dot = document.createElement("span");
        dot.className = it.value === j ? "dot on" : "dot";
        if (it.value === j) dot.setAttribute("aria-label", COLS[j]);
        cell.append(dot);
      }
    });
    return table;
  }

  // Pressures flow into "You"; what helps flows out.
  function flow(pressures, helps) {
    const left = (pressures.length ? pressures : ["Nothing chosen"]).slice(0, 6);
    const right = (helps.length ? helps : ["Still finding them"]).slice(0, 5);
    const n = Math.max(left.length, right.length), W = 560, row = 44, H = n * row + 40, cx = W / 2, cy = 20 + (H - 20) / 2;
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img",
      "aria-label": `Pressures: ${left.join(", ")}. What helps: ${right.join(", ")}.` });
    svg.append(s("text", { x: 0, y: 12, class: "flow-head weigh" }, "PRESSURES"),
      s("text", { x: W, y: 12, class: "flow-head help", "text-anchor": "end" }, "WHAT HELPS"));
    const cw = 190;
    const ys = (k) => Array.from({ length: k }, (_, i) => (k === 1 ? cy : 40 + (i * (H - 60)) / (k - 1)));
    const ribbon = (x1, y1, x2, y2, h1, h2, cls) => {
      const mx = (x1 + x2) / 2;
      return s("path", { class: `ribbon ${cls}`, d: `M${x1} ${y1 - h1 / 2} C${mx} ${y1 - h1 / 2} ${mx} ${y2 - h2 / 2} ${x2} ${y2 - h2 / 2}
        L${x2} ${y2 + h2 / 2} C${mx} ${y2 + h2 / 2} ${mx} ${y1 + h1 / 2} ${x1} ${y1 + h1 / 2} Z` });
    };
    const node = (x, y, label, cls) => {
      const g = s("g", { class: `node ${cls}` });
      g.append(s("rect", { x, y: y - 15, width: cw, height: 30, rx: 10 }), s("text", { x: x + 14, y: y + 5 }, label));
      return g;
    };
    left.forEach((t, i) => { const y = ys(left.length)[i]; svg.append(ribbon(cw, y, cx - 22, cy, 18, 8, "weigh"), node(0, y, t, "weigh")); });
    right.forEach((t, i) => { const y = ys(right.length)[i]; svg.append(ribbon(cx + 22, cy, W - cw, y, 8, 18, "help"), node(W - cw, y, t, "help")); });
    svg.append(s("circle", { cx, cy, r: 24, class: "you" }), s("text", { x: cx, y: cy + 5, class: "you-text", "text-anchor": "middle" }, "You"));
    return svg;
  }

  // Guided breathing: in 4, hold 4, out 6. Text-only when the person prefers reduced motion.
  function breathing(root) {
    const PHASES = [["Breathe in", 4], ["Hold", 4], ["Breathe out", 6]];
    const circle = root.querySelector(".breath-circle"), label = root.querySelector(".breath-label"),
      btn = root.querySelector(".breath-btn"), count = root.querySelector(".breath-count");
    let timer = null, round = 0;
    const stop = () => {
      clearTimeout(timer); timer = null; round = 0;
      btn.textContent = "Start"; label.textContent = "Five slow breaths. About one minute.";
      circle.style.transform = "scale(0.6)"; count.textContent = "";
    };
    const run = (i) => {
      const [name, secs] = PHASES[i % 3];
      if (i % 3 === 0) round += 1;
      if (round > 5) { stop(); label.textContent = "Well done. Notice how your body feels now."; return; }
      label.textContent = name;
      count.textContent = `Breath ${round} of 5`;
      if (!reduceMotion()) {
        circle.style.transitionDuration = `${secs}s`;
        circle.style.transform = name === "Breathe in" ? "scale(1)" : name === "Breathe out" ? "scale(0.6)" : circle.style.transform;
      }
      timer = setTimeout(() => run(i + 1), secs * 1000);
    };
    btn.addEventListener("click", () => { if (timer) stop(); else { btn.textContent = "Stop"; run(0); } });
    stop();
  }

  // Phone wallpaper (1080 x 1920) with the support numbers and a QR code that dials 14416.
  async function wallpaper() {
    const W = 1080, H = 1920, cv = document.createElement("canvas");
    cv.width = W; cv.height = H;
    const c = cv.getContext("2d");
    const sky = c.createLinearGradient(0, 0, 0, H * 0.55);
    sky.addColorStop(0, "#F4D3B5"); sky.addColorStop(1, "#EEF2EC");
    c.fillStyle = sky; c.fillRect(0, 0, W, H);
    c.fillStyle = "rgba(255,240,220,0.5)"; c.beginPath(); c.arc(W * 0.72, H * 0.2, 120, 0, Math.PI * 2); c.fill();
    [[0.50, "#BCD1C2", 0], [0.58, "#9DBBA9", 1.3], [0.66, "#7FA391", 2.6]].forEach(([base, col, ph]) => {
      c.fillStyle = col; c.beginPath(); c.moveTo(0, H);
      for (let j = 0; j <= 60; j++) {
        const x = (W * j) / 60;
        c.lineTo(x, H * base - 60 * Math.sin((j / 60) * 2 * Math.PI * 1.6 + ph) - 30 * Math.sin((j / 60) * 2 * Math.PI * 3.7 + ph * 2));
      }
      c.lineTo(W, H); c.closePath(); c.fill();
    });
    c.fillStyle = "rgba(255,253,249,0.94)";
    const card = [90, H * 0.6, W - 180, 660];
    c.beginPath(); c.roundRect(...card, 48); c.fill();
    const top = H * 0.6;
    c.fillStyle = "#24313A"; c.font = "italic 64px Georgia, serif"; c.fillText("If things get hard", 150, top + 110);
    c.font = "34px system-ui, sans-serif"; c.fillStyle = "#5f6b72";
    c.fillText("Move somewhere safer. Call someone I trust.", 150, top + 170);
    const line = (label, num, y) => {
      c.fillStyle = "#5f6b72"; c.font = "32px system-ui, sans-serif"; c.fillText(label, 150, y);
      c.fillStyle = "#397E75"; c.font = "bold 80px system-ui, sans-serif"; c.fillText(num, 150, y + 82);
    };
    line("Tele-MANAS, free, 24/7", "14416", top + 260);
    line("Emergency", "112", top + 420);
    c.fillStyle = "#87939A"; c.font = "30px system-ui, sans-serif"; c.fillText("Other countries: findahelpline.com", 150, top + 580);
    const qr = new Image();
    qr.src = "/static/img/qr-telemanas.svg";
    await qr.decode();
    c.imageSmoothingEnabled = false;
    c.drawImage(qr, W - 90 - 60 - 250, top + 250, 250, 250);
    c.fillStyle = "#87939A"; c.font = "26px system-ui, sans-serif"; c.textAlign = "center";
    c.fillText("scan to call 14416", W - 90 - 60 - 125, top + 540);
    c.textAlign = "start";
    const blob = await new Promise((res) => cv.toBlob(res, "image/png"));
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = "my-support-card.png";
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  window.ReportViz = { hero, gauge, dots, flow, breathing, wallpaper };
})();
