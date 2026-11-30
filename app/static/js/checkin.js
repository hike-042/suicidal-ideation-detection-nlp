// Guided check-in client. Answers live only in this tab's memory and are sent to
// /api/v1/checkin/next each turn; the server stores nothing. All rendering uses
// textContent / createElement, never innerHTML with user or server text.
(() => {
  "use strict";

  const API = "/api/v1/checkin/next";
  const AUTO_ADVANCE_MS = 420;
  const $ = (id) => document.getElementById(id);

  const state = { answers: {}, history: [], step: null, name: "", draft: null, busy: false };

  const el = (tag, props = {}, ...kids) => {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(props)) {
      if (k === "class") node.className = v;
      else if (k === "text") node.textContent = v;
      else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, v);
    }
    kids.flat().forEach((c) => c != null && node.append(c));
    return node;
  };

  const show = (id) => {
    for (const s of document.querySelectorAll(".screen")) s.hidden = s.id !== id;
    window.scrollTo({ top: 0, behavior: "instant" in window ? "instant" : "auto" });
  };

  // ---------------------------------------------------------------- motion
  // Calm, interruptible transitions via the Web Animations API. Everything is skipped
  // when the person prefers reduced motion.
  const reduceMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const EASE_OUT = "cubic-bezier(0.16, 1, 0.3, 1)";
  let direction = 1; // 1 forward, -1 back

  function leaveQuestion() {
    const wrap = $("qWrap");
    if (reduceMotion() || $("convo").hidden) return Promise.resolve();
    return wrap.animate(
      [{ opacity: 1, transform: "none", filter: "blur(0)" },
        { opacity: 0, transform: `translateY(${-12 * direction}px)`, filter: "blur(4px)" }],
      { duration: 240, easing: "cubic-bezier(0.4, 0, 1, 1)", fill: "forwards" }).finished.catch(() => {});
  }

  function enterQuestion(sectionChanged) {
    const wrap = $("qWrap");
    wrap.getAnimations().forEach((a) => a.cancel());
    if (reduceMotion()) return;
    const parts = [sectionChanged ? $("qSection") : null, $("qPrompt"), $("qHint"),
      ...$("qInput").querySelectorAll(".opt, textarea")].filter((n) => n && (n.tagName === "TEXTAREA" || n.textContent.trim() !== ""));
    parts.forEach((node, i) => node.animate(
      [{ opacity: 0, transform: `translateY(${14 * direction}px)`, filter: "blur(6px)" },
        { opacity: 1, transform: "none", filter: "blur(0)" }],
      { duration: 560, delay: 40 + i * 55, easing: EASE_OUT, fill: "backwards" }));
  }

  // ---------------------------------------------------------------- network
  async function advance() {
    if (state.busy) return;
    state.busy = true;
    $("nextBtn").disabled = true;
    hideError();
    try {
      const exit = leaveQuestion();
      const res = await fetch(API, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ answers: state.answers }),
      });
      if (!res.ok) throw new Error(res.status === 429 ? "Too many requests. Please wait a moment." : "Something went wrong on our side.");
      const data = await res.json();
      await exit;
      setProgress(data.progress);
      if (data.done) renderResult(data.result);
      else renderStep(data.step);
    } catch (err) {
      showError((err && err.message) || "Couldn't reach the server. Check your connection and try again.");
      // undo the answer that failed to send so the person can retry the same question
      const last = state.history.pop();
      if (last) { renderStep(last); delete state.answers[last.id]; }
    } finally {
      state.busy = false;
      $("nextBtn").disabled = false;
    }
  }

  // ---------------------------------------------------------------- steps
  function personalise(prompt, id) {
    return id === "opening" && state.name ? prompt.replace(/\?$/, `, ${state.name}?`) : prompt;
  }

  function renderStep(step) {
    state.step = step;
    state.draft = state.answers[step.id] ?? null; // prefill when returning via Back
    const sectionChanged = $("qSection").textContent !== step.section;
    if ($("convo").hidden) show("convo");
    $("qSection").textContent = step.section;
    $("qPrompt").textContent = personalise(step.prompt, step.id);
    $("qHint").textContent = step.hint || "";
    const box = $("qInput");
    box.replaceChildren(buildInput(step));
    enterQuestion(sectionChanged);
    $("backBtn").hidden = state.history.length === 0;
    $("skipBtn").hidden = !(step.optional || step.kind === "text");
    $("nextBtn").hidden = !(step.kind === "text" || step.kind === "multi");
    const focusTarget = box.querySelector("textarea, [aria-checked='true'], .opt") || $("qPrompt");
    (step.kind === "text" ? focusTarget : $("qPrompt")).focus({ preventScroll: true });
  }

  function buildInput(step) {
    if (step.kind === "text") {
      const ta = el("textarea", { id: "qText", maxlength: "2000", "aria-labelledby": "qPrompt", placeholder: "Start anywhere…" });
      ta.value = typeof state.draft === "string" ? state.draft : "";
      ta.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) submit(); });
      return ta;
    }
    if (step.kind === "multi") {
      const chosen = new Set(Array.isArray(state.draft) ? state.draft : []);
      state.draft = [...chosen];
      return el("div", { class: "opts grid", role: "group", "aria-labelledby": "qPrompt" },
        step.options.map((label) => {
          const b = el("button", { type: "button", class: "opt", "aria-pressed": String(chosen.has(label)) }, el("span", { class: "dot", "aria-hidden": "true" }), el("span", { text: label }));
          b.addEventListener("click", (e) => {
            chosen.has(label) ? chosen.delete(label) : chosen.add(label);
            if (chosen.has(label)) ripple(b, e);
            b.setAttribute("aria-pressed", String(chosen.has(label)));
            state.draft = step.options.filter((o) => chosen.has(o));
          });
          return b;
        }));
    }
    // single, scale, yesno: one choice, auto-advance
    const byIndex = step.kind !== "single";
    const group = el("div", { class: `opts ${step.kind === "scale" ? "scale" : ""}`, role: "radiogroup", "aria-labelledby": "qPrompt" });
    const buttons = step.options.map((label, i) => {
      const value = byIndex ? i : label;
      const b = el("button", { type: "button", class: "opt", role: "radio", "aria-checked": String(state.draft === value), tabindex: "-1" },
        el("span", { class: "dot", "aria-hidden": "true" }), el("span", { text: label }));
      b.addEventListener("click", (e) => {
        buttons.forEach((x) => x.setAttribute("aria-checked", "false"));
        b.setAttribute("aria-checked", "true");
        ripple(b, e);
        group.classList.add("decided");
        state.draft = value;
        setTimeout(submit, AUTO_ADVANCE_MS);
      });
      return b;
    });
    (buttons.find((b) => b.getAttribute("aria-checked") === "true") || buttons[0]).tabIndex = 0;
    group.addEventListener("keydown", (e) => { // roving focus for radios
      const i = buttons.indexOf(document.activeElement);
      if (i < 0) return;
      const d = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[e.key];
      if (d) { e.preventDefault(); const n = buttons[(i + d + buttons.length) % buttons.length]; buttons.forEach((b) => (b.tabIndex = -1)); n.tabIndex = 0; n.focus(); }
    });
    group.append(...buttons);
    return group;
  }

  function ripple(button, event) {
    const r = button.getBoundingClientRect();
    const fromPointer = event && event.clientX;
    button.style.setProperty("--x", `${fromPointer ? event.clientX - r.left : r.width / 2}px`);
    button.style.setProperty("--y", `${fromPointer ? event.clientY - r.top : r.height / 2}px`);
    button.classList.remove("ripple"); void button.offsetWidth; button.classList.add("ripple");
  }

  function submit(skip = false) {
    const step = state.step;
    if (!step || state.busy) return;
    let value = state.draft;
    if (step.kind === "text") value = skip ? "" : $("qText").value.trim();
    if (step.kind === "multi" && skip) value = [];
    if (value === null || value === undefined) { showError("Choose the answer that fits best, even roughly."); return; }
    state.answers[step.id] = value;
    state.history.push(step);
    advance();
  }

  async function back() {
    const prev = state.history.pop();
    if (!prev || state.busy) return;
    hideError();
    direction = -1;
    await leaveQuestion();
    renderStep(prev);
    delete state.answers[prev.id];
    direction = 1;
  }

  // ---------------------------------------------------------------- result
  const safeHref = (h) => (/^(tel:\+?[0-9-]+|https:\/\/)/.test(h) ? h : "#");

  function resourceList(list) {
    return list.map((r) => el("a", { class: "resource", href: safeHref(r.href), rel: "noopener noreferrer", target: r.href.startsWith("https") ? "_blank" : "_self" },
      el("b", { text: r.name }), el("span", { text: r.contact })));
  }

  function renderResult(r) {
    show("result");
    const urgent = r.safety.urgency === "now";
    $("urgentBanner").hidden = !urgent;
    if (urgent) $("urgentResources").replaceChildren(...resourceList(r.resources.slice(0, 3)));
    if (r.safety.level === "HIGH_RISK_HARM_TO_OTHERS") {
      $("urgentText").textContent = "What you shared tells me you may act on thoughts of hurting someone. Please contact a crisis line or emergency services now and step away from the situation. Reaching out is the strong thing to do.";
    }
    $("resultTitle").textContent = state.name ? `Here's what I heard, ${state.name}.` : "Here's what I heard.";
    $("reflection").replaceChildren(...r.reflection.map((t) => el("p", { text: t })));
    if (r.insights) renderInsights(r.insights);
    $("plan").replaceChildren(...r.plan.map((c) => el("article", { class: `card ${c.id === "crisis_now" ? "crisis" : ""}` },
      el("h3", { text: c.title }), el("p", { class: "why", text: c.why }), el("ol", {}, c.steps.map((s) => el("li", { text: s }))))));
    $("safetyPlan").hidden = !r.offer_safety_plan;
    if (r.offer_safety_plan) buildSafetyPlan();
    const p = r.scores.phq9, g = r.scores.gad7;
    $("scoreBody").replaceChildren(
      el("dl", {},
        el("dt", { text: "Mood (PHQ-9)" }), el("dd", { text: p.complete ? `${p.score} of 27, ${p.band}` : `Short screen: ${p.band}` }),
        el("dt", { text: "Worry (GAD-7)" }), el("dd", { text: g.complete ? `${g.score} of 21, ${g.band}` : `Short screen: ${g.band}` })),
      el("p", { class: "muted", text: "These are standard screening questionnaires that clinicians use. A score is a starting point for a conversation with a professional, not a diagnosis." }));
    $("resources").replaceChildren(...resourceList(r.resources));
    $("notice").textContent = r.notice;
    $("resultTitle").setAttribute("tabindex", "-1");
    (urgent ? $("urgentBanner").querySelector("h2") : $("resultTitle")).focus?.({ preventScroll: true });
  }

  // ---------------------------------------------------------------- insights (charts)
  const FREQ = ["Not at all", "Several days", "More than half the days", "Nearly every day"];
  const SVG = "http://www.w3.org/2000/svg";
  const svg = (tag, attrs = {}, text) => {
    const n = document.createElementNS(SVG, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (text != null) n.textContent = text;
    return n;
  };

  function gauge(g) {
    const max = g.max + 1;
    const track = el("div", { class: "gauge-track", "aria-hidden": "true" },
      g.cuts.map(([lo, hi, name], i) => el("span", { class: `band b${i}`, style: `flex:${hi - lo + 1}`, title: name })));
    if (g.complete) track.append(el("i", { class: "marker", style: `left:${((g.score + 0.5) / max) * 100}%` }));
    return el("div", { class: "gauge" },
      el("div", { class: "gauge-head" }, el("b", { text: g.name }),
        el("span", { text: g.complete ? `${g.score} of ${g.max}, ${g.band}` : `Short screen: ${g.band}` })),
      track,
      el("div", { class: "gauge-legend", "aria-hidden": "true" },
        g.cuts.map(([lo, hi, name]) => el("span", { style: `flex:${hi - lo + 1}`, text: name }))));
  }

  function barChart(items) {
    return el("ul", { class: "bars" }, items.map((it) => el("li", {},
      el("span", { class: "bar-label", text: it.label }),
      it.value == null
        ? el("span", { class: "bar-na", text: "not asked" })
        : el("span", { class: "bar-track", role: "img", "aria-label": `${it.label}: ${FREQ[it.value]}` },
          el("span", { class: `bar-fill ${it.value >= 2 ? "hot" : ""}`, style: `width:${Math.max((it.value / 3) * 100, 1.5)}%` }),
          el("span", { class: "bar-val", text: FREQ[it.value] })))));
  }

  function lifeMap(c) {
    const left = (c.pressures.length ? c.pressures : ["Nothing chosen"]).slice(0, 7);
    const right = (c.supports.length ? c.supports : ["Still finding them"]).slice(0, 7);
    const W = 420, H = Math.max(left.length, right.length) * 30 + 50, cx = W / 2, cy = (H + 20) / 2;
    const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img",
      "aria-label": `What weighs on you: ${left.join(", ")}. What helps you: ${right.join(", ")}.` });
    root.append(svg("text", { x: 0, y: 14, class: "lm-head weigh" }, "What weighs on you"),
      svg("text", { x: W, y: 14, class: "lm-head help", "text-anchor": "end" }, "What helps you"));
    [[left, -1, "weigh"], [right, 1, "help"]].forEach(([names, side, cls]) => {
      names.forEach((name, i) => {
        const y = names.length === 1 ? cy : 40 + i * ((H - 60) / (names.length - 1));
        const x = side < 0 ? 150 : W - 150;
        const mid = (x + cx) / 2;
        root.append(svg("path", { d: `M${x} ${y} C ${mid} ${y}, ${mid} ${cy}, ${cx + side * 24} ${cy}`, class: `lm-line ${cls}` }),
          svg("circle", { cx: x, cy: y, r: 4, class: `lm-dot ${cls}` }),
          svg("text", { x: x + side * 9, y: y + 4, class: "lm-label", "text-anchor": side < 0 ? "end" : "start" }, name));
      });
    });
    root.append(svg("circle", { cx, cy, r: 24, class: "lm-you" }),
      svg("text", { x: cx, y: cy + 5, class: "lm-you-text", "text-anchor": "middle" }, "You"));
    return root;
  }

  function renderInsights(ins) {
    $("highlights").replaceChildren(...ins.highlights.map((h) => el("li", { text: h })));
    $("gauges").replaceChildren(...ins.gauges.map(gauge));
    $("moodBars").replaceChildren(barChart(ins.mood));
    $("worryBars").replaceChildren(barChart(ins.worry));
    $("lifeMap").replaceChildren(lifeMap(ins.connections));
  }

  async function downloadPdf() {
    const btn = $("pdfBtn"), status = $("pdfStatus");
    btn.disabled = true;
    status.textContent = "Preparing your report...";
    try {
      const res = await fetch("/api/v1/checkin/report", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ answers: state.answers }) });
      if (!res.ok) throw new Error(String(res.status));
      const url = URL.createObjectURL(await res.blob());
      const a = el("a", { href: url, download: "my-checkin-report.pdf" });
      document.body.append(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      status.textContent = "Report downloaded. It was made on the spot and not kept anywhere.";
    } catch {
      status.textContent = "Couldn't make the PDF just now. You can use Print and choose Save as PDF instead.";
    } finally {
      btn.disabled = false;
    }
  }

  const SP_FIELDS = [
    ["Warning signs", "Thoughts, feelings or situations that tell me a crisis may be starting"],
    ["Things I can do on my own", "To take my mind off things for a while"],
    ["People and places that distract me", "Someone to text or a place to go, even without talking about it"],
    ["People I can ask for help", "Names and numbers"],
    ["Professionals and crisis lines", "My doctor or counsellor, Tele-MANAS 14416, emergency 112"],
    ["Making my space safer", "What I can put away or ask someone to keep for now"],
    ["My reason for living", "The one thing that matters most to me right now"],
  ];

  function buildSafetyPlan() {
    $("spForm").replaceChildren(...SP_FIELDS.map(([t, s], i) => el("label", { for: `sp${i}` },
      el("span", { text: `${i + 1}. ${t}` }), el("small", { text: s }), el("textarea", { id: `sp${i}`, maxlength: "600" }))));
  }

  function downloadSafetyPlan() {
    const body = SP_FIELDS.map(([t], i) => `${i + 1}. ${t}\n${$(`sp${i}`).value.trim() || "-"}\n`).join("\n");
    const blob = new Blob([`My safety plan\n\n${body}\nIn crisis: Tele-MANAS 14416 (India) | Emergency 112 | findahelpline.com\n`], { type: "text/plain" });
    const a = el("a", { href: URL.createObjectURL(blob), download: "my-safety-plan.txt" });
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  // ---------------------------------------------------------------- errors / chrome
  function showError(msg) { const e = $("qError"); e.textContent = msg; e.hidden = false; }
  function hideError() { $("qError").hidden = true; }
  function setProgress(p) {
    const pct = Math.round((p || 0) * 100);
    $("progressFill").style.transform = `scaleX(${(p || 0).toFixed(3)})`;
    document.querySelector(".progress").setAttribute("aria-valuenow", String(pct));
  }

  function reset() {
    state.answers = {}; state.history = []; state.step = null; state.draft = null;
    setProgress(0); show("welcome");
  }

  function openHelp() {
    $("dialogResources").replaceChildren(...resourceList(HELP));
    $("helpDialog").showModal();
  }
  const HELP = [
    { name: "Tele-MANAS (India, 24/7, free)", contact: "14416", href: "tel:14416" },
    { name: "Emergency (India)", contact: "112", href: "tel:112" },
    { name: "988 Lifeline (US)", contact: "988", href: "tel:988" },
    { name: "Find a helpline anywhere", contact: "findahelpline.com", href: "https://findahelpline.com" },
  ];

  function quickExit() {
    state.answers = {}; state.history = [];
    window.location.replace("https://www.google.com");
  }

  // ---------------------------------------------------------------- wire up
  $("startBtn").addEventListener("click", () => {
    state.name = $("nameInput").value.trim().replace(/[^\p{L}\p{N} .'-]/gu, "").slice(0, 40);
    advance();
  });
  $("nextBtn").addEventListener("click", () => submit());
  $("skipBtn").addEventListener("click", () => submit(true));
  $("backBtn").addEventListener("click", back);
  $("restartBtn").addEventListener("click", reset);
  $("helpNow").addEventListener("click", openHelp);
  document.querySelectorAll("[data-open-help]").forEach((b) => b.addEventListener("click", openHelp));
  $("quickExit").addEventListener("click", quickExit);
  $("spDownload").addEventListener("click", downloadSafetyPlan);
  $("pdfBtn").addEventListener("click", downloadPdf);
  $("spPrint").addEventListener("click", () => window.print());
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && e.shiftKey) quickExit(); });
})();
