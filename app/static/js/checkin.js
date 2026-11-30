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
    if (r.report) renderReport(r.report, r.insights);
    $("plan").replaceChildren(...r.plan.map((c) => el("article", { class: `card ${c.id === "crisis_now" ? "crisis" : ""}` },
      el("h3", { text: c.title }), el("p", { class: "why", text: c.why }), el("ol", {}, c.steps.map((s) => el("li", { text: s }))))));
    $("safetyPlan").hidden = !r.offer_safety_plan;
    if (r.offer_safety_plan) buildSafetyPlan();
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

  function clusterBars(clusters) {
    return el("ul", { class: "bars" }, clusters.map((c) => el("li", {},
      el("span", { class: "bar-label", text: c.name }),
      el("span", { class: "bar-track", role: "img", "aria-label": `${c.name}: ${c.mean} of 3` },
        el("span", { class: "bar-fill", style: `width:${Math.max((c.mean / 3) * 100, 1.5)}%` }),
        el("span", { class: "bar-val", text: `${c.mean.toFixed(1)} of 3` })))));
  }

  const li = (t) => el("li", { text: t });

  function step(s) {
    return el("li", {}, el("p", { text: s.text }), el("span", { class: "who", text: s.who }));
  }

  function renderReport(rep, ins) {
    $("reportDate").textContent = `Your check-in · ${rep.date}`;
    const pr = rep.plan.priority;
    $("nextUrgency").hidden = !["soon", "today"].includes(rep.urgency);
    $("nextUrgency").textContent = rep.urgency_text;
    $("nextTitle").textContent = pr.title;
    $("nextStep").textContent = pr.step;
    $("nextWho").textContent = pr.who;
    $("ownWords").hidden = !rep.own_words;
    if (rep.own_words) $("ownWords").textContent = `“${rep.own_words}”`;
    $("heaviestBlock").hidden = rep.heaviest.length === 0;
    $("heaviest").replaceChildren(...rep.heaviest.map(li));
    if (!$("heroArt").firstChild) $("heroArt").append(ReportViz.hero());
    $("gauges").replaceChildren(...ins.gauges.map((g) => {
      const box = el("div", { class: "gauge-svg" }, el("p", { class: "kicker", text: g.name }), ReportViz.gauge(g),
        el("span", { class: "band-pill", text: g.band }));
      const t = rep.snapshot.severity_text[g.key];
      if (t) box.append(el("p", { class: "muted small", text: t }));
      return box;
    }));
    $("explainer").textContent = rep.snapshot.explainer;
    $("freqStat").textContent = rep.snapshot.mood_asked
      ? `You reported ${rep.snapshot.frequent_count} of ${rep.snapshot.mood_asked} mood experiences on more than half the days.` : "";
    $("moodBars").replaceChildren(ReportViz.dots(rep.snapshot.mood));
    $("worryBars").replaceChildren(ReportViz.dots(rep.snapshot.worry));
    $("clusterFig").hidden = rep.snapshot.clusters.length === 0;
    $("clusters").replaceChildren(clusterBars(rep.snapshot.clusters));
    const sup = rep.support;
    $("flowFig").replaceChildren(ReportViz.flow(rep.heaviest, sup.strengths));
    $("supportList").replaceChildren(
      ...sup.available.map((x) => el("li", {}, el("span", { text: x }), el("b", { class: "ok", text: "Available" }))),
      ...sup.gaps.map((x) => el("li", {}, el("span", { text: x }), el("b", { class: "gap", text: "Not yet found" }))));
    $("safetyNote").textContent = rep.safety_note;
    const col = (title, steps) => el("div", { class: "horizon" }, el("p", { class: "kicker", text: title }),
      el("ul", {}, steps.map(step)));
    $("horizons").replaceChildren(col("Today", rep.plan.today.length ? rep.plan.today : [{ text: pr.step, who: pr.who }]),
      col("This week", rep.plan.this_week), col("This month", rep.plan.this_month));
    $("doctorScript").textContent = `“${rep.doctor_script}”`;
    $("understand").replaceChildren(...rep.understand.map((t) => el("p", { text: t })));
    $("followDate").textContent = rep.follow_up.date ? `Suggested date: ${rep.follow_up.date}` : "Support first";
    renderDeep(rep, ins);
    $("followText").textContent = rep.follow_up.text;
  }

  function meter(label, pct, sub, cls = "") {
    return el("div", { class: `meter ${cls}` },
      el("div", { class: "meter-head" }, el("span", { text: label }), el("b", { text: sub })),
      el("span", { class: "meter-track", role: "img", "aria-label": `${label}: ${sub}` },
        el("span", { class: "meter-fill", style: `width:${Math.max(pct, 1.5)}%` })));
  }

  function renderDeep(rep, ins) {
    const d = rep.deep;
    const box = $("gauges").querySelector(".gauge-svg");
    if (d.phq_range && box && !box.querySelector(".range")) {
      box.insertBefore(el("p", { class: "range", text: `Likely range ${d.phq_range.low} to ${d.phq_range.high}, allowing for measurement error (about \u00b1${d.phq_range.plus_minus}).` }),
        box.querySelector(".band-pill").nextSibling);
    }
    $("drivers").replaceChildren(...(d.drivers.length ? d.drivers.map((x) => meter(x.group, x.share, `${x.share}%`))
      : [el("p", { class: "muted small", text: "Shown when the full PHQ-9 was answered." })]));
    $("planReasons").replaceChildren(...d.plan_reasons.map((x, i) => meter(x.title, x.relevance, i === 0 ? "top match" : `${x.relevance}`, "teal")));
    $("links").replaceChildren(...(d.links.length ? d.links.map((x) => el("li", { class: x.kind, text: x.text }))
      : [el("li", { class: "context", text: "Your life areas and symptom answers didn't point in different directions." })]));
    const c = d.coverage;
    const done = [["PHQ-9", c.phq9], ["GAD-7", c.gad7], ["ASQ", c.asq], ["C-SSRS screener", c.cssrs]];
    $("coverage").textContent = `Based on ${c.answered} answers. Complete: ${done.filter((x) => x[1]).map((x) => x[0]).join(", ") || "short screens only"}.`;
    // left rail: key numbers and section links
    const g = ins.gauges;
    const glance = [["Next step", rep.plan.priority.title], ...g.map((x) => [x.name, x.complete ? `${x.score} of ${x.max}, ${x.band}` : x.band]),
      ["Next check-in", rep.follow_up.date || "after you get support"]];
    $("glance").replaceChildren(...glance.flatMap(([k, v]) => [el("dt", { text: k }), el("dd", { text: v })]));
    const secs = [...document.querySelectorAll("#result .report-main .section-title")].filter((h) => !h.closest("[hidden]"));
    $("toc").replaceChildren(...secs.map((h) => {
      if (!h.id) h.id = `sec-${Math.random().toString(36).slice(2, 8)}`;
      return el("li", {}, el("a", { href: `#${h.id}`, text: h.textContent }));
    }));
  }

  async function downloadPdf(mode = "personal") {
    const btn = mode === "professional" ? $("pdfProBtn") : $("pdfBtn"), status = $("pdfStatus");
    btn.disabled = true;
    status.textContent = "Preparing your report...";
    try {
      const res = await fetch(`/api/v1/checkin/report?mode=${mode}`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ answers: state.answers }) });
      if (!res.ok) throw new Error(String(res.status));
      const url = URL.createObjectURL(await res.blob());
      const a = el("a", { href: url, download: mode === "professional" ? "checkin-summary-for-professional.pdf" : "my-checkin-report.pdf" });
      document.body.append(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      status.textContent = "Downloaded. Nothing was stored.";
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
  $("pdfBtn").addEventListener("click", () => downloadPdf("personal"));
  $("pdfProBtn").addEventListener("click", () => downloadPdf("professional"));
  $("wallpaperBtn").addEventListener("click", () => ReportViz.wallpaper().catch(() => {
    $("pdfStatus").textContent = "Couldn't make the image on this device.";
  }));
  ReportViz.breathing($("breathCard"));
  $("copyScript").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText($("doctorScript").textContent.replace(/[“”]/g, "")); $("copyScript").textContent = "Copied"; }
    catch { $("copyScript").textContent = "Select the text to copy"; }
  });
  $("spPrint").addEventListener("click", () => window.print());
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && e.shiftKey) quickExit(); });
})();
