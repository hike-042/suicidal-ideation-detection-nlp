// Guided check-in client. Answers live only in this tab's memory and are sent to
// /api/v1/checkin/next each turn; the server stores nothing. All rendering uses
// textContent / createElement, never innerHTML with user or server text.
(() => {
  "use strict";

  const API = "/api/v1/checkin/next";
  const AUTO_ADVANCE_MS = 260;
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

  // ---------------------------------------------------------------- network
  async function advance() {
    if (state.busy) return;
    state.busy = true;
    $("nextBtn").disabled = true;
    hideError();
    try {
      const res = await fetch(API, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ answers: state.answers }),
      });
      if (!res.ok) throw new Error(res.status === 429 ? "Too many requests. Please wait a moment." : "Something went wrong on our side.");
      const data = await res.json();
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
    show("convo");
    $("qSection").textContent = step.section;
    $("qPrompt").textContent = personalise(step.prompt, step.id);
    $("qHint").textContent = step.hint || "";
    const box = $("qInput");
    box.replaceChildren(buildInput(step));
    const wrap = $("qWrap");
    wrap.classList.remove("enter"); void wrap.offsetWidth; wrap.classList.add("enter");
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
          b.addEventListener("click", () => {
            chosen.has(label) ? chosen.delete(label) : chosen.add(label);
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
      b.addEventListener("click", () => {
        buttons.forEach((x) => x.setAttribute("aria-checked", "false"));
        b.setAttribute("aria-checked", "true");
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

  function back() {
    const prev = state.history.pop();
    if (!prev) return;
    hideError();
    renderStep(prev);
    delete state.answers[prev.id];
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
  $("spPrint").addEventListener("click", () => window.print());
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && e.shiftKey) quickExit(); });
})();
