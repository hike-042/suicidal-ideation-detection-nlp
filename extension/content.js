// Content script: watches only the field the user is typing in, on sites the
// user enabled. It never reads message history or any other part of the page.
(function () {
  'use strict';
  if (globalThis.__riskHighlighterLoaded) return; // may be injected twice (registered + executeScript)
  globalThis.__riskHighlighterLoaded = true;

  const RV = globalThis.RiskView;
  const state = new WeakMap(); // field -> { timer, lastSent, host, root, outline }
  const tracked = new Set();   // fields with a visible badge, for repositioning
  let positionFrame = 0;

  // Static markup only. Text from the server is inserted with textContent, never as HTML.
  const BADGE_TEMPLATE = `
    <style>
      :host { all: initial; }
      .badge { font: 600 12px/1.3 system-ui, sans-serif; display: inline-flex; align-items: center; gap: 6px;
               padding: 4px 10px; border-radius: 999px; background: #fff; color: #18181B;
               border: 1px solid #E4E4E7; box-shadow: 0 1px 3px rgba(0,0,0,.15); cursor: pointer; }
      .badge:focus-visible { outline: 2px solid #0F766E; outline-offset: 2px; }
      .dot { width: 9px; height: 9px; border-radius: 50%; flex: none; }
      .panel { display: none; margin-top: 6px; max-width: 300px; padding: 10px 12px; background: #fff; color: #18181B;
               border: 1px solid #E4E4E7; border-radius: 10px; box-shadow: 0 4px 12px rgba(0,0,0,.18);
               font: 400 12px/1.5 system-ui, sans-serif; }
      .panel.open { display: block; }
      .muted { color: #52525B; }
      ul { margin: 4px 0 6px; padding-left: 16px; }
      @media (prefers-color-scheme: dark) {
        .badge, .panel { background: #27272A; color: #F4F4F5; border-color: #3F3F46; }
        .muted { color: #A1A1AA; }
      }
    </style>
    <button class="badge" type="button" aria-expanded="false" aria-live="polite">
      <span class="dot"></span><span class="label"></span>
    </button>
    <div class="panel" role="region" aria-label="Risk signal details"></div>`;

  function editableRoot(target) {
    if (!(target instanceof Element)) return null;
    const field = target.closest('textarea, input, [contenteditable=""], [contenteditable="true"]');
    return field && RV.isEligibleField(field) ? field : null;
  }

  function stateFor(field) {
    if (!state.has(field)) state.set(field, { timer: 0, lastSent: '', host: null, root: null, outline: null });
    return state.get(field);
  }

  function onInput(event) {
    const field = editableRoot(event.target);
    if (!field) return;
    const s = stateFor(field);
    clearTimeout(s.timer);
    s.timer = setTimeout(() => check(field), RV.DEBOUNCE_MS);
  }

  async function check(field) {
    const s = stateFor(field);
    const raw = field.isContentEditable ? field.innerText : field.value;
    const prepared = RV.prepareText(raw, s.lastSent);
    if (prepared.clear) {
      s.lastSent = '';
      clear(field);
      return;
    }
    if (!prepared.send) return;
    s.lastSent = prepared.text;
    let response;
    try {
      response = await chrome.runtime.sendMessage({ type: 'ANALYZE', text: prepared.text });
    } catch {
      response = { ok: false, reason: 'offline' };
    }
    if (s.lastSent !== prepared.text) return; // user kept typing; the newer check renders
    render(field, RV.view(response));
  }

  function clear(field) {
    const s = stateFor(field);
    if (s.outline !== null) {
      field.style.outline = s.outline;
      s.outline = null;
    }
    if (s.host) {
      s.host.remove();
      s.host = null;
      s.root = null;
    }
    tracked.delete(field);
  }

  function ensureBadge(s) {
    if (s.host) return;
    const host = document.createElement('div');
    host.style.cssText = 'position:fixed;z-index:2147483647;top:0;left:0;';
    const root = host.attachShadow({ mode: 'closed' }); // page scripts cannot read the badge
    root.innerHTML = BADGE_TEMPLATE;
    const button = root.querySelector('.badge');
    const panel = root.querySelector('.panel');
    button.addEventListener('mousedown', (e) => e.preventDefault()); // keep focus in the chat box
    button.addEventListener('click', () => {
      const open = panel.classList.toggle('open');
      button.setAttribute('aria-expanded', String(open));
    });
    document.documentElement.appendChild(host);
    s.host = host;
    s.root = root;
  }

  function node(tag, text, cls) {
    const n = document.createElement(tag);
    if (text) n.textContent = text;
    if (cls) n.className = cls;
    return n;
  }

  function list(items) {
    const ul = node('ul');
    items.forEach((item) => ul.append(node('li', item)));
    return ul;
  }

  function render(field, v) {
    const s = stateFor(field);
    ensureBadge(s);
    s.root.querySelector('.dot').style.background = v.color;
    s.root.querySelector('.label').textContent = v.label;

    const panel = s.root.querySelector('.panel');
    panel.replaceChildren();
    if (v.detail) panel.append(node('p', v.detail, 'muted'));
    if (v.evidence.length) {
      panel.append(node('div', 'Phrases that triggered this:'), list(v.evidence.map((p) => `"${p}"`)));
    }
    if (v.support.length) {
      panel.append(node('div', 'If this is about you, support is available:'),
        list(v.support.map((x) => `${x.name}: ${x.contact} (${x.note})`)));
    }
    if (v.notice) panel.append(node('p', v.notice, 'muted'));
    panel.append(node('p', 'Checked on your computer only. Nothing is stored or sent elsewhere.', 'muted'));

    if (s.outline === null) s.outline = field.style.outline;
    field.style.outline = v.severity >= 1 ? `2px solid ${v.color}` : s.outline;
    tracked.add(field);
    schedulePosition();
  }

  function position() {
    positionFrame = 0;
    for (const field of tracked) {
      const s = state.get(field);
      if (!field.isConnected || !s || !s.host) {
        if (s) clear(field);
        tracked.delete(field);
        continue;
      }
      const r = field.getBoundingClientRect();
      const top = Math.max(4, r.top - 30);
      const left = Math.max(4, Math.min(window.innerWidth - 260, r.right - 240));
      s.host.style.transform = `translate(${left}px, ${top}px)`;
    }
  }

  function schedulePosition() {
    if (!positionFrame) positionFrame = requestAnimationFrame(position);
  }

  document.addEventListener('input', onInput, true);
  window.addEventListener('scroll', schedulePosition, true);
  window.addEventListener('resize', schedulePosition);
})();
