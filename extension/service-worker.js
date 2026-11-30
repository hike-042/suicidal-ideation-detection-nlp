// Service worker: the only part that talks to the local analyser.
// No state in globals (the worker is ephemeral); nothing about the text is stored.

const DEFAULT_SERVER = 'http://127.0.0.1:8000';
const TIMEOUT_MS = 3000;

async function serverUrl() {
  const { serverUrl: url } = await chrome.storage.local.get('serverUrl');
  return url || DEFAULT_SERVER;
}

async function callServer(path, init) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  try {
    return await fetch(`${await serverUrl()}${path}`, { ...init, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

async function analyze(text) {
  try {
    const res = await callServer('/api/v1/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    });
    if (res.status === 429) return { ok: false, reason: 'rate_limited' };
    if (!res.ok) return { ok: false, reason: 'error' };
    const data = await res.json();
    // Pass on only what the badge shows.
    return {
      ok: true,
      risk_level: data.classification?.risk_level,
      evidence: data.explanation?.risk_indicators ?? [],
      notice: data.notice ?? '',
      engine: data.versions?.engine ?? '',
    };
  } catch {
    return { ok: false, reason: 'offline' };
  }
}

async function health() {
  try {
    const res = await callServer('/api/v1/health');
    if (!res.ok) return { ok: false };
    const data = await res.json();
    return { ok: true, engine: data.versions?.engine ?? '' };
  } catch {
    return { ok: false };
  }
}

function scriptId(origin) {
  return `risk-${origin.replace(/[^a-z0-9]/gi, '_')}`;
}

async function enableSite(origin, tabId) {
  const id = scriptId(origin);
  const existing = await chrome.scripting.getRegisteredContentScripts({ ids: [id] });
  if (existing.length === 0) {
    await chrome.scripting.registerContentScripts([{
      id,
      matches: [`${origin}/*`],
      js: ['lib/risk-view.js', 'content.js'],
      runAt: 'document_idle',
      persistAcrossSessions: true,
    }]);
  }
  if (tabId !== undefined) {
    await chrome.scripting.executeScript({ target: { tabId }, files: ['lib/risk-view.js', 'content.js'] });
  }
}

async function disableSite(origin) {
  const id = scriptId(origin);
  const existing = await chrome.scripting.getRegisteredContentScripts({ ids: [id] });
  if (existing.length) await chrome.scripting.unregisterContentScripts({ ids: [id] });
  await chrome.permissions.remove({ origins: [`${origin}/*`] });
}

async function isEnabled(origin) {
  const existing = await chrome.scripting.getRegisteredContentScripts({ ids: [scriptId(origin)] });
  return existing.length > 0;
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  (async () => {
    try {
      switch (message?.type) {
        case 'ANALYZE': sendResponse(await analyze(String(message.text || ''))); break;
        case 'HEALTH': sendResponse(await health()); break;
        case 'ENABLE_SITE': await enableSite(message.origin, message.tabId); sendResponse({ ok: true }); break;
        case 'DISABLE_SITE': await disableSite(message.origin); sendResponse({ ok: true }); break;
        case 'IS_ENABLED': sendResponse({ ok: true, enabled: await isEnabled(message.origin) }); break;
        default: sendResponse({ ok: false, reason: 'unknown_message' });
      }
    } catch (err) {
      sendResponse({ ok: false, reason: 'error', detail: String(err?.message || err) });
    }
  })();
  return true; // async response
});
