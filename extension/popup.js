// Popup: enable or disable the highlighter for the current site.
// Opening the popup is a user gesture, so activeTab gives us this tab's URL.

const $ = (id) => document.getElementById(id);

async function currentTab() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  return tab;
}

function originOf(url) {
  try {
    const u = new URL(url);
    return u.protocol === 'https:' || u.protocol === 'http:' ? u.origin : null;
  } catch {
    return null;
  }
}

async function send(message) {
  try {
    return await chrome.runtime.sendMessage(message);
  } catch (err) {
    return { ok: false, detail: String(err?.message || err) };
  }
}

function setButton(enabled) {
  const button = $('toggle');
  button.disabled = false;
  button.textContent = enabled ? 'Turn off on this site' : 'Turn on for this site';
  button.className = enabled ? 'secondary' : '';
  button.dataset.enabled = String(enabled);
}

async function init() {
  const tab = await currentTab();
  const origin = originOf(tab?.url);
  $('origin').textContent = origin || 'not available on this page';

  const status = await send({ type: 'HEALTH' });
  $('server').textContent = status.ok
    ? `Local analyser ready (${status.engine}).`
    : 'Local analyser offline. Start it with: python run.py';

  if (!origin) return;
  const { enabled } = await send({ type: 'IS_ENABLED', origin });
  setButton(Boolean(enabled));

  $('toggle').addEventListener('click', async () => {
    $('error').textContent = '';
    const enabled = $('toggle').dataset.enabled === 'true';
    if (enabled) {
      const res = await send({ type: 'DISABLE_SITE', origin });
      if (res.ok) setButton(false); else $('error').textContent = res.detail || 'Could not turn off.';
      return;
    }
    // Must be the first await in the click handler, while the user gesture is still valid.
    const granted = await chrome.permissions.request({ origins: [`${origin}/*`] });
    if (!granted) {
      $('error').textContent = 'Permission for this site was not granted.';
      return;
    }
    const res = await send({ type: 'ENABLE_SITE', origin, tabId: tab.id });
    if (res.ok) setButton(true); else $('error').textContent = res.detail || 'Could not turn on.';
  });
}

init();
