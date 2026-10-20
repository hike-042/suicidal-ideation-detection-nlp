// Pure display logic shared by the content script and the tests.
// Loaded as a classic script (content scripts cannot be ES modules), so it
// attaches to globalThis and also exports for Node.
(function (root) {
  'use strict';

  const MAX_CHARS = 2000;   // server rejects longer input
  const MIN_CHARS = 12;     // too short to say anything useful
  const DEBOUNCE_MS = 700;  // analyse after the user pauses typing

  // LOW is deliberately neutral grey, never green: no detected signal is not "safe".
  const LEVELS = {
    LOW_RISK: { color: '#71717A', label: 'No high-risk signal detected', severity: 0 },
    MODERATE_RISK: { color: '#B45309', label: 'Moderate risk signals', severity: 1 },
    HIGH_RISK_SELF_HARM: { color: '#BE123C', label: 'High-risk signals: self-harm', severity: 2 },
    HIGH_RISK_HARM_TO_OTHERS: { color: '#9F1239', label: 'High-risk signals: harm to others', severity: 2 },
  };
  const UNAVAILABLE = { color: '#A1A1AA', label: 'Analyser unavailable', severity: -1 };

  const SUPPORT = [
    { name: 'Tele-MANAS (India)', contact: '14416', note: 'free, 24x7' },
    { name: 'KIRAN (India)', contact: '1800-599-0019', note: 'free, 24x7' },
  ];

  // Fields that must never be read: credentials, contact details, codes, payment.
  const BLOCKED_INPUT_TYPES = new Set(['password', 'email', 'tel', 'number', 'url', 'search', 'hidden']);
  const BLOCKED_AUTOCOMPLETE = /^(one-time-code|cc-|current-password|new-password|username)/;

  function isEligibleField(el) {
    if (!el || el.disabled || el.readOnly) return false;
    const auto = (el.getAttribute && el.getAttribute('autocomplete')) || '';
    if (BLOCKED_AUTOCOMPLETE.test(auto)) return false;
    const tag = (el.tagName || '').toUpperCase();
    if (tag === 'TEXTAREA') return true;
    if (tag === 'INPUT') return !BLOCKED_INPUT_TYPES.has((el.type || 'text').toLowerCase());
    return el.isContentEditable === true;
  }

  function prepareText(raw, lastSent) {
    const text = (raw || '').trim().slice(0, MAX_CHARS);
    if (text.length < MIN_CHARS) return { send: false, text, clear: true };
    return { send: text !== lastSent, text, clear: false };
  }

  function view(response) {
    if (!response || !response.ok) {
      const reason = response && response.reason === 'rate_limited'
        ? 'Too many checks, paused briefly'
        : 'Local analyser offline. Start it with: python run.py';
      return { ...UNAVAILABLE, detail: reason, evidence: [], support: [], notice: '' };
    }
    const level = LEVELS[response.risk_level] || UNAVAILABLE;
    return {
      ...level,
      detail: '',
      evidence: (response.evidence || []).slice(0, 3),
      support: level.severity >= 1 ? SUPPORT : [],
      notice: response.notice || '',
    };
  }

  const api = { LEVELS, UNAVAILABLE, SUPPORT, MAX_CHARS, MIN_CHARS, DEBOUNCE_MS, isEligibleField, prepareText, view };
  root.RiskView = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
