// Run: node --test "extension/tests/*.test.js"
const test = require('node:test');
const assert = require('node:assert/strict');
const RV = require('../lib/risk-view.js');

const field = (props) => ({ getAttribute: (n) => props[n] || null, ...props });

test('LOW is neutral grey and never says safe', () => {
  const v = RV.view({ ok: true, risk_level: 'LOW_RISK', evidence: [], notice: 'cannot establish safety' });
  assert.equal(v.color, '#71717A');
  assert.doesNotMatch(v.label.toLowerCase(), /safe/);
  assert.deepEqual(v.support, []);
});

test('HIGH and MODERATE carry support numbers; colour plus text, not colour alone', () => {
  for (const level of ['MODERATE_RISK', 'HIGH_RISK_SELF_HARM', 'HIGH_RISK_HARM_TO_OTHERS']) {
    const v = RV.view({ ok: true, risk_level: level, evidence: ['a', 'b', 'c', 'd'] });
    assert.ok(v.support.length > 0, level);
    assert.ok(v.label.length > 0, level);
    assert.equal(v.evidence.length, 3, 'evidence capped at 3');
  }
});

test('offline and rate-limited responses are labelled, never shown as LOW', () => {
  assert.equal(RV.view({ ok: false, reason: 'offline' }).label, 'Analyser unavailable');
  assert.match(RV.view({ ok: false, reason: 'rate_limited' }).detail, /paused/);
  assert.equal(RV.view(undefined).severity, -1);
});

test('unknown labels are treated as unavailable', () => {
  assert.equal(RV.view({ ok: true, risk_level: 'SOMETHING_NEW' }).severity, -1);
});

test('sensitive fields are never eligible', () => {
  for (const type of ['password', 'email', 'tel', 'number', 'search', 'url', 'hidden']) {
    assert.equal(RV.isEligibleField(field({ tagName: 'INPUT', type })), false, type);
  }
  assert.equal(RV.isEligibleField(field({ tagName: 'INPUT', type: 'text', autocomplete: 'one-time-code' })), false);
  assert.equal(RV.isEligibleField(field({ tagName: 'TEXTAREA', disabled: true })), false);
});

test('chat boxes are eligible', () => {
  assert.equal(RV.isEligibleField(field({ tagName: 'TEXTAREA' })), true);
  assert.equal(RV.isEligibleField(field({ tagName: 'INPUT', type: 'text' })), true);
  assert.equal(RV.isEligibleField(field({ tagName: 'DIV', isContentEditable: true })), true);
  assert.equal(RV.isEligibleField(field({ tagName: 'DIV', isContentEditable: false })), false);
});

test('text preparation: minimum length, cap, no resend of unchanged text', () => {
  assert.equal(RV.prepareText('hi', '').send, false);
  assert.equal(RV.prepareText('hi', '').clear, true);
  const long = 'x'.repeat(5000);
  assert.equal(RV.prepareText(long, '').text.length, RV.MAX_CHARS);
  assert.equal(RV.prepareText('  i feel really tired of everything  ', 'i feel really tired of everything').send, false);
  assert.equal(RV.prepareText('i feel really tired of everything', '').send, true);
});
