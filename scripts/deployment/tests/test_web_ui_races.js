/** Deterministic browser-state regression tests; no browser, network, or npm packages.
 * Run: node tests/test_web_ui_races.js
 * The actual inline UI script runs in vm with deferred FileReader/fetch operations.
 */
'use strict';
const assert = require('node:assert/strict');
const {execFileSync} = require('node:child_process');
const path = require('node:path');
const vm = require('node:vm');
const crypto = require('node:crypto');
const jsonMode = process.argv.includes('--json');

const html = execFileSync(process.env.PYTHON || 'python3', [path.join(__dirname, '..', 'web_ui.py')], {encoding: 'utf8'});
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const PNG = {size: 30, type: 'image/png'};
const A = {id: 'dish_A', image_url: '/api/example/dish_A'};
const B = {id: 'dish_B', image_url: '/api/example/dish_B'};
const URL_B = 'data:image/png;base64,Qg==';
const RAW_B = 'Qg==';
const URL_C = 'data:image/png;base64,Qw==';
const RAW_C = 'Qw==';

function deferred() {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return {promise, resolve, reject};
}
class Element {
  constructor() {
    const classes = new Set();
    this.classList = {
      add: (...xs) => xs.forEach(x => classes.add(x)),
      remove: (...xs) => xs.forEach(x => classes.delete(x)),
      contains: x => classes.has(x),
      toggle: (x, yes) => { const add = yes === undefined ? !classes.has(x) : yes; add ? classes.add(x) : classes.delete(x); },
    };
    this.style = {}; this.dataset = {}; this.children = []; this.listeners = {};
    this.textContent = ''; this.src = ''; this.disabled = false; this.files = [];
  }
  addEventListener(type, fn) { this.listeners[type] = fn; }
  setAttribute(key, value) { this[key] = String(value); }
  removeAttribute(key) { if (key === 'src') this.src = ''; else delete this[key]; }
  appendChild(child) { this.children.push(child); }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  click() { if (!this.disabled && this.onclick) return this.onclick(); }
}
function makeHarness() {
  const elements = new Map(), created = [], readers = [], requests = [];
  const element = id => { if (!elements.has(id)) elements.set(id, new Element()); return elements.get(id); };
  for (const match of html.matchAll(/\bid="([^"]+)"/g)) element(match[1]);
  element('estimate').disabled = true;
  element('preview').classList.add('hidden');
  const document = {
    getElementById: element,
    createElement: () => { const e = new Element(); created.push(e); return e; },
    querySelectorAll: selector => selector === '.sample' ? created.filter(e => e.className === 'sample') : [],
  };
  class FileReader {
    readAsDataURL(blob) { this.blob = blob; readers.push(this); }
    complete(value) { this.result = value; this.onload(); }
    fail() { this.onerror(new Error('read failed')); }
  }
  function fetch(url, options) {
    if (url === '/api/examples') return Promise.resolve({ok: true, json: async () => ({examples: [A, B]})});
    assert.equal(url, '/api/predict');
    const response = deferred();
    requests.push({payload: JSON.parse(options.body), response});
    return response.promise;
  }
  const context = vm.createContext({document, FileReader, fetch, atob, location: {protocol: 'http:'}, console});
  vm.runInContext(script, context, {filename: 'web_ui.html'});
  const evaluate = code => vm.runInContext(code, context);
  const state = () => JSON.parse(evaluate('JSON.stringify({encodedImage,selectedExample,loadingPhoto,busy,selectionVersion})'));
  const selectExample = sample => { context.testSample = sample; return evaluate('selectExample(testSample)'); };
  const selectPhoto = (name = 'B.png') => { context.testBlob = {...PNG}; context.testName = name; return evaluate('selectPhoto(testBlob,testName)'); };
  const estimate = () => element('estimate').onclick();
  const respond = (i, {protein = 12.3, fail = false} = {}) => {
    const request = requests[i], champion = Boolean(request.payload.example_id);
    if (fail) return request.response.reject(new Error('server error'));
    request.response.resolve({ok: true, json: async () => ({
      nutrition: {protein, calories: 100, mass: 120, fat: 4, carb: 8}, ingredients: [],
      models: {nutrition: champion ? 'B_M3_rgbd-late_s0' : 'B_M1_rgb_s0', ingredients: 'A_A1_resnet50_s0'},
      mode: champion ? 'champion_rgbd' : 'rgb_fallback',
      protein_interval_g: champion ? [3, 21] : null, interval_note: 'Test note',
    })});
  };
  return {element, readers, requests, evaluate, state, selectExample, selectPhoto, estimate, respond};
}

const tests = [
  ['pending upload clears prior example and cannot submit its stale payload', async () => {
    const h = makeHarness(); h.selectExample(A);
    const pending = h.selectPhoto();
    assert.equal(h.state().selectedExample, null);
    assert.equal(h.state().encodedImage, null);
    assert.equal(h.state().loadingPhoto, true);
    assert.equal(h.element('estimate').disabled, true);
    assert.ok(h.element('preview').classList.contains('hidden') || !h.element('preview').src);
    assert.equal(h.element('protein').textContent, '—');
    await h.estimate();
    assert.equal(h.requests.length, 0, 'Estimate handler must guard pending FileReader even if called programmatically');
    h.readers[0].complete(URL_B); await pending;
    assert.equal(h.state().loadingPhoto, false);
    assert.equal(h.element('preview').src, URL_B);
    const inference = h.estimate();
    assert.deepEqual(h.requests[0].payload, {image_base64: RAW_B});
    h.respond(0); await inference;
    assert.match(h.element('interval').textContent, /No calibrated/);
  }],
  ['uploads completing in reverse order retain only the newest image', async () => {
    const h = makeHarness();
    const older = h.selectPhoto('B.png'), newer = h.selectPhoto('C.png');
    h.readers[1].complete(URL_C); await newer;
    h.readers[0].complete(URL_B); await older;
    assert.equal(h.element('preview').src, URL_C);
    assert.equal(h.element('filename').textContent, 'C.png');
    assert.equal(h.state().encodedImage, RAW_C);
    assert.equal(h.state().loadingPhoto, false);
    assert.equal(h.element('estimate').disabled, false);
  }],
  ['a selected example invalidates an older pending upload', async () => {
    const h = makeHarness(); const pending = h.selectPhoto();
    h.selectExample(B);
    assert.equal(h.state().loadingPhoto, false);
    h.readers[0].complete(URL_B); await pending;
    assert.equal(h.state().selectedExample, B.id);
    assert.equal(h.state().encodedImage, null);
    assert.equal(h.element('preview').src, B.image_url);
    const inference = h.estimate();
    assert.deepEqual(h.requests[0].payload, {example_id: B.id});
    h.respond(0); await inference;
  }],
  ['an obsolete read error does not erase the current selection or show an error', async () => {
    const h = makeHarness(); const pending = h.selectPhoto();
    h.selectExample(B); h.readers[0].fail(); await pending;
    assert.equal(h.state().selectedExample, B.id);
    assert.equal(h.element('preview').src, B.image_url);
    assert.equal(h.element('error').textContent, '');
    assert.equal(h.element('estimate').disabled, false);
  }],
  ['a current read error leaves no previous selection available for submission', async () => {
    const h = makeHarness(); h.selectExample(A);
    const pending = h.selectPhoto(); h.readers[0].fail(); await pending;
    assert.equal(h.state().selectedExample, null);
    assert.equal(h.state().encodedImage, null);
    assert.equal(h.state().loadingPhoto, false);
    assert.equal(h.element('estimate').disabled, true);
    assert.ok(h.element('error').textContent.length > 0);
    await h.estimate(); assert.equal(h.requests.length, 0);
  }],
  ['selections are blocked during inference so the displayed photo stays paired', async () => {
    const h = makeHarness(); h.selectExample(A); const inference = h.estimate();
    h.selectExample(B); await h.selectPhoto();
    assert.equal(h.readers.length, 0);
    assert.equal(h.state().selectedExample, A.id);
    assert.equal(h.element('preview').src, A.image_url);
    assert.equal(h.requests.length, 1);
    h.respond(0); await inference;
    assert.equal(h.element('protein').textContent, '12.3');
    assert.equal(h.state().busy, false);
  }],
  ['an invalidated response cannot render a stale result', async () => {
    const h = makeHarness(); h.selectExample(A); const inference = h.estimate();
    // Fault injection represents a future navigation/reset invalidating an in-flight request.
    h.evaluate('selectionVersion += 1');
    h.respond(0, {protein: 77.7}); await inference;
    assert.equal(h.element('protein').textContent, '—');
    assert.ok(!h.element('interval').textContent.includes('3.0–21.0'));
    assert.equal(h.state().busy, false, 'the completed active request must release its busy state');
  }],
  ['invalidation while response JSON is pending also discards the stale result', async () => {
    const h = makeHarness(); h.selectExample(A); const inference = h.estimate();
    const body = deferred(); let jsonStarted = false;
    h.requests[0].response.resolve({ok: true, json: () => { jsonStarted = true; return body.promise; }});
    for (let i = 0; i < 3; i++) await Promise.resolve();
    assert.equal(jsonStarted, true, 'fetch must have resolved and response.json must now be pending');
    h.evaluate('selectionVersion += 1');
    body.resolve({nutrition: {protein: 88.8}});
    await inference;
    assert.equal(h.element('protein').textContent, '—');
    assert.equal(h.element('error').textContent, '');
    assert.equal(h.state().busy, false);
  }],
  ['an invalidated request error cannot replace the current status', async () => {
    const h = makeHarness(); h.selectExample(A); const inference = h.estimate();
    h.evaluate('selectionVersion += 1');
    h.element('status').textContent = 'New selection';
    h.respond(0, {fail: true}); await inference;
    assert.equal(h.element('status').textContent, 'New selection');
    assert.equal(h.element('error').textContent, '');
  }],
];

(async () => {
  let passed = 0;
  const results = [];
  for (const [name, test] of tests) {
    try { await test(); if (!jsonMode) console.log('PASS', name); results.push({name, status: 'passed'}); passed++; }
    catch (error) { console.error('FAIL', name); console.error(error.stack); results.push({name, status: 'failed', error: String(error)}); process.exitCode = 1; }
  }
  console.log(JSON.stringify({status: passed === tests.length ? 'passed' : 'failed', tests: tests.length, passed,
    harness: 'Actual inline web_ui.html script executed in Node vm; manually deferred FileReader and fetch',
    node_version: process.version, ui_sha256: crypto.createHash('sha256').update(html).digest('hex'), results}, null, 2));
})();
