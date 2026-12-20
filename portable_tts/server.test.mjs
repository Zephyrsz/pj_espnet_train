import assert from 'node:assert/strict';
import { once } from 'node:events';
import { after, before, test } from 'node:test';
import { createTtsServer, loadConfig } from './server.mjs';

let server, url;
before(async () => {
  server = createTtsServer(await loadConfig());
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  url = 'http://127.0.0.1:' + server.address().port;
});
after(async () => {
  if (server?.listening) {
    server.close();
    await once(server, 'close');
  }
});

const post = (body, headers = {}) => fetch(url + '/api/synthesize', {
  method: 'POST', headers: { 'Content-Type': 'application/json', ...headers },
  body: JSON.stringify(body),
});

test('serves the editor and identifies the installed ONNX model', async () => {
  const page = await fetch(url);
  assert.equal(page.status, 200);
  assert.match(await page.text(), /id="speech-form"/);
  const model = await (await fetch(url + '/api/health')).json();
  assert.deepEqual([model.voice, model.backend, model.sampleRate], ['jingshanghe', 'ONNX Runtime', 22050]);
});

test('uses the native ONNX model to synthesize PCM16 WAV from Japanese text', async () => {
  const response = await post({text: 'こんにちは。', speed: 1, seed: 777});
  assert.equal(response.status, 200);
  assert.equal(response.headers.get('content-type'), 'audio/wav');
  const wav = Buffer.from(await response.arrayBuffer());
  assert.equal(wav.toString('ascii', 0, 4), 'RIFF');
  assert.equal(wav.readUInt16LE(22), 1);
  assert.equal(wav.readUInt32LE(24), 22050);
  assert.equal(wav.readUInt16LE(34), 16);
  assert.ok(wav.length > 20_000);
  assert.equal(wav.readUInt32LE(40), wav.length - 44);
  assert.ok(wav.subarray(44).some(value => value !== 0));
});

test('rejects invalid input without generating audio', async () => {
  for (const body of [{text: ' '}, {text: 'あ'.repeat(201)}, {text: 'こんにちは', speed: 9}, {text: 'こんにちは', seed: -1}]) {
    const response = await post(body);
    assert.equal(response.status, 400);
    assert.ok((await response.json()).error);
  }
  const punct = await post({text: '。'});
  assert.equal(punct.status, 422);
  assert.match((await punct.json()).error, /speakable/i);
});

test('does not accept synthesis requests from another origin', async () => {
  const response = await post({text: 'こんにちは。'}, {Origin: 'https://example.org'});
  assert.equal(response.status, 403);
});
