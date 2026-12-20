import { execFile } from 'node:child_process';
import { constants } from 'node:fs';
import { access, mkdtemp, readFile, rm } from 'node:fs/promises';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { promisify } from 'node:util';

const execute = promisify(execFile);
const here = dirname(fileURLToPath(import.meta.url));
const defaults = resolve(here, '../dist/jingshanghe-macos');
const local = '127.0.0.1';
const maxBody = 8192;
const assets = {
  '/': ['index.html', 'text/html; charset=utf-8'],
  '/style.css': ['style.css', 'text/css; charset=utf-8'],
  '/app.js': ['app.js', 'text/javascript; charset=utf-8'],
  '/icons.svg': ['icons.svg', 'image/svg+xml'],
};

class RequestError extends Error {
  constructor(status, message) { super(message); this.status = status; }
}

export async function loadConfig({ TTS_RUNTIME, TTS_MODEL } = process.env) {
  const runtime = resolve(TTS_RUNTIME || join(defaults, 'runtime-macos-arm64/tts-synthesize'));
  const model = resolve(TTS_MODEL || join(defaults, 'jingshanghe-600000-onnx-fp32'));
  const files = Object.fromEntries(await Promise.all(Object.entries(assets).map(async ([url, [file, type]]) =>
    [url, { body: await readFile(join(here, 'web', file)), type }])));
  let manifest;
  try {
    await access(runtime, constants.X_OK);
    manifest = JSON.parse(await readFile(join(model, 'manifest.json'), 'utf8'));
  } catch (error) {
    throw new Error('Cannot read the ONNX model or executable. Set TTS_MODEL and TTS_RUNTIME to the unpacked paths.', { cause: error });
  }
  if (manifest.variant?.format !== 'onnx' || manifest.graph_contract !== 'espnet-vits-split-v1' ||
      manifest.locale !== 'ja-JP' || manifest.audio?.sample_rate !== 22050 || manifest.limits?.text_codepoints !== 200 ||
      typeof manifest.voice_id !== 'string' || typeof manifest.model_version !== 'string') {
    throw new Error('The selected model is incompatible with this service.');
  }
  return { runtime, model, files, info: {
    voice: manifest.voice_id, version: manifest.model_version, locale: manifest.locale,
    backend: 'ONNX Runtime', sampleRate: manifest.audio.sample_rate, maxCharacters: manifest.limits.text_codepoints,
  }};
}

function send(res, status, type, body, headers) {
  res.writeHead(status, { 'Content-Type': type, 'Content-Length': Buffer.byteLength(body), ...headers });
  res.end(body);
}

function sendJson(res, status, data, headers) {
  send(res, status, 'application/json; charset=utf-8', JSON.stringify(data), headers);
}

async function parseInput(req, maxCharacters) {
  if (req.headers['content-type']?.split(';')[0].trim().toLowerCase() !== 'application/json')
    throw new RequestError(415, 'Send an application/json request.');
  const chunks = [];
  let size = 0;
  if (Number(req.headers['content-length']) > maxBody) throw new RequestError(413, 'The request is too large.');
  for await (const chunk of req.iterator({ destroyOnReturn: false })) {
    size += chunk.length;
    if (size > maxBody) throw new RequestError(413, 'The request is too large.');
    chunks.push(chunk);
  }
  let data;
  try { data = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(Buffer.concat(chunks))); }
  catch { throw new RequestError(400, 'The request is not valid UTF-8 JSON.'); }
  if (!data || typeof data !== 'object' || Array.isArray(data)) throw new RequestError(400, 'Expected a JSON object.');
  const { text, speed = 1, seed = 777 } = data;
  if (typeof text !== 'string' || !text.trim() || [...text].length > maxCharacters)
    throw new RequestError(400, 'Enter 1 to ' + maxCharacters + ' characters of Japanese text.');
  if (/[\p{Cc}\p{Cf}\p{Cs}]/u.test(text))
    throw new RequestError(400, 'Use spaces in place of line breaks or other control characters.');
  if (!Number.isFinite(speed) || speed < .7 || speed > 1.3)
    throw new RequestError(400, 'Speed must be between 0.70 and 1.30.');
  if (!Number.isInteger(seed) || seed < 0 || seed > 2147483647)
    throw new RequestError(400, 'Seed must be a whole number between 0 and 2147483647.');
  return { text, speed, seed };
}

async function synthesize(config, { text, speed, seed }, signal) {
  const folder = await mkdtemp(join(tmpdir(), 'local-tts-'));
  const output = join(folder, 'speech.wav');
  try {
    try {
      await execute(config.runtime, [config.model, text, output, String(speed), String(seed)], {
        env: { PATH: '/usr/bin:/bin' }, timeout: 45_000, maxBuffer: 256 * 1024,
        signal, killSignal: 'SIGKILL',
      });
    } catch (error) {
      if (signal.aborted) throw error;
      const reason = error.stderr || '';
      if (/no speakable/.test(reason)) throw new RequestError(422, 'The text has no speakable content.');
      if (/exceeds .*limit|exceeds 2048 frames/.test(reason))
        throw new RequestError(422, 'The generated speech is too long. Try a shorter sentence.');
      if (error.killed) throw new RequestError(504, 'Synthesis took too long. Try a shorter sentence.');
      throw error;
    }
    const wav = await readFile(output);
    if (wav.length <= 44 || wav.toString('ascii', 0, 4) !== 'RIFF' || wav.toString('ascii', 8, 12) !== 'WAVE')
      throw new Error('The native runtime did not return a WAV file.');
    return wav;
  } finally {
    await rm(folder, { recursive: true, force: true });
  }
}

export function createTtsServer(config) {
  let active = false;
  return createServer({ requestTimeout: 15_000, headersTimeout: 10_000 }, async (req, res) => {
    res.setHeader('Cache-Control', 'no-store');
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Content-Security-Policy',
      "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; connect-src 'self'; media-src blob:; base-uri 'none'; frame-ancestors 'none'; form-action 'self'");
    let requestSlot = false;
    try {
      const port = req.socket.localPort;
      const host = req.headers.host;
      if (host !== local + ':' + port && host !== 'localhost:' + port)
        throw new RequestError(403, 'Use the local service URL.');
      if (req.headers.origin && req.headers.origin !== 'http://' + host)
        throw new RequestError(403, 'This service accepts requests from its own page only.');

      if (req.method === 'GET' && Object.hasOwn(config.files, req.url)) {
        const { body, type } = config.files[req.url];
        return send(res, 200, type, body);
      }
      if (req.method === 'GET' && req.url === '/api/health')
        return sendJson(res, 200, { ...config.info, busy: active });
      if (req.url !== '/api/synthesize') throw new RequestError(404, 'Not found.');
      if (req.method !== 'POST') {
        res.setHeader('Allow', 'POST');
        throw new RequestError(405, 'Use POST for synthesis.');
      }

      const input = await parseInput(req, config.info.maxCharacters);
      if (active) {
        res.setHeader('Retry-After', '1');
        throw new RequestError(503, 'The voice is busy. Try again in a moment.');
      }
      active = requestSlot = true;
      const abort = new AbortController();
      res.once('close', () => { if (!res.writableEnded) abort.abort(); });
      const wav = await synthesize(config, input, abort.signal);
      send(res, 200, 'audio/wav', wav, { 'Content-Disposition': 'inline; filename="jingshanghe.wav"' });
    } catch (error) {
      if (res.destroyed || res.headersSent) return;
      const expected = error instanceof RequestError;
      if (!expected) console.error('Synthesis failed:', error.code || error.name);
      sendJson(res, expected ? error.status : 500,
        { error: expected ? error.message : 'Synthesis failed. Check that the local runtime and model are intact.' },
        req.complete ? undefined : { Connection: 'close' });
    } finally {
      if (requestSlot) active = false;
    }
  });
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  try {
    const port = Number(process.env.PORT ?? '8788');
    if (!Number.isInteger(port) || port < 1024 || port > 65535)
      throw new Error('PORT must be a whole number between 1024 and 65535.');
    const server = createTtsServer(await loadConfig());
    server.on('error', error => {
      console.error(error.code === 'EADDRINUSE' ? 'Port is busy. Choose a different PORT.' : error.message);
      process.exitCode = 1;
    });
    server.listen(port, local, () => console.log('Local TTS: http://' + local + ':' + port));
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}
