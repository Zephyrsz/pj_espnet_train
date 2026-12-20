const byId = id => document.getElementById(id);
const form = byId('speech-form');
const input = byId('speech-text');
const sample = input.value;
const speed = byId('speed');
const seed = byId('seed');
const button = byId('generate');
const buttonText = button.querySelector('span');
const connection = byId('connection');
const track = byId('track');
const trackLabel = byId('track-label');
const player = byId('audio');
const download = byId('download');
const status = byId('result-status');
const error = byId('error');
const canvas = byId('waveform');
const ctx = canvas.getContext('2d');

let ready = false, pending = false, limit = 200, audioUrl, peaks;
const text = () => input.value.replace(/[\r\n\t]+/g, ' ').trim();

function updateForm() {
  const count = [...text()].length;
  byId('char-count').textContent = count + ' / ' + limit;
  input.setAttribute('aria-invalid', String(count > limit));
  button.disabled = !ready || pending || count === 0 || count > limit || !seed.validity.valid;
  byId('speed-value').textContent = Number(speed.value).toFixed(2) + '×';
}

function showError(message = '') {
  error.textContent = message;
  error.hidden = !message;
}

function paint() {
  const {width, height} = canvas;
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = '#d6e2d7';
  ctx.fillRect(0, height / 2 - 1, width, 2);
  if (!peaks) return;
  const span = width / peaks.length;
  const progress = player.duration > 0 ? player.currentTime / player.duration : 0;
  peaks.forEach((peak, i) => {
    const bar = Math.max(3, peak * (height - 24));
    ctx.fillStyle = i / peaks.length < progress ? '#19604a' : '#779b86';
    ctx.fillRect(i * span + span * .24, (height - bar) / 2, span * .52, bar);
  });
}

function wavePeaks(buffer) {
  // The native wrapper emits a 44-byte header followed by mono PCM16.
  const view = new DataView(buffer);
  const n = view.getUint32(40, true) / 2;
  if (n % 1 || n <= 0 || 44 + 2 * n !== view.byteLength) throw new Error('The WAV preview could not be read.');
  return Array.from({length: 84}, (_, i) => {
    let max = 0;
    for (let k = Math.floor(i * n / 84); k < Math.floor((i + 1) * n / 84); k++)
      max = Math.max(max, Math.abs(view.getInt16(44 + 2 * k, true)) / 32768);
    return max;
  });
}

function showAudio(blob, waveform) {
  if (audioUrl) URL.revokeObjectURL(audioUrl);
  audioUrl = URL.createObjectURL(blob);
  player.src = download.href = audioUrl;
  player.hidden = download.hidden = false;
  track.dataset.state = 'ready';
  trackLabel.hidden = true;
  peaks = waveform;
  paint();
}

async function connect() {
  try {
    const response = await fetch('/api/health');
    if (!response.ok) throw new Error('Service unavailable');
    const info = await response.json();
    limit = info.maxCharacters;
    byId('voice').textContent = info.voice.charAt(0).toUpperCase() + info.voice.slice(1);
    byId('version').textContent = info.version;
    connection.dataset.state = 'ready';
    connection.textContent = 'On this Mac';
    ready = true;
  } catch {
    connection.dataset.state = 'error';
    connection.textContent = 'Disconnected';
    showError('The local service is unavailable. Start the service and reload this page.');
  }
  updateForm();
}

form.addEventListener('input', () => {
  if (ready && !pending) showError();
  updateForm();
});
byId('example').addEventListener('click', () => {
  input.value = sample;
  if (ready && !pending) showError();
  updateForm();
  input.focus();
});
form.addEventListener('submit', async event => {
  event.preventDefault();
  if (button.disabled) return;
  showError();
  pending = true;
  updateForm();
  player.pause();
  buttonText.textContent = 'Generating…';
  status.textContent = 'Generating speech…';
  track.dataset.state = 'loading';
  trackLabel.hidden = true;
  try {
    const response = await fetch('/api/synthesize', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text: text(), speed: Number(speed.value), seed: seed.valueAsNumber}),
    });
    if (!response.ok) throw new Error((await response.json()).error);
    const blob = await response.blob();
    showAudio(blob, wavePeaks(await blob.arrayBuffer()));
    status.textContent = 'Audio ready';
  } catch (failure) {
    showError(failure instanceof TypeError ? 'Cannot reach the local service. Try again.' : failure.message);
    status.textContent = '';
    track.dataset.state = peaks ? 'ready' : 'empty';
    trackLabel.hidden = Boolean(peaks);
  } finally {
    pending = false;
    buttonText.textContent = 'Generate speech';
    updateForm();
  }
});
for (const name of ['timeupdate', 'loadedmetadata', 'seeking', 'ended']) player.addEventListener(name, paint);
player.addEventListener('error', () => showError('The browser could not play the audio. Try downloading the WAV.'));
paint();
updateForm();
connect();
