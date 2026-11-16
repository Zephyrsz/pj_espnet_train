'use strict';
const $ = (id) => document.getElementById(id);
const examples = {
  daily: '今日は良い天気ですね。少し散歩に出かけませんか。',
  numbers: '十一月五日、木曜日。午前九時三十分に、駅の東口で待ち合わせましょう。料金は千二百八十円です。',
  loanwords: 'コンピューターのソフトウェアをアップデートしてから、コーヒーを飲みながらニュースを確認しました。'
};
let models = [], running = false, timer = null;

async function api(path, body) {
  const response = await fetch(path, body === undefined ? {cache: 'no-store'} : {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `请求失败 (${response.status})`);
  return data;
}

function node(tag, text, className) {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (className) el.className = className;
  return el;
}

function download(run, metadata = false) {
  const link = node('a', metadata ? '参数 JSON' : '下载 WAV');
  link.href = metadata ? run.metadata_url : run.audio_url;
  link.download = `${run.version}-${run.id.slice(0, 8)}.${metadata ? 'json' : 'wav'}`;
  return link;
}

function audio(run) {
  const player = node('audio');
  player.controls = true; player.preload = 'metadata'; player.src = run.audio_url;
  player.setAttribute('aria-label', `${run.label} 试听音频`);
  player.addEventListener('play', () => {
    document.querySelectorAll('audio').forEach(other => { if (other !== player) other.pause(); });
  });
  return player;
}

function updateCount() {
  $('text-count').textContent = `${Array.from($('text').value).length} / 200`;
}

function controls() {
  $('compare').disabled = running || models.length < 2;
  $('single').disabled = running || models.length < 1;
  $('refresh').disabled = running;
  ['version-a', 'version-b', 'text', 'seed', 'speed', 'noise', 'duration-noise'].forEach(id => {
    $(id).disabled = running || (id.startsWith('version-') && models.length === 0);
  });
  document.querySelectorAll('[data-example]').forEach(el => { el.disabled = running; });
  $('synthesis-form').setAttribute('aria-busy', String(running));
}

function updateModel(slot) {
  const model = models.find(m => m.id === $(`version-${slot}`).value);
  if (model) $(`model-${slot}`).textContent = `${model.steps.toLocaleString()} 次更新 · ${model.token_count || '—'} tokens · SHA ${model.files['model.pth'].slice(0, 12)}`;
}

async function refreshModels() {
  const previous = [$('version-a').value, $('version-b').value];
  const data = await api('/api/models'); models = data.models;
  ['a', 'b'].forEach((slot, index) => {
    const select = $(`version-${slot}`); select.replaceChildren();
    models.forEach(model => { const option = node('option', model.label); option.value = model.id; select.append(option); });
    const defaultVersion = index === 0 ? (models.find(m => m.steps === 100000) || models[models.length - 1]) : models[0];
    if (models.some(m => m.id === previous[index])) select.value = previous[index];
    else if (defaultVersion) select.value = defaultVersion.id;
    if (!models.length) { const option = node('option', '尚未导入模型版本'); option.value = ''; select.append(option); }
    updateModel(slot);
  });
  if (!running) $('progress').textContent = models.length ? `已导入 ${models.length} 个固定版本 · CPU 串行合成` : '请先使用 CLI 导入训练快照。';
  controls();
}

function renderResult(slot, run) {
  const target = $(`result-${slot}`);
  target.replaceChildren(node('h3', `${slot.toUpperCase()} · ${run.label}`), node('p', run.text, 'utterance'), audio(run));
  const metrics = node('div', undefined, 'metrics');
  [`合成 ${run.elapsed_seconds.toFixed(2)} s`, `音频 ${run.duration_seconds.toFixed(2)} s`, `RTF ${run.rtf.toFixed(3)}`, `加载/预热 ${run.load_and_warmup_seconds.toFixed(2)} s`].forEach(text => metrics.append(node('span', text)));
  const links = node('div', undefined, 'result-links'); links.append(download(run), download(run, true));
  target.append(metrics, links, node('p', `CPU ${run.threads} 线程 · seed ${run.params.seed} · SHA ${run.model_sha256.slice(0, 16)}`, 'provenance'));
}

async function refreshHistory() {
  const data = await api('/api/runs');
  $('history-body').replaceChildren();
  $('history-empty').hidden = data.runs.length > 0;
  $('history-table').hidden = data.runs.length === 0;
  for (const run of data.runs) {
    const tr = node('tr'), version = node('td', run.label);
    version.append(node('small', new Date(run.created_at).toLocaleString('zh-CN', {hour12: false})));
    const player = node('td'); player.append(audio(run));
    const links = node('td'); links.append(download(run));
    tr.append(version, node('td', run.text), player, node('td', run.rtf.toFixed(3)), links);
    $('history-body').append(tr);
  }
}

function showError(error) { $('error').textContent = error.message; $('error').hidden = false; }

async function generate(compare) {
  if (running || !$('synthesis-form').reportValidity()) return;
  $('error').hidden = true;
  if (compare && $('version-a').value === $('version-b').value) {
    showError(new Error('请选择两个不同版本，再生成 A/B 对照。')); return;
  }
  const payload = {text: $('text').value.trim(), seed: Number($('seed').value), speed: Number($('speed').value),
                   noise_scale: Number($('noise').value), noise_scale_dur: Number($('duration-noise').value)};
  const versions = {a: $('version-a').value, b: $('version-b').value};
  const slots = compare ? ['a', 'b'] : ['a'];
  for (const slot of slots) {
    $(`result-${slot}`).replaceChildren(node('h3', `${slot.toUpperCase()} · 待生成`),
      node('p', '正在等待本次音频，完成后可播放。', 'empty'));
  }
  if (!compare) { $('result-b').replaceChildren(node('h3', 'B · 对照版本'), node('p', '本次只生成 A。选择另一版本后可生成 A/B 对照。', 'empty')); }
  running = true; controls();
  try {
    for (const slot of slots) {
      const started = performance.now();
      const update = () => { $('progress').textContent = `正在生成 ${slot.toUpperCase()} · ${((performance.now() - started) / 1000).toFixed(0)} s（切换版本含加载与预热）`; };
      update(); timer = setInterval(update, 1000);
      try { renderResult(slot, await api('/api/synthesize', {...payload, version: versions[slot]})); }
      finally { clearInterval(timer); timer = null; }
    }
    $('progress').textContent = compare ? 'A/B 已生成，请对照试听。' : 'A 已生成，可以播放或下载。';
  } catch (error) { showError(error); $('progress').textContent = '本次合成未全部完成；已生成的音频会保留。'; }
  finally {
    running = false; controls();
    try { await refreshHistory(); } catch (error) { showError(error); }
    health();
  }
}

async function health() {
  try {
    const data = await api('/api/health');
    const busy = data.activity.state !== 'idle';
    $('connection').textContent = `CPU · ${data.threads} 线程 · ${busy ? '正在处理任务' : '服务已连接'}`;
  } catch { $('connection').textContent = '服务未连接 · 检查服务与 SSH 隧道'; }
}

$('text').addEventListener('input', updateCount);
document.querySelectorAll('[data-example]').forEach(el => el.addEventListener('click', () => { $('text').value = examples[el.dataset.example]; updateCount(); }));
['a', 'b'].forEach(slot => $(`version-${slot}`).addEventListener('change', () => updateModel(slot)));
$('synthesis-form').addEventListener('submit', event => { event.preventDefault(); generate(true); });
$('single').addEventListener('click', () => generate(false));
$('refresh').addEventListener('click', () => refreshModels().catch(showError));
$('refresh-history').addEventListener('click', () => refreshHistory().catch(showError));
updateCount();
Promise.all([refreshModels(), refreshHistory(), health()]).catch(showError);
setInterval(health, 5000);
