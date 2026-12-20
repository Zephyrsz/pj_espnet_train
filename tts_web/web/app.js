'use strict';
const $ = (id) => document.getElementById(id);
const examples = {
  daily: '今日は良い天気ですね。少し散歩に出かけませんか。',
  numbers: '十一月五日、木曜日。午前九時三十分に、駅の東口で待ち合わせましょう。料金は千二百八十円です。',
  loanwords: 'コンピューターのソフトウェアをアップデートしてから、コーヒーを飲みながらニュースを確認しました。'
};
let experiments = [], models = {a: [], b: []}, compactChoices = [], running = false, loading = false, exporting = false, timer = null;
const selectionKey = 'tts-comparison-selection-v1';
let firstLoad = true;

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

function selection(slot) {
  return {experiment: $(`experiment-${slot}`).value, version: $(`version-${slot}`).value};
}

function saveSelection() {
  try { localStorage.setItem(selectionKey, JSON.stringify({a: selection('a'), b: selection('b')})); } catch {}
}

function controls() {
  const busy = running || loading || exporting;
  $('compare').disabled = busy || !models.a.length || !models.b.length;
  $('single').disabled = busy || !models.a.length;
  $('refresh').disabled = busy;
  $('load-directory').disabled = busy;
  ['compact-source', 'compact-path', 'compact-id', 'compact-submit'].forEach(id => { $(id).disabled = busy; });
  const sourceA = models.a.find(m => m.id === $('version-a').value);
  $('compact-use-a').disabled = busy || !sourceA || sourceA.source_layout !== 'package' || sourceA.weights_format === 'espnet-vits-text-inference-fp32-v1';
  $('compact-form').setAttribute('aria-busy', String(exporting));
  ['directory-path', 'directory-label', 'directory-config', 'directory-tokens', 'text', 'seed', 'speed', 'noise', 'duration-noise'].forEach(id => { $(id).disabled = busy; });
  ['a', 'b'].forEach(slot => {
    $(`experiment-${slot}`).disabled = busy || !experiments.some(e => e.status === 'ready');
    $(`version-${slot}`).disabled = busy || !models[slot].length;
  });
  document.querySelectorAll('[data-example]').forEach(el => { el.disabled = busy; });
  $('synthesis-form').setAttribute('aria-busy', String(busy));
}

function describeModel(model) {
  const parts = [];
  if (model.epoch != null) parts.push(`epoch ${model.epoch}`);
  if (model.steps) parts.push(`${model.steps.toLocaleString()} 次更新${model.steps_derived ? '（按配置推算）' : ''}`);
  if (model.model_bytes) parts.push(`${(model.model_bytes / 1000000).toFixed(1)} MB`);
  parts.push(model.weights_format === 'espnet-vits-text-inference-fp32-v1' ? '精简 FP32' : '完整权重');
  parts.push(`SHA ${model.files['model.pth'].slice(0, 12)}`);
  return parts.join(' · ');
}

function updateModel(slot) {
  const model = models[slot].find(m => m.id === $(`version-${slot}`).value);
  $(`model-${slot}`).textContent = model ? describeModel(model) : '没有可用快照，请加载完整的模型包或训练目录。';
  const experiment = experiments.find(e => e.id === $(`experiment-${slot}`).value);
  $(`source-${slot}`).textContent = experiment ? experiment.path : '';
}

async function loadModels(slot, previousVersion) {
  const experiment = $(`experiment-${slot}`).value;
  models[slot] = [];
  const select = $(`version-${slot}`); select.replaceChildren();
  if (experiment) {
    const data = await api(`/api/models?experiment=${encodeURIComponent(experiment)}`);
    models[slot] = data.models;
  }
  models[slot].forEach(model => {
    const option = node('option', model.label); option.value = model.id; select.append(option);
  });
  if (models[slot].some(m => m.id === previousVersion)) select.value = previousVersion;
  else if (models[slot].length) select.value = (slot === 'a' ? models[slot][models[slot].length - 1] : models[slot][0]).id;
  else { const option = node('option', '没有可用快照'); option.value = ''; select.append(option); }
  updateModel(slot);
}

async function refreshModels(preferred) {
  if (running || loading || exporting) return;
  loading = true; controls();
  let previous = {a: selection('a'), b: selection('b')};
  if (firstLoad) {
    try { previous = JSON.parse(localStorage.getItem(selectionKey)) || previous; } catch {}
    firstLoad = false;
  }
  if (preferred) previous = typeof preferred === 'string' ? {a: {experiment: preferred}, b: {experiment: preferred}} : preferred;
  try {
    const data = await api('/api/experiments'); experiments = data.experiments;
    ['a', 'b'].forEach(slot => {
      const select = $(`experiment-${slot}`); select.replaceChildren();
      experiments.forEach(experiment => {
        const option = node('option', `${experiment.label} · ${experiment.snapshot_count} 个快照${experiment.status === 'unavailable' ? ' · 不可用' : ''}`);
        option.value = experiment.id; option.disabled = experiment.status !== 'ready';
        select.append(option);
      });
      const wanted = previous[slot]?.experiment;
      const chosen = experiments.find(e => e.id === wanted && e.status === 'ready') ||
        experiments.find(e => e.id === data.default_experiment && e.status === 'ready') ||
        experiments.find(e => e.status === 'ready');
      select.value = chosen ? chosen.id : '';
    });
    await Promise.all(['a', 'b'].map(slot => loadModels(slot, previous[slot]?.version)));
    await refreshCompactChoices();
    $('directory-summary').textContent = `${experiments.filter(e => e.status === 'ready').length} 个目录可用`;
    const unavailable = experiments.filter(e => e.status === 'unavailable');
    $('directory-warnings').textContent = unavailable.map(e => `${e.label}：${e.error}`).join('；');
    $('directory-warnings').hidden = !unavailable.length;
    $('progress').textContent = `A ${models.a.length} 个快照 · B ${models.b.length} 个快照 · CPU 串行合成`;
    saveSelection();
  } finally { loading = false; controls(); }
}

async function changeExperiment(slot) {
  if (running || loading || exporting) return;
  loading = true; controls();
  try { await loadModels(slot); saveSelection(); }
  finally { loading = false; controls(); }
}

async function mountDirectory(event) {
  event.preventDefault();
  if (running || loading || exporting || !$('directory-form').reportValidity()) return;
  $('directory-error').hidden = true;
  loading = true; controls();
  $('directory-status').textContent = '正在检查目录、配置与快照完整性…';
  try {
    const payload = {path: $('directory-path').value.trim()};
    [['label', 'directory-label'], ['config', 'directory-config'], ['tokens', 'directory-tokens']].forEach(([name, id]) => {
      if ($(id).value.trim()) payload[name] = $(id).value.trim();
    });
    const {experiment} = await api('/api/experiments', payload);
    loading = false;
    await refreshModels(experiment.id);
    const mounted = experiments.find(e => e.id === experiment.id);
    $('directory-status').textContent = mounted?.status === 'ready' ?
      `已加载 ${mounted.label} · ${mounted.snapshot_count} 个快照` : '目录已登记，当前没有可用快照。';
  } catch (error) {
    $('directory-error').textContent = error.message; $('directory-error').hidden = false;
    $('directory-status').textContent = '目录加载失败，请检查路径和配套文件。';
  } finally { loading = false; controls(); }
}

function renderResult(slot, run) {
  const target = $(`result-${slot}`);
  target.replaceChildren(node('h3', `${slot.toUpperCase()} · ${run.label}`), node('p', run.text, 'utterance'), audio(run));
  const metrics = node('div', undefined, 'metrics');
  [`合成 ${run.elapsed_seconds.toFixed(2)} s`, `音频 ${run.duration_seconds.toFixed(2)} s`, `RTF ${run.rtf.toFixed(3)}`, `加载/预热 ${run.load_and_warmup_seconds.toFixed(2)} s`].forEach(text => metrics.append(node('span', text)));
  const links = node('div', undefined, 'result-links'); links.append(download(run), download(run, true));
  target.insertBefore(node('p', run.experiment_label || '本地模型库', 'experiment-name'), target.children[1]);
  target.append(metrics, links, node('p', `CPU ${run.threads} 线程 · seed ${run.params.seed} · SHA ${run.model_sha256.slice(0, 16)}`, 'provenance'));
}

async function refreshHistory() {
  const data = await api('/api/runs');
  $('history-body').replaceChildren();
  $('history-empty').hidden = data.runs.length > 0;
  $('history-table').hidden = data.runs.length === 0;
  for (const run of data.runs) {
    const tr = node('tr'), version = node('td', run.label);
    version.append(node('small', run.experiment_label || '本地模型库'));
    version.append(node('small', new Date(run.created_at).toLocaleString('zh-CN', {hour12: false})));
    const player = node('td'); player.append(audio(run));
    const links = node('td'); links.append(download(run));
    tr.append(version, node('td', run.text), player, node('td', run.rtf.toFixed(3)), links);
    $('history-body').append(tr);
  }
}

function showError(error) { $('error').textContent = error.message; $('error').hidden = false; }

function previewCompact() {
  const source = $('compact-path').value.trim().replace(/\/+$/, '');
  const name = source.slice(source.lastIndexOf('/') + 1);
  const id = $('compact-id').value.trim() || `${name.slice(0, 53)}-infer-fp32`;
  $('compact-output').textContent = source ? `保存到：${source.slice(0, source.lastIndexOf('/') + 1)}${id}/` : '选择快照后显示保存位置。';
}

async function refreshCompactChoices() {
  const current = $('compact-path').value.trim().replace(/\/+$/, '');
  const select = $('compact-source');
  select.replaceChildren(node('option', '从已加载目录选择快照，或在下方填写路径'));
  select.options[0].value = '';
  compactChoices = [];
  const groups = await Promise.all(experiments.filter(e => e.status === 'ready').map(async e => {
    try { return {experiment: e, models: (await api(`/api/models?experiment=${encodeURIComponent(e.id)}`)).models}; }
    catch { return {experiment: e, models: []}; }
  }));
  groups.forEach(group => {
    const eligible = group.models.filter(m => m.source_layout === 'package' && m.weights_format !== 'espnet-vits-text-inference-fp32-v1');
    if (!eligible.length) return;
    const optgroup = document.createElement('optgroup'); optgroup.label = group.experiment.label;
    eligible.forEach(model => {
      const index = compactChoices.push(model) - 1;
      const option = node('option', `${model.label} · ${(model.model_bytes / 1000000).toFixed(1)} MB`);
      option.value = String(index); optgroup.append(option);
      if (model.source_path === current) option.selected = true;
    });
    select.append(optgroup);
  });
}

function useCompactSource(model) {
  if (!model) return;
  $('compact-path').value = model.source_path;
  const index = compactChoices.findIndex(m => m.source_path === model.source_path);
  $('compact-source').value = index < 0 ? '' : String(index);
  $('compact-id').value = '';
  $('compact-error').hidden = true;
  $('compact-status').textContent = '';
  previewCompact();
}

async function generateCompact(event) {
  event.preventDefault();
  if (running || loading || exporting || !$('compact-form').reportValidity()) return;
  $('compact-error').hidden = true;
  const payload = {path: $('compact-path').value.trim()};
  if ($('compact-id').value.trim()) payload.id = $('compact-id').value.trim();
  exporting = true; controls();
  $('compact-status').textContent = '正在校验并生成精简模型，请等待完成…';
  let data;
  try {
    data = await api('/api/compact', payload);
    const stats = data.statistics;
    $('compact-status').textContent = `已保存：${data.destination} · ${(stats.source_bytes / 1000000).toFixed(1)} → ${(stats.inference_bytes / 1000000).toFixed(1)} MB，减少 ${(stats.reduction_fraction * 100).toFixed(1)}%。${data.catalog_warning || '正在刷新对照列表…'}`;
  } catch (error) {
    $('compact-error').textContent = error.message; $('compact-error').hidden = false;
    $('compact-status').textContent = '未生成新版本；请检查模型包或更换输出目录名。';
  } finally { exporting = false; controls(); }
  if (data) {
    try {
      await refreshModels(data.comparison ? {a: data.comparison.source, b: data.comparison.compact} : undefined);
      if (data.comparison) $('compact-status').textContent = `已保存：${data.destination} · ${(data.statistics.inference_bytes / 1000000).toFixed(1)} MB。列表已刷新，A 为原版、B 为精简版，可生成对照。`;
    } catch (error) {
      $('compact-error').textContent = `模型已保存到 ${data.destination}，列表刷新失败：${error.message}。请点击“刷新目录与快照”。`;
      $('compact-error').hidden = false;
    }
  }
}

async function generate(compare) {
  if (running || loading || exporting || !$('synthesis-form').reportValidity()) return;
  $('error').hidden = true;
  if (compare && $('experiment-a').value === $('experiment-b').value && $('version-a').value === $('version-b').value) {
    showError(new Error('请选择不同快照或不同训练目录，再生成 A/B 对照。')); return;
  }
  const payload = {text: $('text').value.trim(), seed: Number($('seed').value), speed: Number($('speed').value),
                   noise_scale: Number($('noise').value), noise_scale_dur: Number($('duration-noise').value)};
  const selections = {a: selection('a'), b: selection('b')};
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
      try { renderResult(slot, await api('/api/synthesize', {...payload, experiment: selections[slot].experiment, version: selections[slot].version})); }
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
  } catch { $('connection').textContent = '服务未连接 · 检查本地服务进程'; }
}

$('text').addEventListener('input', updateCount);
document.querySelectorAll('[data-example]').forEach(el => el.addEventListener('click', () => { $('text').value = examples[el.dataset.example]; updateCount(); }));
['a', 'b'].forEach(slot => {
  $(`version-${slot}`).addEventListener('change', () => { updateModel(slot); saveSelection(); controls(); });
  $(`experiment-${slot}`).addEventListener('change', () => changeExperiment(slot).catch(showError));
});
$('directory-form').addEventListener('submit', event => mountDirectory(event).catch(showError));
$('compact-source').addEventListener('change', () => { if ($('compact-source').value !== '') useCompactSource(compactChoices[Number($('compact-source').value)]); });
$('compact-path').addEventListener('input', () => { $('compact-source').value = ''; previewCompact(); });
$('compact-id').addEventListener('input', previewCompact);
$('compact-use-a').addEventListener('click', () => useCompactSource(models.a.find(m => m.id === $('version-a').value)));
$('compact-form').addEventListener('submit', event => generateCompact(event).catch(showError));
$('synthesis-form').addEventListener('submit', event => { event.preventDefault(); generate(true); });
$('single').addEventListener('click', () => generate(false));
$('refresh').addEventListener('click', () => refreshModels().catch(showError));
$('refresh-history').addEventListener('click', () => refreshHistory().catch(showError));
updateCount();
Promise.all([refreshModels(), refreshHistory(), health()]).catch(showError);
setInterval(health, 5000);
