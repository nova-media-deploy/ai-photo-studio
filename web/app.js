/* AI Professional Photo Studio — client */
const $ = s => document.querySelector(s);
const $$ = s => Array.from(document.querySelectorAll(s));

const S = {
  status: null, presets: null, imageId: null, meta: null, analysis: null, report: null,
  mode: 'realistic', params: {}, version: null, compare: true, zoom: 1, panX: 0, panY: 0,
  brushOn: false, aspect: 'original', expand: false, busy: false, lastResultUrl: null,
  studioPresets: null, studioPreset: null,
};

const SLIDERS = {
  light: [
    ['exposure', -2, 2, 0.01, v => (v > 0 ? '+' : '') + v.toFixed(2) + ' EV'],
    ['contrast', -0.4, 0.4, 0.01, v => Math.round(v * 250)],
    ['highlights', -1, 1, 0.01, v => Math.round(v * 100)],
    ['shadows', -1, 1, 0.01, v => Math.round(v * 100)],
    ['whites', -1, 1, 0.01, v => Math.round(v * 100)],
    ['blacks', -1, 1, 0.01, v => Math.round(v * 100)],
  ],
  color: [
    ['temp', -1, 1, 0.01, v => Math.round(v * 100)],
    ['tint', -1, 1, 0.01, v => Math.round(v * 100)],
    ['vibrance', 0, 1, 0.01, v => Math.round(v * 100)],
    ['saturation', 0.4, 1.6, 0.01, v => Math.round(v * 100)],
  ],
  detail: [
    ['texture', -0.5, 1.2, 0.01, v => Math.round(v * 100)],
    ['clarity', -0.5, 1.2, 0.01, v => Math.round(v * 100)],
    ['dehaze', 0, 1, 0.01, v => Math.round(v * 100)],
    ['sharpen', 0, 1.5, 0.01, v => Math.round(v * 100)],
    ['nr', 0, 1, 0.01, v => Math.round(v * 100)],
    ['vignette', -0.6, 0.6, 0.01, v => Math.round(v * 100)],
    ['grain', 0, 1, 0.01, v => Math.round(v * 100)],
  ],
  portrait: [
    ['skin_smooth', 0, 1, 0.01, v => Math.round(v * 100)],
    ['face_light', 0, 1, 0.01, v => Math.round(v * 100)],
    ['face_detail', 0, 1, 0.01, v => Math.round(v * 100)],
  ],
  bg: [
    ['blur_bg', 0, 1, 0.01, v => Math.round(v * 100)],
    ['bg_exposure', -1, 1, 0.01, v => Math.round(v * 100)],
    ['bg_temp', -1, 1, 0.01, v => Math.round(v * 100)],
    ['bg_desat', 0, 1, 0.01, v => Math.round(v * 100)],
  ],
  crop: [
    ['rotate', -10, 10, 0.1, v => v.toFixed(1) + '°'],
  ],
};

/* ------------------------------------------------------------------ helpers */
function toast(msg, isErr) {
  const el = $('#toast');
  el.textContent = msg;
  el.className = 'toast' + (isErr ? ' err' : '');
  el.hidden = false;
  clearTimeout(el._t);
  el._t = setTimeout(() => { el.hidden = true; }, 4200);
}

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let msg = res.status + '';
    try { const j = await res.json(); msg = j.detail || msg; } catch (e) {}
    throw new Error(msg);
  }
  return res.json();
}

function stageLabel(code) {
  const map = {
    analyze: ['تحليل الصورة', 'Analysing'], geometry: ['تصحيح المنظور', 'Perspective'],
    colour: ['الإضاءة والألوان', 'Lighting and colour'], detail: ['استعادة التفاصيل', 'Detail recovery'],
    portrait: ['تحسين البورتريه', 'Portrait'], background: ['تحسين الخلفية', 'Background'],
    face_restore: ['ترميم الوجوه', 'Face restoration'], upscale: ['تكبير الدقة', 'Upscaling'],
    judge: ['فحص الجودة', 'Quality inspection'], export: ['تجهيز الملف', 'Preparing file'],
    inpaint: ['إزالة العناصر', 'Removing'], manual: ['تطبيق التعديلات', 'Applying'], queued: ['في الانتظار', 'Queued'],
    done: ['تم', 'Done'],
  };
  const m = map[code] || [code, code];
  return LANG === 'ar' ? m[0] : m[1];
}

function bi(obj) { return !obj ? '' : (LANG === 'ar' ? (obj.ar || obj.en || '') : (obj.en || obj.ar || '')); }

/* --------------------------------------------------------------------- boot */
async function boot() {
  setLang(LANG);
  $('#btn-lang').onclick = () => setLang(LANG === 'ar' ? 'en' : 'ar');
  document.addEventListener('langchange', () => { renderCaps(); renderAnalysis(); renderReport(); buildSliderLabels(); });
  try {
    S.status = await api('/api/status');
    S.presets = await api('/api/presets');
  } catch (e) { toast(t('msg.error'), true); }
  fillSelects();
  renderCaps();
  buildSliders();
  bindEvents();
  renderRecent();
  const st = S.status;
  if (st) $('#footer-status').textContent = `v${st.version} · ${st.models && Object.values(st.models).filter(m => m.present).length}/${Object.keys(st.models || {}).length} models`;
}

function renderCaps() {
  if (!S.status) return;
  const wrap = $('#caps-grid');
  wrap.innerHTML = '';
  (S.status.features || []).forEach(f => {
    const d = document.createElement('div');
    d.className = 'cap ' + f.status;
    d.innerHTML = `<i></i><div>${bi(f)}<small>${f.status === 'working' ? (LANG === 'ar' ? 'يعمل' : 'working') : f.status === 'limited' ? (LANG === 'ar' ? 'محدود' : 'limited') : (LANG === 'ar' ? 'غير متاح' : 'not available')}</small></div>`;
    wrap.appendChild(d);
  });
}

function fillSelects() {
  const p = S.presets; if (!p) return;
  const add = (sel, items, autoLabel) => {
    sel.innerHTML = '';
    const a = document.createElement('option'); a.value = 'auto'; a.textContent = autoLabel;
    sel.appendChild(a);
    items.forEach(it => {
      const o = document.createElement('option'); o.value = it.key;
      o.textContent = bi(it.label); sel.appendChild(o);
    });
  };
  add($('#sel-style'), p.styles, t('auto.auto'));
  add($('#sel-camera'), p.cameras, t('auto.auto'));
  add($('#sel-lens'), p.lenses, t('auto.auto'));
  add($('#sel-grading'), p.grading, t('auto.auto'));
}

/* ------------------------------------------------------------------- events */
function bindEvents() {
  $('#btn-new').onclick = () => { showScreen('home'); $('#file-input').value = ''; };
  $('#brand').onclick = () => showScreen('home');
  $('#btn-back').onclick = () => showScreen('home');
  const dz = $('#dropzone');
  dz.onclick = () => $('#file-input').click();
  $('#file-input').onchange = e => { if (e.target.files[0]) upload(e.target.files[0]); };
  ['dragenter', 'dragover'].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.add('drag'); }));
  ['dragleave', 'drop'].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.remove('drag'); }));
  dz.addEventListener('drop', e => { const f = e.dataTransfer.files[0]; if (f) upload(f); });

  $('#btn-lang').onclick = () => setLang(LANG === 'ar' ? 'en' : 'ar');

  // tabs
  $$('.tab').forEach(tb => tb.onclick = () => {
    $$('.tab').forEach(x => x.classList.remove('active'));
    $$('.pane').forEach(x => x.classList.remove('active'));
    tb.classList.add('active');
    $(`.pane[data-pane="${tb.dataset.tab}"]`).classList.add('active');
    if (tb.dataset.tab === 'remove') setBrush(false);
    if (tb.dataset.tab === 'session') loadStudioPresets();
  });

  // mode segmented
  $$('#mode-seg .seg').forEach(b => b.onclick = () => {
    $$('#mode-seg .seg').forEach(x => x.classList.remove('active'));
    b.classList.add('active'); S.mode = b.dataset.mode;
  });
  $('#rng-intensity').oninput = e => { $('#val-intensity').textContent = e.target.value + '%'; };

  $('#btn-enhance').onclick = () => enhance();
  const bs = $('#btn-studio'); if (bs) bs.onclick = () => applyStudio();
  const rs = $('#rng-studio'); if (rs) rs.oninput = e => { $('#val-studio').textContent = e.target.value + '%'; };
  const ci = $('#chk-isolation'); if (ci) ci.onchange = () => { loadStudioPresets(); };
  $('#btn-download').onclick = () => download();
  $('#btn-download-top').onclick = () => { $$('.tab').forEach(x => x.classList.remove('active')); $$('.pane').forEach(x => x.classList.remove('active')); const tb = $('.tab[data-tab="export"]'); tb.classList.add('active'); $('.pane[data-pane="export"]').classList.add('active'); };

  $('#btn-undo').onclick = () => historyStep('undo');
  $('#btn-redo').onclick = () => historyStep('redo');
  $('#btn-reset').onclick = () => resetAll();

  $('#btn-compare').onclick = () => toggleCompare();
  $('#btn-zoom-in').onclick = () => setZoom(S.zoom * 1.25);
  $('#btn-zoom-out').onclick = () => setZoom(S.zoom / 1.25);
  $('#btn-fit').onclick = () => { S.panX = S.panY = 0; setZoom(1); };
  $('#btn-full').onclick = () => { const el = $('#stage'); if (!document.fullscreenElement) el.requestFullscreen && el.requestFullscreen(); else document.exitFullscreen(); };

  const stage = $('#stage');
  stage.addEventListener('wheel', e => {
    if (!S.imageId) return;
    e.preventDefault();
    setZoom(S.zoom * (e.deltaY < 0 ? 1.12 : 0.89));
  }, { passive: false });
  let drag = null;
  stage.addEventListener('pointerdown', e => {
    if (e.target.closest('.divider') || S.brushOn) return;
    drag = { x: e.clientX, y: e.clientY, px: S.panX, py: S.panY };
    stage.setPointerCapture(e.pointerId);
  });
  stage.addEventListener('pointermove', e => {
    if (!drag) return;
    S.panX = drag.px + (e.clientX - drag.x);
    S.panY = drag.py + (e.clientY - drag.y);
    applyTransform();
  });
  stage.addEventListener('pointerup', () => { drag = null; });

  // compare divider
  const divider = $('#divider');
  let cdrag = false;
  divider.addEventListener('pointerdown', e => { cdrag = true; e.stopPropagation(); divider.setPointerCapture(e.pointerId); });
  divider.addEventListener('pointermove', e => {
    if (!cdrag) return;
    const r = $('#stage-inner').getBoundingClientRect();
    let p = ((e.clientX - r.left) / r.width) * 100;
    p = Math.max(0, Math.min(100, p));
    setSplit(p);
  });
  divider.addEventListener('pointerup', () => { cdrag = false; });

  $('#btn-crop-apply').onclick = () => applyCrop();
  $$('#aspect-chips .chip').forEach(c => c.onclick = () => {
    $$('#aspect-chips .chip').forEach(x => x.classList.remove('active'));
    c.classList.add('active'); S.aspect = c.dataset.aspect;
  });
  $('#chk-expand').onchange = e => { S.expand = e.target.checked; };

  $('#btn-brush').onclick = () => { setBrush(true); $$('.tab').forEach(x => x.classList.remove('active')); $$('.pane').forEach(x => x.classList.remove('active')); $('.tab[data-tab="remove"]').classList.add('active'); $('.pane[data-pane="remove"]').classList.add('active'); };
  $('#brush-clear').onclick = () => clearBrush();
  $('#brush-apply').onclick = () => applyInpaint();
  $('#brush-size').onclick = () => { S.brushSize = S.brushSize === 40 ? 80 : S.brushSize === 80 ? 140 : 40; $('#brush-size').textContent = S.brushSize; };
  $('#chk-upscale').onchange = e => { if (e.target.checked) $('#chk-upscale4').checked = false; };
  $('#chk-upscale4').onchange = e => { if (e.target.checked) $('#chk-upscale').checked = false; };

  // language re-render of selects
  document.addEventListener('langchange', () => { fillSelects(); });
  window.addEventListener('resize', () => { fitStage(); });
}

function showScreen(name) {
  $$('.screen').forEach(s => s.classList.remove('active'));
  $('#screen-' + name).classList.add('active');
  if (name === 'studio') fitStage();
}

/* ------------------------------------------------------------------- upload */
async function upload(file) {
  if (S.busy) return;
  S.busy = true;
  const bar = $('#upload-progress'); bar.hidden = false; bar.firstElementChild.style.width = '10%';
  toast(t('msg.uploading'));
  try {
    const fd = new FormData(); fd.append('file', file);
    const res = await fetch('/api/upload', { method: 'POST', body: fd });
    bar.firstElementChild.style.width = '90%';
    if (!res.ok) {
      const j = await res.json().catch(() => ({}));
      throw new Error(j.detail || res.status);
    }
    const data = await res.json();
    bar.firstElementChild.style.width = '100%';
    await openImage(data.image_id, data);
    saveRecent(data.image_id, data.thumb_url);
  } catch (e) {
    toast(String(e.message).includes('larg') ? t('msg.tooLarge') : (t('msg.error') + ': ' + e.message), true);
  } finally {
    S.busy = false;
    setTimeout(() => { bar.hidden = true; bar.firstElementChild.style.width = '0'; }, 500);
  }
}

async function openImage(id, meta) {
  S.imageId = id; S.analysis = null; S.report = null; S.params = {}; S.zoom = 1; S.panX = S.panY = 0;
  resetSliders();
  $('#img-before').src = `/api/file/${id}/original?t=${Date.now()}`;
  $('#img-after').removeAttribute('src');
  $('#img-after').style.display = 'none';
  $('#divider').style.display = 'none';
  $('#btn-compare').classList.remove('on');
  S.compare = false;
  S.meta = meta || null;
  showScreen('studio');
  fitStage();
  $('#dims').textContent = meta ? `${meta.width} × ${meta.height}` : '';
  $('#stage-hint').textContent = t('msg.analyzing');
  $('#auto-report').innerHTML = '';
  try {
    S.analysis = await api('/api/analyze', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ image_id: id })
    });
    renderAnalysis();
    $('#stage-hint').textContent = t('msg.ready');
    S.studioPreset = null;
    loadStudioPresets();
  } catch (e) {
    $('#stage-hint').textContent = '';
    if (String(e.message).includes('unknown')) toast(t('msg.sessionExpired'), true);
  }
  updateHistoryButtons();
}


/* ------------------------------------------------------- studio session mode */
async function loadStudioPresets() {
  const grid = $('#studio-grid'); if (!grid) return;
  if (!S.studioPresets) {
    try {
      const r = await api('/api/studio/presets');
      S.studioPresets = r.presets || [];
    } catch (e) { grid.innerHTML = `<p class="muted small">${t('msg.error')}</p>`; return; }
  }
  grid.innerHTML = '';
  S.studioPresets.forEach(p => {
    const card = document.createElement('button');
    card.className = 'sp-card' + (S.studioPreset === p.key ? ' active' : '');
    card.dataset.key = p.key;
    card.type = 'button';
    const img = document.createElement('img');
    img.alt = bi(p.label); img.loading = 'lazy';
    const isoq = ($('#chk-isolation') && $('#chk-isolation').checked) ? '?iso=1' : '';
    // one preview at a time: fifteen studio renders at once is what took the free
    // instance over its memory limit, so they are queued here and drawn in order
    if (S.imageId) img.dataset.src = `/api/studio/thumb/${S.imageId}/${p.key}.jpg${isoq}`;
    const lab = document.createElement('span');
    lab.textContent = bi(p.label);
    card.appendChild(img); card.appendChild(lab);
    card.onclick = () => {
      S.studioPreset = p.key;
      $$('.sp-card').forEach(c => c.classList.toggle('active', c.dataset.key === p.key));
    };
    grid.appendChild(card);
  });
  if (!S.studioPreset && S.studioPresets.length) {
    S.studioPreset = S.studioPresets[0].key;
    const first = $('.sp-card'); if (first) first.classList.add('active');
  }
  loadStudioThumbs();
}

/* previews are fetched strictly one after another (see the queue note above) */
let _thumbRun = 0;
async function loadStudioThumbs() {
  const run = ++_thumbRun;
  const imgs = $$('#studio-grid img[data-src]');
  for (const im of imgs) {
    if (run !== _thumbRun) return;              // a newer grid replaced this one
    const src = im.dataset.src;
    if (!src || im.getAttribute('src')) continue;
    await new Promise(res => {
      im.onload = im.onerror = () => res();
      im.src = src;
    });
  }
}

function applyStudio() {
  if (!S.imageId) { toast(t('msg.needImage'), true); return; }
  if (S.busy) return;
  const preset = S.studioPreset || 'studio_softbox';
  const intensity = parseInt($('#rng-studio').value, 10) / 100;
  const isolation = ($('#chk-isolation') && $('#chk-isolation').checked) ? 1 : 0;
  S.busy = true;
  const btn = $('#btn-studio'); if (btn) btn.disabled = true;
  api('/api/studio', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image_id: S.imageId, preset, intensity, from_original: true, isolation }),
  })
    .then(r => pollJob(r.job_id))
    .then(rep => {
      S.report = rep; renderReport(); showResult(); toast(t('msg.done'));
    })
    .catch(e => toast(t('msg.error') + ': ' + e.message, true))
    .finally(() => { S.busy = false; if (btn) btn.disabled = false; hideProgress(); updateHistoryButtons(); });
}

/* --------------------------------------------------------------- enhance job */
function enhance() {
  if (!S.imageId) { toast(t('msg.needImage'), true); return; }
  if (S.busy) return;
  const up = $('#chk-upscale4').checked ? 4 : ($('#chk-upscale').checked ? 2 : 1);
  const body = {
    image_id: S.imageId, mode: S.mode,
    style: $('#sel-style').value, camera: $('#sel-camera').value,
    lens: $('#sel-lens').value, grading: $('#sel-grading').value,
    intensity: parseInt($('#rng-intensity').value, 10) / 100,
    upscale: up, face_restore: $('#chk-face').checked,
    crop: $('#chk-crop').checked ? true : null,
    aspect: S.aspect, background: {},
    preserve_metadata: $('#chk-exif').checked,
  };
  S.busy = true;
  $('#btn-enhance').disabled = true;
  api('/api/enhance', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
    .then(r => pollJob(r.job_id))
    .then(rep => {
      S.report = rep;
      renderReport();
      showResult();
      toast(t('msg.done'));
    })
    .catch(e => toast(t('msg.error') + ': ' + e.message, true))
    .finally(() => { S.busy = false; $('#btn-enhance').disabled = false; hideProgress(); updateHistoryButtons(); });
}

function pollJob(jobId) {
  return new Promise((resolve, reject) => {
    const tick = async () => {
      try {
        const j = await api('/api/job/' + jobId);
        showProgress(j.progress, stageLabel(j.stage));
        if (j.status === 'done') { hideProgress(); resolve(j.result); return; }
        if (j.status === 'error') { hideProgress(); reject(new Error(j.error)); return; }
        setTimeout(tick, 600);
      } catch (e) { hideProgress(); reject(e); }
    };
    tick();
  });
}

function showProgress(p, label) {
  $('#progress').hidden = false;
  $('#pbar-fill').style.width = Math.round(p * 100) + '%';
  $('#pstage').textContent = label || '';
  $('#ppct').textContent = Math.round(p * 100) + '%';
}
function hideProgress() { $('#progress').hidden = true; $('#pbar-fill').style.width = '0'; }

function showResult() {
  const id = S.imageId;
  $('#img-after').src = `/api/file/${id}/result?t=${Date.now()}`;
  $('#img-after').style.display = 'block';
  $('#divider').style.display = 'block';
  S.compare = true;
  $('#btn-compare').classList.add('on');
  setSplit(50);
  if (S.report) $('#dims').textContent = `${S.report.width} × ${S.report.height}`;
  fitStage();
}

function toggleCompare() {
  S.compare = !S.compare;
  $('#btn-compare').classList.toggle('on', S.compare);
  $('#divider').style.display = S.compare && $('#img-after').getAttribute('src') ? 'block' : 'none';
  $('#img-after').style.clipPath = S.compare ? '' : 'inset(0 0 0 0)';
  if (!S.compare) { $('#img-after').style.clipPath = 'none'; }
  else setSplit(50);
  $('#compare-badge').hidden = !S.compare;
}

function setSplit(p) {
  S.split = p;
  $('#divider').style.left = p + '%';
  $('#img-after').style.clipPath = `inset(0 0 0 ${p}%)`;
  $('#compare-badge').hidden = !(S.compare && $('#img-after').getAttribute('src'));
}

/* ------------------------------------------------------------------- zoom */
function setZoom(z) {
  S.zoom = Math.max(0.3, Math.min(6, z));
  applyTransform();
  $('#zoom-label').textContent = Math.round(S.zoom * 100) + '%';
  $('#stage-hint').textContent = S.zoom > 1.02 ? t('hint.zoom') : t('hint.fit');
}
function applyTransform() {
  $('#stage-inner').style.transform = `translate(${S.panX}px,${S.panY}px) scale(${S.zoom})`;
}
function fitStage() {
  S.zoom = 1; S.panX = 0; S.panY = 0; applyTransform();
  $('#zoom-label').textContent = '100%';
  $('#stage-hint').textContent = t('hint.fit');
}

/* ------------------------------------------------------------- analysis view */
function renderAnalysis() {
  const box = $('#analysis-body');
  const a = S.analysis;
  if (!a) { box.innerHTML = `<p class="muted">${t('analysis.empty')}</p>`; return; }
  const cat = bi(a.category_label);
  const m = a.metrics;
  const issues = (a.issues || []).map(i => `<div class="issue ${i.severity}"><i></i><div>${bi(i)}</div></div>`).join('');
  box.innerHTML = `
    <div class="kv"><span>${t('category')}</span><b>${cat} · ${Math.round(a.category.confidence * 100)}%</b></div>
    <div class="kv"><span>${t('faces')}</span><b>${a.face_count}</b></div>
    <div class="kv"><span>${t('resolution')}</span><b>${m.width} × ${m.height} (${m.megapixels} MP)</b></div>
    <div class="kv"><span>${LANG === 'ar' ? 'التعريض' : 'Exposure'}</span><b>${(m.median_luma * 100).toFixed(0)}%</b></div>
    <div class="kv"><span>${LANG === 'ar' ? 'الضوضاء' : 'Noise σ'}</span><b>${m.noise_sigma}</b></div>
    <div class="kv"><span>${LANG === 'ar' ? 'الحدّة' : 'Sharpness'}</span><b>${m.sharpness}</b></div>
    <div class="kv"><span>${LANG === 'ar' ? 'الميل الأفقي' : 'Horizon tilt'}</span><b>${a.geometry.horizon_angle}°</b></div>
    <h4 style="margin:16px 0 6px;font-size:12.5px;color:var(--muted)">${t('issues')}</h4>
    ${issues || '<p class="muted small">—</p>'}
  `;
}

function renderReport() {
  const box = $('#auto-report');
  const r = S.report;
  if (!r) { box.innerHTML = ''; return; }
  const stages = (r.stages || []).map(s => `
    <div class="stage ${s.applied ? '' : 'skipped'}">
      <span class="s-name">${bi({ ar: s.ar, en: s.en })}</span>
      <span class="s-det">${bi({ ar: s.detail_ar, en: s.detail_en })}${s.ms ? ' · ' + s.ms + 'ms' : ''}</span>
    </div>`).join('');
  const limits = (r.limits || []).length ? `<div class="limits">${r.limits.map(l => bi(l)).join('<br>')}</div>` : '';
  const score = r.quality ? Math.round(r.quality.score * 100) : 0;
  const color = score >= 95 ? 'var(--ok)' : score >= 80 ? 'var(--warn)' : 'var(--bad)';
  box.innerHTML = `
    <div class="score"><div class="score-ring" style="border-color:${color};color:${color}">${score}%</div>
      <div><div style="font-size:12.5px">${t('score')}</div>
      <div class="muted small">${bi(r.category_label || r.category && r.category.ar ? r.category : { ar: '', en: '' })}</div></div></div>
    <h4 style="margin:14px 0 4px;font-size:12.5px;color:var(--muted)">${LANG === 'ar' ? 'المراحل المنفذة' : 'Pipeline stages'}</h4>
    ${stages}
    ${limits}
  `;
}

/* ------------------------------------------------------------------ sliders */
function buildSliderLabels() {
  $$('.sliders .row').forEach(row => {
    const key = row.dataset.key;
    const lbl = row.querySelector('label span');
    if (lbl) lbl.textContent = t('sliders.' + key);
  });
}

function buildSliders() {
  const mk = (host, defs) => {
    host.innerHTML = '';
    defs.forEach(([key, min, max, step, fmt]) => {
      const row = document.createElement('div');
      row.className = 'row'; row.dataset.key = key;
      const val = S.params[key] !== undefined ? S.params[key] : (min <= 0 && max >= 1 ? 0 : min);
      row.innerHTML = `<label><span>${t('sliders.' + key)}</span><b>${fmt(val)}</b></label>
        <input type="range" min="${min}" max="${max}" step="${step}" value="${val}">`;
      const input = row.querySelector('input');
      input.oninput = () => {
        const v = parseFloat(input.value);
        S.params[key] = v;
        row.querySelector('b').textContent = fmt(v);
        scheduleManual();
      };
      host.appendChild(row);
    });
  };
  mk($('#sliders-light'), SLIDERS.light);
  mk($('#sliders-color'), SLIDERS.color);
  mk($('#sliders-detail'), SLIDERS.detail);
  mk($('#sliders-portrait'), SLIDERS.portrait);
  mk($('#sliders-bg'), SLIDERS.bg);
  mk($('#sliders-crop'), SLIDERS.crop);
}

function resetSliders() {
  S.params = {};
  $$('.sliders input[type=range]').forEach(inp => {
    const key = inp.closest('.row').dataset.key;
    const defs = [].concat(SLIDERS.light, SLIDERS.color, SLIDERS.detail, SLIDERS.portrait, SLIDERS.bg, SLIDERS.crop);
    const d = defs.find(x => x[0] === key);
    if (!d) return;
    const def = (key === 'saturation') ? 1.0 : (d[1] <= 0 && d[2] >= 1 ? 0 : d[1]);
    inp.value = def;
    S.params[key] = def;
    const b = inp.closest('.row').querySelector('b');
    if (b) b.textContent = d[4](def);
  });
}

let manualTimer = null;
function scheduleManual() {
  if (!S.imageId || !S.report) return;
  clearTimeout(manualTimer);
  manualTimer = setTimeout(() => renderManual(), 550);
}

function renderManual() {
  if (!S.imageId) return;
  const params = {};
  Object.entries(S.params).forEach(([k, v]) => { if (Math.abs(v) > 1e-6 || k === 'saturation') params[k] = v; });
  if (params.saturation === 1) delete params.saturation;
  S.busy = true;
  api('/api/manual', { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image_id: S.imageId, params }) })
    .then(r => pollJob(r.job_id))
    .then(() => { refreshResult(); })
    .catch(e => toast(t('msg.error') + ': ' + e.message, true))
    .finally(() => { S.busy = false; updateHistoryButtons(); });
}

function refreshResult() {
  $('#img-after').src = `/api/file/${S.imageId}/result?t=${Date.now()}`;
  $('#img-after').style.display = 'block';
  if (!S.compare) { S.compare = true; $('#btn-compare').classList.add('on'); }
  $('#divider').style.display = 'block';
  setSplit(S.split === undefined ? 50 : S.split);
  if (S.report) $('#dims').textContent = `${S.report.width} × ${S.report.height}`;
}

/* ------------------------------------------------------------------ history */
function historyStep(kind) {
  if (!S.imageId) return;
  api('/api/' + kind, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ image_id: S.imageId }) })
    .then(r => { if (r.ok) refreshResult(); updateHistoryButtons(); })
    .catch(e => toast(t('msg.error'), true));
}

function resetAll() {
  if (!S.imageId) return;
  api('/api/reset', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ image_id: S.imageId }) })
    .then(() => {
      S.report = null; resetSliders();
      $('#img-after').removeAttribute('src'); $('#img-after').style.display = 'none';
      $('#divider').style.display = 'none'; $('#auto-report').innerHTML = '';
      toast(t('msg.reset')); updateHistoryButtons();
    });
}

function updateHistoryButtons() {
  if (!S.imageId) return;
  api('/api/versions/' + S.imageId).then(v => {
    const cur = v.current;
    const ns = v.versions.map(x => x.n);
    $('#btn-undo').disabled = !ns.some(n => n < (cur || 0));
    $('#btn-redo').disabled = !ns.some(n => n > (cur || 0));
  }).catch(() => {});
}

/* -------------------------------------------------------------------- crop */
function applyCrop() {
  if (!S.imageId) return;
  S.busy = true;
  api('/api/crop', { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image_id: S.imageId, aspect: S.aspect, expand: S.expand }) })
    .then(() => { refreshResult(); toast(t('msg.cropApplied')); })
    .catch(e => toast(t('msg.error') + ': ' + e.message, true))
    .finally(() => { S.busy = false; updateHistoryButtons(); });
}

/* ------------------------------------------------------------------- brush */
const brushCanvas = () => $('#brush');
function setBrush(on) {
  S.brushOn = on;
  $('#stage').classList.toggle('brush-on', on);
  $('#brush-tools').hidden = !on;
  if (on) { initBrush(); $('#stage-hint').textContent = t('remove.brushHint'); }
  else { clearBrush(); }
}
function initBrush() {
  const img = $('#img-before');
  const c = brushCanvas();
  const r = img.getBoundingClientRect();
  c.width = Math.round(r.width); c.height = Math.round(r.height);
  c.style.width = r.width + 'px'; c.style.height = r.height + 'px';
  c.style.left = (img.offsetLeft) + 'px'; c.style.top = (img.offsetTop) + 'px';
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  ctx.strokeStyle = 'rgba(224,196,143,0.55)'; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
  S.brushSize = S.brushSize || 40;
  let drawing = false;
  c.onpointerdown = e => { drawing = true; const p = pos(e); ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineWidth = S.brushSize; ctx.lineTo(p.x + .1, p.y); ctx.stroke(); };
  c.onpointermove = e => { if (!drawing) return; const p = pos(e); ctx.lineWidth = S.brushSize; ctx.lineTo(p.x, p.y); ctx.stroke(); };
  c.onpointerup = () => { drawing = false; };
  function pos(e) { const b = c.getBoundingClientRect(); return { x: e.clientX - b.left, y: e.clientY - b.top }; }
}
function clearBrush() { const c = brushCanvas(); c.getContext('2d').clearRect(0, 0, c.width, c.height); }
function applyInpaint() {
  if (!S.imageId) return;
  const c = brushCanvas();
  const img = $('#img-before');
  const off = document.createElement('canvas');
  off.width = img.naturalWidth; off.height = img.naturalHeight;
  const octx = off.getContext('2d');
  octx.drawImage(c, 0, 0, off.width, off.height);
  const data = octx.getImageData(0, 0, off.width, off.height);
  const mask = octx.createImageData(off.width, off.height);
  let painted = 0;
  for (let i = 0; i < data.data.length; i += 4) {
    const a = data.data[i + 3];
    if (a > 10) painted++;
    mask.data[i] = 255; mask.data[i + 1] = 255; mask.data[i + 2] = 255;
    mask.data[i + 3] = a > 10 ? 255 : 0;
  }
  if (!painted) { toast(t('remove.brushHint'), true); return; }
  octx.putImageData(mask, 0, 0);
  const png = off.toDataURL('image/png');
  setBrush(false);
  S.busy = true;
  api('/api/inpaint', { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image_id: S.imageId, mask_png: png }) })
    .then(r => pollJob(r.job_id))
    .then(res => {
      refreshResult();
      const method = res.method === 'lama' ? (LANG === 'ar' ? 'LaMa (ذكاء اصطناعي)' : 'LaMa (AI)') : (LANG === 'ar' ? 'تعبئة كلاسيكية' : 'classical fill');
      $('#remove-report').innerHTML = `<div class="limits" style="background:rgba(95,191,138,.08);border-color:rgba(95,191,138,.25);color:#bfe6d2">${method}</div>`;
      toast(t('msg.removed'));
    })
    .catch(e => toast(t('msg.error') + ': ' + e.message, true))
    .finally(() => { S.busy = false; updateHistoryButtons(); });
}

/* ------------------------------------------------------------------ export */
function download() {
  if (!S.imageId) { toast(t('msg.needImage'), true); return; }
  const fmt = $('#sel-format').value;
  const q = $('#sel-quality').value;
  const aspect = $('#sel-exp-aspect').value;
  const resize = $('#sel-resize').value;
  const exif = $('#chk-exif').checked ? 1 : 0;
  const url = `/api/download/${S.imageId}?format=${fmt}&quality=${q}&aspect=${encodeURIComponent(aspect)}&resize=${resize}&exif=${exif}`;
  const a = document.createElement('a');
  a.href = url; a.download = `studio.${fmt === 'tiff' ? 'tiff' : fmt}`;
  document.body.appendChild(a); a.click(); a.remove();
  toast(t('msg.saved'));
}

/* ------------------------------------------------------------------ recent */
function saveRecent(id, thumb) {
  try {
    let list = JSON.parse(localStorage.getItem('ps_recent') || '[]');
    list = list.filter(x => x.id !== id);
    list.unshift({ id, thumb, ts: Date.now() });
    localStorage.setItem('ps_recent', JSON.stringify(list.slice(0, 8)));
    renderRecent();
  } catch (e) {}
}
function renderRecent() {
  let list = [];
  try { list = JSON.parse(localStorage.getItem('ps_recent') || '[]'); } catch (e) {}
  const wrap = $('#recent-wrap'), grid = $('#recent-grid');
  if (!list.length) { wrap.hidden = true; return; }
  wrap.hidden = false; grid.innerHTML = '';
  list.forEach(it => {
    const d = document.createElement('div');
    d.className = 'recent-item';
    d.innerHTML = `<img src="${it.thumb}" alt=""><span>${new Date(it.ts).toLocaleDateString()}</span>`;
    d.onclick = async () => {
      try {
        const m = await api('/api/image/' + it.id);
        await openImage(it.id, { width: m.meta.result_width || m.meta.width, height: m.meta.result_height || m.meta.height });
        if (m.meta.has_result) { S.report = m.report; renderReport(); refreshResult(); }
      } catch (e) { toast(t('msg.sessionExpired'), true); }
    };
    grid.appendChild(d);
  });
}

document.addEventListener('DOMContentLoaded', boot);
