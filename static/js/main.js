/* PneumoScan AI — Frontend Logic */

let selectedFile = null;

document.addEventListener('DOMContentLoaded', () => {
  initStatus();
  initMetadata();   // ← charge model_metadata.json et peuple le DOM
  initThreshold();
  initDropZone();
  initAnalyzeBtn();
  animatePerfBars();
});

// ─── Status navbar ────────────────────────────────────────────────────────────
async function initStatus() {
  const dot   = document.getElementById('status-dot');
  const label = document.getElementById('status-label');
  try {
    const res  = await fetch('/api/status');
    const data = await res.json();
    if (data.model_loaded) {
      dot.className    = 'status-dot online';
      label.textContent = `Modèle chargé — ${data.architecture}`;
    } else {
      dot.className    = 'status-dot offline';
      label.textContent = 'Mode démonstration';
    }
  } catch {
    dot.className    = 'status-dot offline';
    label.textContent = 'Serveur inaccessible';
  }
}

// ─── Métadonnées dynamiques ───────────────────────────────────────────────────
// Charge /api/metadata (= model_metadata.json) et injecte toutes les valeurs
// dans le DOM. Aucune valeur n'est codée en dur dans le HTML.
async function initMetadata() {
  try {
    const res  = await fetch('/api/metadata');
    const meta = await res.json();

    const perf   = meta.performance      || {};
    const hp     = meta.best_hyperparams || {};
    const arch   = meta.architecture     || '—';
    const input  = meta.input_size       || 224;

    // ── Héros : KPIs ──────────────────────────────────────────────────────────
    setText('kpi-sensitivity', pct(perf.sensitivity));
    setText('kpi-auc',         pct(perf.auc));
    setText('kpi-accuracy',    pct(perf.accuracy));

    // ── Section performances : cartes ─────────────────────────────────────────
    setTextAndBar('pc-accuracy',    perf.accuracy);
    setTextAndBar('pc-auc',         perf.auc);
    setTextAndBar('pc-sensitivity', perf.sensitivity);
    setTextAndBar('pc-f1',          perf.f1_score);
    setTextAndBar('pc-specificity', perf.specificity);

    // ── Callout objectifs ─────────────────────────────────────────────────────
    setText('perf-callout-sensitivity', pct(perf.sensitivity));
    setText('perf-callout-auc',         pct(perf.auc));

    // ── Hyperparamètres Optuna ────────────────────────────────────────────────
    setText('hp-lr',      hp.learning_rate !== undefined ? hp.learning_rate.toExponential(3) : '—');
    setText('hp-dropout', hp.dropout       !== undefined ? hp.dropout.toFixed(4)             : '—');
    setText('hp-layers',  hp.fine_tune_layers !== undefined ? hp.fine_tune_layers             : '—');

    // ── Backbone infos ────────────────────────────────────────────────────────
    setText('arch-name',       arch);
    setText('arch-name-pipe',  arch);
    setText('arch-input',      `${input}×${input}×3`);
    setText('arch-layers',     hp.fine_tune_layers !== undefined ? `${hp.fine_tune_layers} (Optuna optimal)` : '—');
    setText('arch-dropout',    hp.dropout          !== undefined ? `${hp.dropout.toFixed(4)} (Optuna)`       : '—');
    setText('arch-lr',         hp.learning_rate    !== undefined ? hp.learning_rate.toExponential(3)         : '—');

    // ── Titres de section ─────────────────────────────────────────────────────
    setText('section-arch-title',  arch + ' — Optuna');
    setText('section-arch-title2', arch + ' — Optuna');

    // ── Seuil par défaut depuis le JSON ───────────────────────────────────────
    if (meta.threshold !== undefined) {
      const slider = document.getElementById('threshold-slider');
      if (slider) {
        slider.value = meta.threshold;
        slider.dispatchEvent(new Event('input'));
      }
    }

  } catch (e) {
    console.warn('Impossible de charger model_metadata.json :', e);
  }
}

// ── Helpers ───────────────────────────────────────────────────────────────────
function setText(id, value) {
  const el = document.getElementById(id);
  if (el) el.textContent = value;
}

function pct(val) {
  if (val === undefined || val === null) return '—';
  return (val * 100).toFixed(2) + '%';
}

function setTextAndBar(prefix, val) {
  setText(prefix + '-val', pct(val));
  const bar = document.getElementById(prefix + '-bar');
  if (bar && val !== undefined) {
    bar.dataset.val = val;
    // Déclencher l'animation si déjà visible
    bar.style.width = (val * 100).toFixed(1) + '%';
  }
}

// ─── Threshold slider ─────────────────────────────────────────────────────────
function initThreshold() {
  const slider  = document.getElementById('threshold-slider');
  const display = document.getElementById('threshold-val');
  function update() {
    const val = parseFloat(slider.value);
    const pct = ((val - 0.1) / 0.8) * 100;
    slider.style.setProperty('--pct', pct + '%');
    display.textContent = val.toFixed(2);
  }
  slider.addEventListener('input', update);
  update();
}

// ─── Drop Zone ────────────────────────────────────────────────────────────────
function initDropZone() {
  const zone  = document.getElementById('drop-zone');
  const input = document.getElementById('file-input');
  const clear = document.getElementById('dz-clear');

  zone.addEventListener('click', e => {
    if (!e.target.closest('.dz-clear') && !e.target.closest('.dz-btn')) input.click();
  });
  zone.addEventListener('dragover',  e => { e.preventDefault(); zone.classList.add('drag-over'); });
  zone.addEventListener('dragleave', () => zone.classList.remove('drag-over'));
  zone.addEventListener('drop', e => {
    e.preventDefault(); zone.classList.remove('drag-over');
    const f = e.dataTransfer.files[0];
    if (f) handleFile(f);
  });
  input.addEventListener('change', () => { if (input.files[0]) handleFile(input.files[0]); });
  clear.addEventListener('click', e => { e.stopPropagation(); resetUpload(); });
}

function handleFile(file) {
  if (!['image/jpeg','image/jpg','image/png'].includes(file.type)) {
    showToast('Format non supporté. Utilisez JPG ou PNG.', 'error'); return;
  }
  if (file.size > 16 * 1024 * 1024) {
    showToast('Fichier trop volumineux (max 16 MB).', 'error'); return;
  }
  selectedFile = file;
  const reader = new FileReader();
  reader.onload = e => {
    document.getElementById('preview-img').src = e.target.result;
    document.getElementById('preview-info').textContent = `${file.name} — ${(file.size/1024).toFixed(0)} KB`;
    document.getElementById('dz-idle').style.display    = 'none';
    document.getElementById('dz-preview').style.display = 'flex';
    document.getElementById('analyze-btn').disabled     = false;
  };
  reader.readAsDataURL(file);
  resetResults();
}

function resetUpload() {
  selectedFile = null;
  document.getElementById('file-input').value = '';
  document.getElementById('dz-idle').style.display    = 'flex';
  document.getElementById('dz-preview').style.display = 'none';
  document.getElementById('analyze-btn').disabled     = true;
  resetResults();
}

function resetResults() {
  document.getElementById('results-idle').style.display    = 'flex';
  document.getElementById('results-content').style.display = 'none';
}

// ─── Analyse ──────────────────────────────────────────────────────────────────
function initAnalyzeBtn() {
  document.getElementById('analyze-btn').addEventListener('click', runAnalysis);
}

async function runAnalysis() {
  if (!selectedFile) return;
  const btn       = document.getElementById('analyze-btn');
  const btnText   = document.getElementById('btn-text');
  const btnLoader = document.getElementById('btn-loader');
  const threshold = parseFloat(document.getElementById('threshold-slider').value);

  btn.disabled = true;
  btnText.style.display   = 'none';
  btnLoader.style.display = 'flex';

  try {
    const fd = new FormData();
    fd.append('file', selectedFile);
    fd.append('threshold', threshold);

    const res  = await fetch('/api/predict', { method: 'POST', body: fd });
    const data = await res.json();

    if (!res.ok || !data.success) {
      showToast(data.error || "Erreur lors de l'analyse", 'error');
      return;
    }
    renderResults(data, threshold);
  } catch {
    showToast('Erreur de connexion au serveur.', 'error');
  } finally {
    btn.disabled = false;
    btnText.style.display   = 'inline';
    btnLoader.style.display = 'none';
  }
}

function renderResults(data, threshold) {
  const isPneumo = data.prediction === 'PNEUMONIA';

  document.getElementById('results-idle').style.display    = 'none';
  document.getElementById('results-content').style.display = 'block';

  // Verdict
  const card = document.getElementById('verdict-card');
  card.className = `verdict-card ${isPneumo ? 'pneumo' : 'normal'} fade-in`;
  document.getElementById('verdict-icon').textContent = isPneumo ? '⚠' : '✓';
  const lbl = document.getElementById('verdict-label');
  lbl.textContent = isPneumo ? 'PNEUMONIE' : 'NORMAL';
  lbl.className   = `verdict-label ${isPneumo ? 'pneumo' : 'normal'}`;
  document.getElementById('verdict-conf').textContent = `Confiance : ${(data.confidence * 100).toFixed(1)}%  —  Seuil appliqué : ${parseFloat(threshold).toFixed(2)}`;

  // Barres probabilité
  setTimeout(() => {
    document.getElementById('bar-normal').style.width = (data.proba_normal    * 100).toFixed(1) + '%';
    document.getElementById('bar-pneumo').style.width = (data.proba_pneumonia * 100).toFixed(1) + '%';
  }, 100);
  document.getElementById('pct-normal').textContent = (data.proba_normal    * 100).toFixed(1) + '%';
  document.getElementById('pct-pneumo').textContent = (data.proba_pneumonia * 100).toFixed(1) + '%';

  // Message clinique
  const msg = document.getElementById('clinical-msg');
  msg.textContent = data.message;
  msg.className   = `clinical-msg ${data.severity}`;

  // Grad-CAM
  const gc = document.getElementById('gradcam-block');
  if (data.gradcam_image && data.original_image) {
    document.getElementById('gc-original').src = `data:image/png;base64,${data.original_image}`;
    document.getElementById('gc-overlay').src  = `data:image/png;base64,${data.gradcam_image}`;
    gc.style.display = 'block';
  } else if (data.original_image) {
    document.getElementById('gc-original').src = `data:image/png;base64,${data.original_image}`;
    gc.style.display = 'none';
  } else {
    gc.style.display = 'none';
  }

  document.getElementById('demo-badge').style.display = data.demo_mode ? 'block' : 'none';
  document.getElementById('results-content').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// ─── Barres performances animées au scroll ────────────────────────────────────
function animatePerfBars() {
  const bars = document.querySelectorAll('.pc-bar[data-val]');
  const obs  = new IntersectionObserver(entries => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        const el  = entry.target;
        const val = parseFloat(el.dataset.val);
        if (!isNaN(val)) setTimeout(() => { el.style.width = (val * 100).toFixed(1) + '%'; }, 200);
        obs.unobserve(el);
      }
    });
  }, { threshold: 0.3 });
  bars.forEach(b => obs.observe(b));
}

// ─── Toast ────────────────────────────────────────────────────────────────────
function showToast(message, type = 'info') {
  document.querySelector('.toast')?.remove();
  const colors = {
    error: { bg: 'rgba(239,68,68,0.12)', border: 'rgba(239,68,68,0.4)', text: '#fca5a5' },
    info:  { bg: 'rgba(6,182,212,0.1)',  border: 'rgba(6,182,212,0.3)',  text: '#67e8f9' },
  };
  const c = colors[type] || colors.info;
  const t = document.createElement('div');
  t.className   = 'toast';
  t.textContent = message;
  Object.assign(t.style, { background: c.bg, border: `1px solid ${c.border}`, color: c.text });
  document.body.appendChild(t);
  setTimeout(() => t.remove(), 4000);
}