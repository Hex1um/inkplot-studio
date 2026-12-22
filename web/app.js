/* 拓竹写字机（InkPlot Studio）— 前端单页应用（零构建，原生 JS） */
'use strict';

const VERSION = '0.1.0';
const ROUTES = ['dashboard', 'samples', 'studio', 'vector', 'camera', 'plot', 'models'];
const ROUTE_TITLES = {
  dashboard: ['工作台 / 总览', '总览'],
  samples: ['风格实验室 / 笔迹样本', '笔迹样本'],
  studio: ['创作工坊 / 创作台', '创作台'],
  vector: ['刀路工坊 / 矢量刀路', '矢量刀路'],
  camera: ['视觉定位 / 相机对准', '相机对准'],
  plot: ['上机前夜 / 上机打印', '上机打印'],
  models: ['系统 / 模型与设置', '模型与设置'],
};

const S = {
  meta: null, overview: null, profiles: [], activeProfileId: null,
  route: 'dashboard', cleanup: [], modalOpen: false,
  currentCreationId: null, currentCreation: null, pendingCreationId: null,
  currentVector: null, currentPlot: null,
  samples: [], latestModel: null, models: [],
  samplesUI: { ocrJob: null, trainJob: null },
  draft: null, vectorView: 'vector', vectorPrefs: null, plotPrefs: null,
  cam: { state: null, placement: null, tipPx: null, edit: false, pickMode: false, vecData: null, snapshotUrl: null, error: '', dragIdx: null, autoDone: false },
  sim: null,
  _confirmCb: null,
};

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

function esc(v) {
  return String(v == null ? '' : v).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
function fmt(n, d = 1) {
  if (n == null || n === '' || isNaN(Number(n))) return '—';
  const s = Number(n).toFixed(d);
  return d > 0 ? s.replace(/\.?0+$/, '') : s;
}
function fmtTime(sec) {
  sec = Math.max(0, Math.round(Number(sec) || 0));
  const m = Math.floor(sec / 60), s = sec % 60;
  return m > 0 ? `${m} 分 ${String(s).padStart(2, '0')} 秒` : `${s} 秒`;
}
function fmtClock(sec) {
  sec = Math.max(0, Math.round(Number(sec) || 0));
  return `${String(Math.floor(sec / 60)).padStart(2, '0')}:${String(sec % 60).padStart(2, '0')}`;
}
function fmtDate(iso) {
  if (!iso) return '';
  const d = new Date(iso);
  if (isNaN(d.getTime())) return String(iso).slice(0, 16);
  return `${d.getMonth() + 1}月${d.getDate()}日 ${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
}
function avatarChar(name) {
  const s = String(name || '墨').replace(/[\s·•\-—_]/g, '');
  return s ? Array.from(s)[0] : '墨';
}
function truncate(s, n) { s = String(s == null ? '' : s); return s.length > n ? s.slice(0, n - 1) + '…' : s; }

async function api(path, opts = {}) {
  const init = { method: opts.method || 'GET', cache: 'no-store', headers: {} };
  if (opts.form) init.body = opts.form;
  else if (opts.body !== undefined) { init.headers['Content-Type'] = 'application/json'; init.body = JSON.stringify(opts.body); }
  let res;
  try { res = await fetch(path, init); } catch (e) { throw new Error('无法连接本机服务，请确认 python app.py 正在运行'); }
  const text = await res.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch (e) { data = text; }
  if (!res.ok) {
    let msg = data && data.detail ? (typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail)) : `请求失败（HTTP ${res.status}）`;
    throw new Error(msg);
  }
  return data;
}

function toast(msg, type = 'info', ms = 3600) {
  const root = $('#toastRoot');
  const el = document.createElement('div');
  el.className = 'toast' + (type === 'err' ? ' err' : type === 'ok' ? ' ok' : '');
  el.innerHTML = `<span class="t-dot"></span><span>${esc(msg)}</span>`;
  root.appendChild(el);
  setTimeout(() => { el.style.opacity = '0'; el.style.transform = 'translateY(6px)'; el.style.transition = 'all .25s'; setTimeout(() => el.remove(), 260); }, ms);
}

function onCleanup(fn) { S.cleanup.push(fn); }
function runCleanup() { S.cleanup.forEach((fn) => { try { fn(); } catch (e) { /* ignore */ } }); S.cleanup = []; if (S.sim) { if (S.sim.raf) cancelAnimationFrame(S.sim.raf); S.sim = null; } }

/* ====================================================================== shell */
async function ensureProfile() {
  const r = await api('/api/profiles');
  S.profiles = r.profiles; S.activeProfileId = r.active_profile_id;
  return S.profiles.find((p) => p.id === S.activeProfileId) || S.profiles[0] || null;
}

function updateShell(ov) {
  if (ov) S.overview = ov;
  const active = S.profiles.find((p) => p.id === S.activeProfileId);
  if (active) {
    $('#profileName').textContent = active.name;
    $('#profileAvatar').textContent = avatarChar(active.name);
  }
  const meta = S.meta;
  if (meta) {
    $('#sideMachine').textContent = meta.machine.label;
    $('#sideMachineSub').textContent = `${meta.machine.bed_w} × ${meta.machine.bed_h} mm · ${meta.camera_source === 'synthetic' ? '模拟相机' : '外接相机'}`;
  }
  const v = ov && ov.vision;
  const pv = $('#pillVision');
  if (v) {
    if (v.configured) {
      const last = v.last_check;
      const ok = !last || last.ok;
      pv.className = 'pill ' + (ok ? 'good' : 'warn');
      pv.innerHTML = `<span class="dot ${ok ? 'dot-ok' : 'dot-amber'}"></span><span>GLM 识图 · ${esc(v.primary_model.replace('glm-', '').replace('-thinking-flash', ' thinking').replace('-flash', ''))}</span>`;
      pv.title = `主模型：${v.primary_model}；样本文本自动转写已配置`;
    } else {
      pv.className = 'pill warn';
      pv.innerHTML = '<span class="dot dot-amber"></span><span>GLM 识图未配置</span>';
    }
  }
  const pr = $('#pillRuntime');
  if (ov && ov.glyph && ov.glyph.direct_ready) {
    pr.className = 'pill good';
    pr.innerHTML = `<span class="dot dot-ok"></span><span>字形直出 · ${esc(ov.glyph.font_name)}</span>`;
    pr.title = `最像本人的手写 TTF 逐字栅格；Glyph2Hand 图生图模型 ${ov.glyph.ready ? '已训练（实验）' : '未训练'}`;
  } else if (ov && ov.glyph && ov.glyph.ready) {
    pr.className = 'pill good';
    pr.innerHTML = '<span class="dot dot-ok"></span><span>Glyph2Hand 图生图</span>';
    pr.title = `字形条件图生图 · 字体 ${ov.glyph.font_name} · ${ov.glyph.pairs} 对样本`;
  } else if (ov && ov.runtime) {
    const ready = ov.runtime.any_diffusion_ready;
    pr.className = 'pill ' + (ready ? 'good' : 'warn');
    pr.innerHTML = `<span class="dot ${ready ? 'dot-ok' : 'dot-amber'}"></span><span>${ready ? '扩散运行时就绪' : '本地风格模拟'}</span>`;
    pr.title = ov.runtime.note || '';
  }
}

async function boot() {
  S.meta = await api('/api/meta');
  const [ov] = await Promise.all([api('/api/overview'), ensureProfile()]);
  updateShell(ov);
}

function bindShell() {
  $('#profileSwitch').addEventListener('click', () => App.openProfileModal());
  $('#btnQuickCreate').addEventListener('click', () => App.go('studio'));
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && S.modalOpen) App.closeModal(); });
}

function openModal(html, cls = '') {
  const root = $('#modalRoot');
  root.innerHTML = `<div class="modal-backdrop" onclick="App.closeModal()"></div><div class="modal ${cls}" role="dialog" aria-modal="true">${html}</div>`;
  root.hidden = false; S.modalOpen = true;
  document.body.style.overflow = 'hidden';
}
function closeModal() {
  const root = $('#modalRoot');
  root.hidden = true; root.innerHTML = ''; S.modalOpen = false; document.body.style.overflow = '';
}
function modalHead(title, sub = '') {
  return `<div class="modal-head"><div><h3>${esc(title)}</h3>${sub ? `<p>${esc(sub)}</p>` : ''}</div><button class="modal-close" type="button" onclick="App.closeModal()" aria-label="关闭">×</button></div>`;
}
function confirmDialog(title, text, okLabel, cb) {
  S._confirmCb = cb;
  openModal(`${modalHead(title)}<div class="modal-body"><p class="muted" style="line-height:1.8">${esc(text)}</p></div><div class="modal-foot"><button class="btn btn-ghost" type="button" onclick="App.closeModal()">取消</button><button class="btn btn-primary" type="button" onclick="App.confirmOk()">${esc(okLabel || '确认')}</button></div>`);
}

async function openProfileModal() {
  let data;
  try { data = await api('/api/profiles'); } catch (e) { return toast(e.message, 'err'); }
  S.profiles = data.profiles; S.activeProfileId = data.active_profile_id;
  const rows = S.profiles.map((p) => `
    <div class="profile-row ${p.id === S.activeProfileId ? 'active' : ''}" onclick="App.activateProfile('${p.id}')">
      <span class="avatar" style="width:32px;height:32px;flex-basis:32px;font-size:15px">${esc(avatarChar(p.name))}</span>
      <div class="pm"><b>${esc(p.name)}</b><span>${p.sample_count} 张样本 · ${p.model_count} 个风格模型${p.is_active ? ' · 当前使用' : ''}</span></div>
      ${p.id === S.activeProfileId ? '<span class="badge badge-amber">当前</span>' : '<span class="badge badge-dim">切换</span>'}
    </div>`).join('');
  openModal(`${modalHead('切换写作者档案', '每个档案独立管理笔迹样本、风格模型与作品')}
    <div class="modal-body">
      <div class="profile-list">${rows || '<p class="muted">还没有档案</p>'}</div>
      <hr class="hr">
      <div class="field-label" style="margin-bottom:8px"><span>新建写作者档案</span></div>
      <div class="row-2"><div class="field" style="margin-bottom:8px"><input id="newProfName" type="text" maxlength="40" placeholder="写作者名称，如：外婆的手写字"></div>
      <div class="field" style="margin-bottom:8px"><input id="newProfNote" type="text" maxlength="200" placeholder="备注（可选）"></div></div>
      <button class="btn btn-soft btn-block" type="button" onclick="App.createProfile()">创建并切换到这个档案</button>
      <p class="help" style="margin-top:10px">档案建好后，建议一次上传 3–8 张 300 dpi 左右的清晰手写图（白纸黑字、光线均匀）。</p>
    </div>`);
}

async function activateProfile(pid) {
  try {
    await api(`/api/profiles/${pid}/activate`, { method: 'POST' });
    S.currentCreationId = null; S.currentCreation = null; S.currentVector = null; S.currentPlot = null; S.pendingCreationId = null;
    S.samplesUI = { ocrJob: null, trainJob: null }; S.cam.autoDone = false; S.cam.placement = null; S.draft = null;
    await ensureProfile(); await boot(); App.closeModal();
    toast('已切换档案', 'ok'); renderRoute();
  } catch (e) { toast(e.message, 'err'); }
}
async function createProfile() {
  const name = ($('#newProfName') || {}).value || '';
  const note = ($('#newProfNote') || {}).value || '';
  if (!name.trim()) return toast('请先填写写作者名称', 'err');
  try {
    const r = await api('/api/profiles', { method: 'POST', body: { name, note } });
    await activateProfile(r.profile.id);
  } catch (e) { toast(e.message, 'err'); }
}

function go(route) {
  if (!ROUTES.includes(route)) route = 'dashboard';
  if (location.hash === '#/' + route) handleRoute(); else location.hash = '#/' + route;
}

function handleRoute() {
  runCleanup();
  const raw = location.hash.replace(/^#\/?/, '') || 'dashboard';
  const route = ROUTES.includes(raw) ? raw : 'dashboard';
  S.route = route;
  $$('.nav-item').forEach((a) => a.classList.toggle('active', a.dataset.route === route));
  const [crumb, title] = ROUTE_TITLES[route];
  $('#crumb').textContent = crumb; $('#pageTitle').textContent = title;
  renderRoute();
}

async function renderRoute() {
  const view = $('#view');
  view.innerHTML = `<div class="card card-pad" style="margin-top:20px"><span class="spinner"></span> <span class="muted" style="margin-left:8px">正在加载…</span></div>`;
  try {
    const fn = { dashboard: renderDashboard, samples: renderSamples, studio: renderStudio, vector: renderVector, camera: renderCamera, plot: renderPlot, models: renderModels }[S.route];
    await fn();
  } catch (e) {
    console.error(e);
    view.innerHTML = `<div class="card card-pad"><div class="empty-state"><div class="empty-mark">!</div><h4>页面加载失败</h4><p>${esc(e.message || e)}</p><button class="btn btn-soft" onclick="renderRoute()">重试</button></div></div>`;
  }
}

/* ====================================================================== dashboard */
function stepHtml(num, name, status, route, state) {
  return `<div class="pstep ${state}" onclick="App.go('${route}')" title="前往${esc(name)}">
    <span class="pstep-num">${state === 'done' ? '✓' : num}</span>
    <span class="pstep-name">${esc(name)}</span>
    <span class="pstep-status">${status}</span>
  </div>`;
}

async function renderDashboard() {
  const [ov] = await Promise.all([api('/api/overview'), ensureProfile()]);
  S.meta = await api('/api/meta');
  updateShell(ov);
  const c = ov.counts, rt = ov.runtime, vis = ov.vision, active = ov.active_profile, latest = ov.recent_creations[0];
  const models = active ? (await api(`/api/models?profile_id=${active.id}`)).models : [];
  const latestModel = models[0];
  const style = latestModel ? latestModel.style : {};
  const hasPlacement = !!(ov.camera.placement && ov.camera.placement.quad_bed_mm);
  const placementOk = hasPlacement && latest && Math.abs((ov.camera.placement.paper_w_mm || 0) - latest.paper_w_mm) < 0.6 && Math.abs((ov.camera.placement.paper_h_mm || 0) - latest.paper_h_mm) < 0.6;

  let st1 = c.samples > 0 ? 'done' : 'active';
  let st2 = c.models > 0 ? 'done' : (c.samples > 0 ? 'active' : 'pending');
  let st3 = c.creations > 0 ? 'done' : (c.models > 0 ? 'active' : 'pending');
  let st4 = c.vectors > 0 ? 'done' : (c.creations > 0 ? 'active' : 'pending');
  let st5 = placementOk ? 'done' : (c.vectors > 0 ? 'active' : 'pending');
  let st6 = c.plots > 0 ? 'done' : (placementOk ? 'active' : 'pending');

  const pipeline = [
    stepHtml('01', '样本采集', c.samples > 0 ? `${c.samples} 张 · 已清洗` : '上传手写样本', 'samples', st1),
    stepHtml('02', '风格建模', c.models > 0 ? `${latestModel ? latestModel.name : '风格模型'} · 含训练清单` : '聚合风格向量', 'samples', st2),
    stepHtml('03', '手写打样', c.creations > 0 ? `${c.creations} 幅 · 本地风格模拟` : '文本 → 手写稿', 'studio', st3),
    stepHtml('04', '矢量化刀路', c.vectors > 0 ? `${c.vectors} 个版本 · 单线笔画` : '骨架中线 / 轮廓', 'vector', st4),
    stepHtml('05', '纸张对准', placementOk ? `已对准 · 偏转 ${fmt(ov.camera.placement.angle_deg, 1)}°` : (hasPlacement ? '纸张尺寸不一致' : '检测纸张四角'), 'camera', st5),
    stepHtml('06', '上机 G-code', c.plots > 0 ? `${c.plots} 个任务 · .gcode.3mf` : '坐标 → 刀路', 'plot', st6),
  ].join('');

  const heroPaper = latest
    ? `<div class="hero-paper"><img src="${latest.preview_url}" alt="${esc(latest.title)}"></div>`
    : `<div class="hero-paper"><div class="hp-placeholder"><b>墨</b><span>等待第一幅手写稿</span></div></div>`;
  const heroName = active ? active.name : '示例写作者';
  const heroNote = latestModel
    ? `<div class="hero-note"><span class="ink-dot" style="background:${esc(style.ink_hex || '#1a264e')}"></span><div><b>${esc(heroName)}</b><small>右倾 ${style.slant_deg >= 0 ? '+' : ''}${fmt(style.slant_deg, 1)}° · 笔宽 ${fmt(style.weight, 2)}× · ${esc(latestModel.name)}</small></div></div>`
    : `<div class="hero-note"><span class="ink-dot" style="background:#e8b45a"></span><div><b>${esc(heroName)}</b><small>还没有风格模型，先上传样本</small></div></div>`;

  const works = ov.recent_creations.length ? `<div class="works-grid">${ov.recent_creations.map((w) => `
    <div class="work-card" onclick="App.openCreation('${w.id}','studio')">
      <div class="work-thumb"><span class="badge badge-amber wb">本地模拟</span><img src="${w.preview_url}" alt="${esc(w.title)}" loading="lazy"></div>
      <div class="work-meta"><div class="work-title">${esc(w.title)}</div><div class="work-sub"><span>${fmtDate(w.created_at)}</span><span>·</span><span>${w.latest_vector ? '已矢量化' : '待矢量化'}</span>${w.latest_plot ? '<span>·</span><span>已出 G-code</span>' : ''}</div></div>
    </div>`).join('')}</div>` : `<div class="empty-state"><div class="empty-mark"><svg viewBox="0 0 24 24"><path d="M4 19h16M6 15.5l8.5-10.4 2.9 2.3-8.5 10.4-3.6 1 .7-3.3Z"/></svg></div><h4>还没有作品</h4><p>写好一段文字，让风格模型把它写成手写稿，再一路变成拓竹能读的刀路。</p><button class="btn btn-primary" onclick="App.go('studio')">去创作台写第一封</button></div>`;

  const rtRowClass = rt.any_diffusion_ready ? 'ok' : 'warn';
  const gpu = rt.gpu;
  const visLast = vis.last_check;
  const statusRows = [
    `<div class="status-row ok"><span class="status-ico"><svg viewBox="0 0 20 20"><rect x="3" y="5" width="14" height="10" rx="2"/><path d="M6 15v2M14 15v2M7 9h6M7 12h3"/></svg></span><div class="status-body"><strong>${gpu ? esc(gpu.name) : '未检测到 NVIDIA GPU'}</strong><span>${gpu ? `${fmt(gpu.memory_total_mb / 1024, 1)} GB 显存 · 已用 ${fmt(gpu.memory_used_mb / 1024, 1)} GB · 驱动 ${esc(gpu.driver || '—')}` : '扩散模型训练/推理将回退到 CPU 或外部机器'}</span><span class="sr" style="margin-top:5px">${gpu && gpu.memory_total_mb >= 16384 ? '<span class="badge badge-ok">满足 DiffBrush 推荐显存</span>' : '<span class="badge badge-amber">显存低于 DiffBrush 建议的 16 GB，适合本地模拟 / 小模型试验</span>'}</span></div></div>`,
    `<div class="status-row ${rtRowClass}"><span class="status-ico"><svg viewBox="0 0 20 20"><path d="M10 2.8 16.6 6v8L10 17.2 3.4 14V6L10 2.8ZM3.6 6.1 10 9.3l6.4-3.2M10 9.3v7.7"/></svg></span><div class="status-body"><strong>扩散模型运行时 · ${rt.any_diffusion_ready ? '已就绪' : '未接入'}</strong><span>${rt.any_diffusion_ready ? '已检测到仓库与权重，可按运行时契约切换生成后端。' : '当前生成走「本地风格模拟」引擎（受样本风格参数驱动，但不是扩散模型）。训练清单已导出，可在外部 GPU 环境运行 DiffBrush / One-DM。'}</span></div></div>`,
    `<div class="status-row ${vis.configured ? 'ok' : 'warn'}"><span class="status-ico"><svg viewBox="0 0 20 20"><path d="M3 6.5h3.2l1.2-1.8h5.2l1.2 1.8H17v9.8H3V6.5Z"/><circle cx="10" cy="11.2" r="3.1"/></svg></span><div class="status-body"><strong>GLM 识图 · ${vis.configured ? esc(vis.primary_model) : '未配置 Key'}</strong><span>${vis.configured ? (visLast ? (visLast.ok ? `连通正常 · ${fmt(visLast.elapsed_s, 1)}s · 识别结果「${esc(visLast.sample_text || '')}」` : `测试失败：${esc(visLast.error || '')}`) : '已配置 API Key，上传样本后自动逐行转写文字标签。') : '在 .env 中配置 ZHIPU_API_KEY 后即可自动转写样本文字。'}</span></div></div>`,
    `<div class="status-row ${placementOk ? 'ok' : ''}"><span class="status-ico"><svg viewBox="0 0 20 20"><path d="M3 16.5h14M4 16V9l6-5 6 5v7M8 16v-4h4v4"/></svg></span><div class="status-body"><strong>相机与纸张</strong><span>${placementOk ? `纸张已对准 · 偏转 ${fmt(ov.camera.placement.angle_deg, 1)}° · 中心 (${fmt(ov.camera.placement.cx, 1)}, ${fmt(ov.camera.placement.cy, 1)}) mm` : (hasPlacement ? '当前摆放记录与最新作品纸张尺寸不一致，需要重新对准。' : '尚未抓拍对准；合成演示相机可直接在「相机对准」页一键抓拍。')}</span></div></div>`,
  ].join('');

  const jobs = ov.jobs && ov.jobs.length ? `<div style="margin-top:16px"><div class="card-title-sm" style="margin-bottom:6px">最近任务</div>${ov.jobs.slice(0, 4).map((j) => `<div class="job-mini"><span class="dot ${j.status === 'done' ? 'dot-ok' : j.status === 'failed' ? 'dot-red' : 'dot-amber'}"></span><span class="muted" style="flex:1">${j.kind === 'train' ? '风格训练' : j.kind === 'ocr' ? '识图转写' : esc(j.kind)} · ${esc(j.message || '')}</span><span class="dim mono">${fmtDate(j.created_at).split(' ')[1] || ''}</span></div>`).join('')}</div>` : '';

  $('#view').innerHTML = `
    <div class="hero">
      <div class="hero-copy">
        <span class="eyebrow">BAMBU LAB × PERSONAL HANDWRITING</span>
        <h2 class="hero-title">把一个人的字，<br><em>写回纸上。</em></h2>
        <p class="hero-sub">用少量笔迹样本建立书写者风格，让文本变成带着温度的手写稿；再经矢量化、相机纸张对准与坐标变换，交给拓竹打印机一笔一画落到纸上。</p>
        <div class="hero-actions">
          <button class="btn btn-primary btn-lg" type="button" onclick="App.go('studio')">开始创作 <span aria-hidden="true">→</span></button>
          <button class="btn btn-ghost btn-lg" type="button" onclick="App.go('samples')">管理笔迹样本</button>
        </div>
        <div class="hero-tags"><span>采集 → 建模 → 打样 → 矢量 → 对准 → 落笔</span><span>${esc(S.meta.machine.label)}</span></div>
      </div>
      <div class="hero-paper-wrap">${heroPaper}${heroNote}</div>
    </div>

    <div class="stats-grid">
      <div class="stat-card card"><div class="stat-top"><span>笔迹样本</span><svg viewBox="0 0 20 20"><path d="M4 15.5c2-5.6 3.7-8.4 5.3-8.2 1.6.2 1.5 3.3-.4 8.4M11 9.6c2.7 1 4.2 2.7 4.6 5.2M4 4.5h12"/></svg></div><div class="stat-num">${c.samples}<small>张</small></div><div class="stat-sub">${c.profiles} 位写作者 · 当前档案 ${active ? esc(active.name) : '—'}</div></div>
      <div class="stat-card card"><div class="stat-top"><span>风格模型</span><svg viewBox="0 0 20 20"><path d="M10 2.8 16.6 6v8L10 17.2 3.4 14V6L10 2.8ZM10 9.3v7.7M3.6 6.1 10 9.3l6.4-3.2"/></svg></div><div class="stat-num">${c.models}<small>个</small></div><div class="stat-sub">${latestModel ? esc(latestModel.name) + ' · ' + (latestModel.backend === 'local_sim' ? '本地风格模拟' : esc(latestModel.backend)) : '尚未训练风格模型'}</div></div>
      <div class="stat-card card"><div class="stat-top"><span>生成作品</span><svg viewBox="0 0 20 20"><path d="M4 16.5h12M5 13.2l7.6-9.4 2.6 2.1-7.6 9.4-3.3.9.7-3Z"/></svg></div><div class="stat-num">${c.creations}<small>幅</small></div><div class="stat-sub">${c.vectors} 个矢量化版本 · GLM 识图已配置 ${vis.configured ? '是' : '否'}</div></div>
      <div class="stat-card card"><div class="stat-top"><span>上机任务</span><svg viewBox="0 0 20 20"><path d="M3 16.5h14M5 13V8.5h10V13M7 8.5V5h6v3.5M8.5 5V2.8h3V5"/></svg></div><div class="stat-num">${c.plots}<small>个</small></div><div class="stat-sub">G-code / .gcode.3mf 均可导出 · 冷机笔绘</div></div>
    </div>

    <div class="dash-grid">
      <div style="display:flex;flex-direction:column;gap:16px;min-width:0">
        <div class="card card-pad">
          <div class="card-head"><div><h3>生产流水线</h3><p>从一张手写照片，到拓竹热床上的一笔一画</p></div><span class="badge badge-dim">点击任意阶段前往</span></div>
          <div class="pipeline">${pipeline}</div>
        </div>
        <div class="card card-pad">
          <div class="card-head"><div><h3>最近作品</h3><p>风格打样稿 · 可继续矢量化与生成刀路</p></div><button class="btn btn-ghost btn-sm" onclick="App.go('studio')">创作台 →</button></div>
          ${works}
        </div>
      </div>
      <div class="card card-pad">
        <div class="card-head"><div><h3>运行状态</h3><p>本机环境、视觉模型与相机对齐</p></div><button class="btn btn-ghost btn-sm" onclick="App.go('models')">详情</button></div>
        <div class="status-list">${statusRows}</div>
        ${jobs}
      </div>
    </div>`;
}

function openCreation(id, route) {
  S.pendingCreationId = id; S.currentCreationId = id; S.currentVector = null; S.currentPlot = null; S.cam.autoDone = false;
  if (route === 'studio') { renderRoute(); } else { go(route || 'studio'); }
}

/* ====================================================================== shared selects */
function creationSelectHtml(creations, currentId, idAttr = 'creationSel', onChange = 'App.switchCreation') {
  if (!creations || !creations.length) return '';
  return `<select id="${idAttr}" onchange="${onChange}(this.value)" style="margin-bottom:12px">${creations.map((c) => `<option value="${c.id}" ${c.id === currentId ? 'selected' : ''}>${esc(truncate(c.title, 18))} · ${fmt(c.paper_w_mm, 0)}×${fmt(c.paper_h_mm, 0)} mm · ${fmtDate(c.created_at)}</option>`).join('')}</select>`;
}

async function switchCreation(id, route) {
  if (!id) return;
  S.currentCreationId = id; S.currentVector = null; S.currentPlot = null; S.cam.autoDone = false;
  if (route === 'studio') { await renderStudio(); } else { renderRoute(); }
}

async function loadCreations(pid, limit = 24) {
  return (await api(`/api/creations?profile_id=${pid}&limit=${limit}`)).creations;
}

async function resolveCreation(pid) {
  const creations = await loadCreations(pid);
  let cid = S.pendingCreationId || S.currentCreationId;
  S.pendingCreationId = null;
  if (cid && !creations.find((c) => c.id === cid)) cid = null;
  if (!cid && creations.length) cid = creations[0].id;
  if (!cid) return { creations, creation: null };
  const d = await api('/api/creations/' + cid);
  S.currentCreationId = cid; S.currentCreation = d.creation;
  return { creations, creation: d.creation, detail: d };
}

/* ====================================================================== samples */
const SAMPLE_TEMPLATES = null; // placeholder to keep linter calm

function sampleBadge(s) {
  const m = s.metrics || {};
  const q = m.quality || 0;
  const cls = q >= 82 ? 'ok' : q >= 68 ? 'amber' : '';
  return `<span class="badge ${cls}">${esc(m.grade || '—')} · ${q}</span>`;
}

function sampleCardHtml(s, i) {
  const m = s.metrics || {};
  const st = s.label_status;
  const labelCls = (st === 'pending' || st === 'failed' || !s.label) ? 'sample-label empty' : 'sample-label';
  let labelText;
  if (st === 'pending') labelText = '正在用 GLM 识图转写文字…';
  else if (st === 'failed') labelText = (m.ocr_error ? '识图失败：' + m.ocr_error : '暂未识别到文字，点击「重新识图」再试');
  else if (!s.label) labelText = '还没有文字标签';
  else labelText = s.label;
  let badge;
  if (st === 'done') badge = `<span class="badge badge-ok">已转写</span>`;
  else if (st === 'manual') badge = `<span class="badge badge-ok">人工校对</span>`;
  else if (st === 'seeded') badge = `<span class="badge badge-dim">预置标签</span>`;
  else if (st === 'pending') badge = `<span class="badge badge-amber"><span class="spinner" style="width:10px;height:10px;border-width:1.5px"></span> 识图中</span>`;
  else badge = `<span class="badge badge-red">识图失败</span>`;
  const ink = m.ink_hex || '#1a264e';
  return `<div class="sample-card" data-sample="${s.id}">
    <div class="sample-img" onclick="App.viewImage('${s.processed_url}','样本 ${String(i + 1).padStart(2, '0')} · ${esc(m.grade || '')} ${m.quality || ''}')">
      <img src="${s.processed_url}" alt="样本 ${i + 1}" loading="lazy">
      <span class="sample-badge">${esc(m.grade || '样本')} ${m.quality || ''}</span>
      <span class="sample-idx">S${String(i + 1).padStart(2, '0')}</span>
    </div>
    <div class="sample-body">
      <div class="${labelCls}">${esc(labelText)}</div>
      <div class="sample-meta">
        <span><i class="ink-dot" style="background:${esc(ink)};width:10px;height:10px"></i>${esc(ink)}</span>
        <span>右倾 ${m.slant_deg >= 0 ? '+' : ''}${fmt(m.slant_deg, 1)}°</span>
        <span>笔宽 ${fmt(m.weight, 2)}×</span>
        <span>${m.line_count || 1} 行</span>
      </div>
      <div class="sample-foot">
        <span class="label-src">${badge} <span class="dim" style="margin-left:4px">${s.label_model ? esc(truncate(s.label_model, 22)) : fmtDate(s.created_at)}</span></span>
        <span class="row" style="gap:2px">
          <button class="btn btn-ghost btn-icon" title="编辑文字标签" onclick="App.editLabel('${s.id}')"><svg viewBox="0 0 20 20"><path d="M4 16h12M5 13l7.5-9 2.6 2.1L7.6 15.1 5 15.8l.5-2.8Z"/></svg></button>
          <button class="btn btn-ghost btn-icon" title="用 GLM 识图重新转写" onclick="App.ocrSample('${s.id}', this)"><svg viewBox="0 0 20 20"><path d="M4 10a6 6 0 0 1 10.2-4.3M16 10a6 6 0 0 1-10.2 4.3M14.4 3.4v2.5h-2.5M5.6 16.6v-2.5h2.5"/></svg></button>
          <button class="btn btn-danger btn-icon" title="删除样本" onclick="App.deleteSample('${s.id}', this)"><svg viewBox="0 0 20 20"><path d="M4.5 6h11M8 6V4.2h4V6M6 6l.7 10h6.6L14 6M8.5 9v4.2M11.5 9v4.2"/></svg></button>
        </span>
      </div>
    </div>
  </div>`;
}

async function renderSamples() {
  const prof = await ensureProfile();
  if (!prof) {
    $('#view').innerHTML = `<div class="card card-pad"><div class="empty-state"><h4>还没有写作者档案</h4><p>先点左下角「当前写作者」新建一个档案。</p><button class="btn btn-primary" onclick="App.openProfileModal()">新建档案</button></div></div>`;
    return;
  }
  S.meta = await api('/api/meta');
  const [data, models] = await Promise.all([api(`/api/profiles/${prof.id}/samples`), api(`/api/models?profile_id=${prof.id}`)]);
  S.samples = data.samples; S.latestModel = data.latest_model; S.models = models.models;
  updateShell();
  const m = S.latestModel && S.latestModel.style;
  const styleChips = m ? `
    <div class="style-chips">
      <span class="chip">右倾角 <b>${m.slant_deg >= 0 ? '+' : ''}${fmt(m.slant_deg, 1)}°</b></span>
      <span class="chip">笔画粗细 <b>${fmt(m.weight, 2)}×</b></span>
      <span class="chip">抖动幅度 <b>${fmt(m.jitter, 2)}×</b></span>
      <span class="chip">墨色 <i class="ink-dot" style="background:${esc(m.ink_hex || '#1a264e')}"></i><b>${esc((m.ink_hex || '').toUpperCase())}</b></span>
      <span class="chip">样本均质 <b>${fmt(m.quality_avg, 1)}</b></span>
    </div>` : `<p class="help">还没有风格模型。上传样本后点击右上角「训练风格模型」，系统会聚合风格向量并导出扩散训练清单。</p>`;
  const modelBadge = S.latestModel ? `<span class="badge badge-amber">${S.latestModel.backend === 'local_sim' ? '本地风格模拟' : esc(S.latestModel.backend)}</span>` : '';

  const ocrJob = S.samplesUI.ocrJob;
  const ocrBar = ocrJob ? `<div class="ocr-bar" id="ocrBar"><span class="spinner"></span><span id="ocrBarText">GLM 识图转写中…</span><div class="progress" style="max-width:260px"><i id="ocrBarFill" style="width:${fmt(ocrJob.progress || 0, 0)}%"></i></div></div>` : '';
  const cards = S.samples.length
    ? `<div class="sample-grid">${S.samples.map((s, i) => sampleCardHtml(s, i)).join('')}</div>`
    : `<div class="card card-pad"><div class="empty-state"><div class="empty-mark"><svg viewBox="0 0 24 24"><path d="M5 19c2.4-6.8 4.5-10.2 6.5-10 2 .2 1.8 4-.5 10.2M14 12.2c3.2 1.2 5 3.2 5.5 6.3M5 5h14M5 21h14"/></svg></div><h4>先喂给模型几张你写的字</h4><p>白纸黑字、光线均匀的平拍或扫描图最好。一次 3–8 张，每张 3 行以上，能覆盖常用字与标点。上传后 GLM 会自动把每张图的文字逐行转写出来，作为训练标签。</p></div></div>`;

  $('#view').innerHTML = `
    <div class="page-lead">
      <div><h2>笔迹样本与风格模型</h2><p>上传真实手写图 → 系统自动去背景、估计倾斜角/笔画粗细/墨色 → GLM 识图自动标注文字 → 聚合风格向量并导出扩散训练清单。</p></div>
      <div class="row" style="gap:8px;flex-wrap:wrap">
        <button class="btn btn-ghost" type="button" onclick="App.startOcrAll()" ${S.samples.length ? '' : 'disabled'}>全部识图</button>
        <button class="btn btn-primary" type="button" onclick="App.startTraining()" ${S.samples.length ? '' : 'disabled'}>训练风格模型</button>
      </div>
    </div>

    <div class="card profile-hero">
      <div class="ph-left">
        <span class="ph-avatar">${esc(avatarChar(prof.name))}</span>
        <div style="min-width:0">
          <div class="ph-name">${esc(prof.name)} ${modelBadge}</div>
          <p class="ph-note">${esc(prof.note || '这个写作者还没有备注。')}</p>
          <div class="ph-stats">
            <div class="ph-stat"><b>${S.samples.length}</b><span>样本</span></div>
            <div class="ph-stat"><b>${S.models.length}</b><span>风格模型</span></div>
            <div class="ph-stat"><b>${S.samples.filter((s) => s.label && s.label_status !== 'pending').length}</b><span>已标注</span></div>
            <div class="ph-stat"><b>${S.latestModel ? 'v' + S.latestModel.version : '—'}</b><span>当前版本</span></div>
          </div>
        </div>
      </div>
      <div>
        ${styleChips}
        <div class="row" style="margin-top:13px;flex-wrap:wrap;gap:8px">
          ${S.latestModel ? `<a class="btn btn-ghost btn-sm" href="/api/models/${S.latestModel.id}/manifest" download>下载训练清单 JSON</a><button class="btn btn-ghost btn-sm" type="button" onclick="App.openProfileModal()">切换写作者</button>` : `<button class="btn btn-ghost btn-sm" type="button" onclick="App.openProfileModal()">切换写作者</button>`}
          <span class="help" style="align-self:center">${S.latestModel ? esc(S.latestModel.note || '') : ''}</span>
        </div>
      </div>
    </div>

    <div class="dropzone" id="dropzone" tabindex="0" role="button" aria-label="上传手写样本">
      <span class="dz-ico"><svg viewBox="0 0 24 24"><path d="M12 16V5M7.5 9.2 12 4.8l4.5 4.4M5 15.5V19h14v-3.5"/></svg></span>
      <div class="dz-text"><strong>拖拽或点击上传手写样本</strong><span>JPG / PNG / WEBP · 单张 ≤ 25 MB · 一次最多 20 张 · 自动清洗并调用 GLM 识图转写文字</span></div>
      <span class="badge badge-dim" id="dzStatus" style="margin-left:auto">未选择文件</span>
    </div>
    <input id="fileInput" type="file" accept="image/png,image/jpeg,image/webp,image/bmp" multiple hidden>

    ${ocrBar}
    ${cards}
    <p class="help" style="margin-top:16px">提示：样本预处理会裁掉多余白边并保留原墨色；「右倾角」为投影方差法估计，供风格渲染参考。训练清单包含清洗后的图片、labels.tsv、风格向量与推荐后端（DiffBrush / One-DM）。</p>`;

  const dz = $('#dropzone'), fi = $('#fileInput');
  if (dz && fi) {
    dz.addEventListener('click', () => fi.click());
    dz.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fi.click(); } });
    ['dragenter', 'dragover'].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add('drag'); }));
    ['dragleave', 'drop'].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove('drag'); }));
    dz.addEventListener('drop', (e) => { const files = Array.from(e.dataTransfer.files || []).filter((f) => f.type.startsWith('image/')); if (files.length) uploadSamples(files); else toast('请拖入图片文件', 'err'); });
    fi.addEventListener('change', () => { const files = Array.from(fi.files || []); fi.value = ''; if (files.length) uploadSamples(files); });
  }
  if (S.samplesUI.ocrJob) watchOcrJob(S.samplesUI.ocrJob.id);
}

async function uploadSamples(files) {
  const prof = S.profiles.find((p) => p.id === S.activeProfileId); if (!prof) return;
  files = files.slice(0, 20).filter((f) => f.size <= 25 * 1024 * 1024);
  if (!files.length) { toast('没有可上传的图片（单张需 ≤ 25 MB）', 'err'); return; }
  const dz = $('#dzStatus'); if (dz) dz.innerHTML = `<span class="spinner"></span> 上传处理中…`;
  const fd = new FormData();
  files.forEach((f) => fd.append('files', f, f.name));
  fd.append('auto_ocr', 'true');
  try {
    const res = await api(`/api/profiles/${prof.id}/samples`, { method: 'POST', form: fd });
    if (res.errors && res.errors.length) toast('部分文件失败：' + res.errors.slice(0, 2).join('；'), 'err', 5000);
    if (res.samples.length) toast(`已添加 ${res.samples.length} 张样本${res.ocr_job ? '，GLM 正在识图转写…' : ''}`, 'ok');
    if (res.ocr_job) S.samplesUI.ocrJob = res.ocr_job;
    await renderSamples();
  } catch (e) { toast(e.message, 'err', 5200); if (dz) dz.textContent = '上传失败'; }
}

function watchOcrJob(jobId) {
  let stopped = false, timer = null;
  const tick = async () => {
    if (stopped) return;
    let job;
    try { job = (await api('/api/jobs/' + jobId)).job; } catch (e) { return; }
    const bar = $('#ocrBar');
    if (bar) {
      const t = $('#ocrBarText'), f = $('#ocrBarFill');
      if (t) t.textContent = job.status === 'failed' ? ('识图任务失败：' + (job.error || job.message || '')) : (job.message || 'GLM 识图转写中…');
      if (f) f.style.width = `${Math.max(3, Math.min(100, job.progress || 0))}%`;
    }
    if (job.status === 'done' || job.status === 'failed') {
      S.samplesUI.ocrJob = null;
      const res = job.result || {};
      if (job.status === 'done') toast(`GLM 识图完成：成功 ${res.ok || 0} 张${res.failed ? `，失败 ${res.failed} 张` : ''}`, res.failed ? 'info' : 'ok');
      else toast('识图任务失败：' + (job.error || job.message || ''), 'err', 5000);
      if (S.route === 'samples') await renderSamples();
      return;
    }
    timer = setTimeout(tick, 600);
  };
  tick();
  onCleanup(() => { stopped = true; if (timer) clearTimeout(timer); });
}

async function startOcrAll() {
  const pid = S.activeProfileId; if (!pid) return;
  try {
    const r = await api(`/api/profiles/${pid}/ocr`, { method: 'POST', body: {} });
    S.samplesUI.ocrJob = r.job; toast('已开始逐张识图转写', 'info');
    await renderSamples();
  } catch (e) { toast(e.message, 'err'); }
}

async function ocrSample(sid, btn) {
  if (btn) { btn.disabled = true; btn.innerHTML = '<span class="spinner" style="width:12px;height:12px"></span>'; }
  try {
    await api(`/api/samples/${sid}/ocr`, { method: 'POST' });
    toast('识图转写完成', 'ok'); if (S.route === 'samples') await renderSamples();
  } catch (e) { toast(e.message, 'err', 5000); if (S.route === 'samples') await renderSamples(); }
}

function deleteSample(sid, btn) {
  confirmDialog('删除这张样本？', '样本图片、清洗稿和文字标签会一起删除；已经训练出的风格模型不会自动回滚。', '删除样本', async () => {
    App.closeModal();
    try { await api('/api/samples/' + sid, { method: 'DELETE' }); toast('样本已删除', 'ok'); if (S.route === 'samples') await renderSamples(); }
    catch (e) { toast(e.message, 'err'); }
  });
}

function editLabel(sid) {
  const s = S.samples.find((x) => x.id === sid); if (!s) return;
  openModal(`${modalHead('校对文字标签', `样本 ${s.filename} · 逐行转录，标点与换行尽量与图一致`)}
    <div class="modal-body"><textarea id="labelEditText" rows="14" style="min-height:280px;font-family:var(--serif);font-size:14px;line-height:1.9">${esc(s.label || '')}</textarea>
    <p class="help" style="margin-top:8px">人工校对后的标签会标记为「人工校对」，批量识图不会覆盖它。它只影响扩散训练清单里的文字标注，不影响风格参数提取。</p></div>
    <div class="modal-foot"><button class="btn btn-ghost" type="button" onclick="App.closeModal()">取消</button><button class="btn btn-primary" type="button" onclick="App.saveLabel('${sid}')">保存标签</button></div>`, 'wide');
}
async function saveLabel(sid) {
  const v = ($('#labelEditText') || {}).value || '';
  try { await api('/api/samples/' + sid, { method: 'PATCH', body: { label: v } }); App.closeModal(); toast('文字标签已保存', 'ok'); if (S.route === 'samples') await renderSamples(); }
  catch (e) { toast(e.message, 'err'); }
}

async function startTraining() {
  const pid = S.activeProfileId; if (!pid) return;
  if (!S.samples || !S.samples.length) return toast('请先上传至少 1 张笔迹样本', 'err');
  let job;
  try { job = (await api(`/api/profiles/${pid}/train`, { method: 'POST', body: { backend: 'auto' } })).job; }
  catch (e) { return toast(e.message, 'err'); }
  S.samplesUI.trainJob = job;
  const steps = [
    ['ts1', '校验样本质量与文字标签'],
    ['ts2', '聚合书写风格向量'],
    ['ts3', '匹配扩散运行时与推荐后端'],
    ['ts4', '导出扩散训练清单与数据集'],
    ['ts5', '注册风格模型'],
  ];
  openModal(`${modalHead('训练风格模型', `写作者：${S.profiles.find((p) => p.id === pid)?.name || ''} · 样本 ${S.samples.length} 张`)}
    <div class="modal-body">
      <div class="row" style="justify-content:space-between;margin-bottom:7px"><span id="trainMsg" class="muted" style="font-size:12.5px">准备开始…</span><span id="trainPct" class="mono" style="color:var(--amber-2);font-size:12px">0%</span></div>
      <div class="progress"><i id="trainFill" style="width:2%"></i></div>
      <div class="train-steps">${steps.map(([id, name]) => `<div class="train-step" id="${id}"><span class="ts-dot">·</span><span>${esc(name)}</span></div>`).join('')}</div>
      <div id="trainResult"></div>
      <p class="help" style="margin-top:12px">训练完成后会在 data/models/&lt;模型ID&gt;/ 生成 manifest.json、labels.tsv 与 dataset/ 图片，可直接交给 DiffBrush / One-DM 微调脚本。当前本机未接入扩散运行时，因此模型后端会注册为「本地风格模拟」，这是预期行为。</p>
    </div>
    <div class="modal-foot"><button class="btn btn-ghost" type="button" onclick="App.closeModal()">后台运行并关闭</button><button class="btn btn-primary" id="trainDoneBtn" type="button" onclick="App.closeModal()" disabled>完成</button></div>`);
  watchTrainingJob(job.id);
}

function watchTrainingJob(jobId) {
  let stopped = false, timer = null;
  const thresholds = [8, 24, 46, 65, 86];
  const setStep = (id, cls, mark) => { const el = document.getElementById(id); if (el) { el.className = 'train-step ' + cls; const d = el.querySelector('.ts-dot'); if (d) d.textContent = mark; } };
  const tick = async () => {
    if (stopped) return;
    let job;
    try { job = (await api('/api/jobs/' + jobId)).job; } catch (e) { timer = setTimeout(tick, 800); return; }
    const pct = job.progress || 0;
    const fill = $('#trainFill'), msg = $('#trainMsg'), pctEl = $('#trainPct');
    if (fill) fill.style.width = `${Math.max(2, Math.min(100, pct))}%`;
    if (msg) msg.textContent = job.message || '处理中…';
    if (pctEl) pctEl.textContent = `${Math.round(pct)}%`;
    thresholds.forEach((th, i) => {
      const id = 'ts' + (i + 1);
      if (job.status === 'done' || pct > th + 10) setStep(id, 'done', '✓');
      else if (pct >= th - 4) setStep(id, 'active', '·');
    });
    if (job.status === 'done') {
      stopped = true; S.samplesUI.trainJob = null;
      thresholds.forEach((_, i) => setStep('ts' + (i + 1), 'done', '✓'));
      const res = job.result || {};
      const resultEl = $('#trainResult');
      if (resultEl) resultEl.innerHTML = `<div class="note-box teal" style="margin-top:14px">${esc(job.message || '训练完成')} · 推荐扩散后端：<b>${esc(res.recommended_backend || 'diffbrush')}</b>。训练清单已写入 data/models/${esc(res.model_id || '')}/。</div>`;
      const btn = $('#trainDoneBtn'); if (btn) btn.disabled = false;
      toast(job.message || '风格模型已就绪', 'ok');
      if (S.route === 'samples') { await renderSamples(); }
      return;
    }
    if (job.status === 'failed') {
      stopped = true; S.samplesUI.trainJob = null;
      const resultEl = $('#trainResult');
      if (resultEl) resultEl.innerHTML = `<div class="note-box" style="margin-top:14px;border-color:rgba(226,115,98,.4);background:rgba(226,115,98,.08);color:#f2b3a8">训练失败：${esc(job.error || job.message || '未知错误')}</div>`;
      const btn = $('#trainDoneBtn'); if (btn) btn.disabled = false;
      toast('训练失败：' + (job.error || job.message || ''), 'err', 5000);
      return;
    }
    timer = setTimeout(tick, 420);
  };
  tick();
  onCleanup(() => { stopped = true; if (timer) clearTimeout(timer); });
}

function viewImage(url, title) {
  openModal(`${modalHead(title || '样本预览')}<div class="modal-body lightbox"><img src="${url}" alt="预览"></div><div class="modal-foot"><a class="btn btn-ghost" href="${url}" download>下载图片</a><button class="btn btn-primary" type="button" onclick="App.closeModal()">关闭</button></div>`, 'wide');
}

/* ====================================================================== studio */
const STUDIO_TEMPLATES = {
  letter: { title: '见字如面', text: '见字如面，纸短情长。\n愿你在每一个清晨，\n都能遇见更好的自己。\n\n—— 示例\n2026.12' },
  reading: { title: '读书笔记', text: '读书的意义，\n是让今天的自己\n比昨天更辽阔。\n\n慢慢来，比较快。' },
  wish: { title: '生日祝福', text: '保持热爱，\n奔赴下一场山海。\n愿所有努力都有回响，\n愿每一岁都奔走在自己的热爱里。' },
  note: { title: '今日便签', text: '今日事：\n一、把重要的事做完；\n二、把不重要的事放下；\n三、早点睡。' },
};
const PAPER_ORDER = ['a5', 'b6', 'a6', 'card', 'sq', 'a4'];

function defaultDraft(profile) {
  const fit = (S.meta.papers || []).filter((p) => p.fits);
  const pref = PAPER_ORDER.map((id) => fit.find((p) => p.id === id)).find(Boolean) || fit[0] || { id: 'a5', w: 148, h: 210 };
  const large = pref.w >= 140 ? 8.2 : 6.8;
  return {
    title: '', text: '', paper_id: pref.id, font_size_mm: large, line_spacing: 1.7, margin_mm: pref.w >= 140 ? 14 : 10,
    align: 'left', ink_color: '', paper_style: 'plain', seed: '', slant_override: '', jitter_override: '',
    backend: (S.meta && S.meta.glyph && S.meta.glyph.direct_ready) ? 'glyph_ttf' : ((S.meta && S.meta.glyph && S.meta.glyph.ready) ? 'glyph2hand' : 'local_sim'),
  };
}

function capacityInfo(d) {
  const p = (S.meta.papers || []).find((x) => x.id === d.paper_id);
  if (!p) return { lines: 0, cols: 0 };
  const usableW = Math.max(10, p.w - 2 * Number(d.margin_mm));
  const usableH = Math.max(10, p.h - 2 * Number(d.margin_mm) - Number(d.font_size_mm) * 0.6);
  return { lines: Math.max(1, Math.floor(usableH / (Number(d.font_size_mm) * Number(d.line_spacing))) + 1), cols: Math.max(1, Math.floor(usableW / (Number(d.font_size_mm) * 1.04))) };
}

function studioPreviewHtml(creation) {
  if (!creation) {
    return `<div class="stage-empty"><div class="big-glyph">字</div><h4 class="serif" style="color:#e7e0d4;font-size:18px">右手边会生成你的手写稿</h4><p class="help" style="max-width:360px;line-height:1.8">在左侧写下文本、选好纸张与版式，点击「生成手写稿」。不满意可以改随机种子或微调倾斜角与抖动幅度。</p></div>`;
  }
  const p = creation.params || {}, lay = p.layout || {}, su = p.style_used || {};
  return `<div class="paper-sheet"><img src="${creation.preview_url}" alt="${esc(creation.title)}"></div>`;
}

function studioMetaHtml(creation) {
  if (!creation) return `<span>引擎 <b>本地风格模拟</b></span><span>等待生成</span>`;
  const p = creation.params || {}, su = p.style_used || {};
  const eng = p.engine || (creation.backend === 'glyph2hand' ? 'Glyph2Hand 字形图生图' : '本地风格模拟');
  return `<span>引擎 <b>${esc(eng)}</b></span><span>像素 <b>${creation.width_px}×${creation.height_px}</b></span><span>排版 <b>${p.line_count || '—'} 行 / ${p.char_count || '—'} 字</b></span><span>墨色 <b>${esc((su.ink_hex || '').toUpperCase())}</b></span><span>底纸 <b>${p.paper_style === 'grid' ? '方格稿纸' : p.paper_style === 'ruled' ? '横线信纸' : '纯白'}</b></span><span>种子 <b>${esc(p.seed)}</b></span>`;
}

async function renderStudio() {
  const prof = await ensureProfile();
  S.meta = await api('/api/meta');
  updateShell();
  if (!prof) { $('#view').innerHTML = `<div class="card card-pad"><div class="empty-state"><h4>还没有写作者档案</h4><button class="btn btn-primary" onclick="App.openProfileModal()">新建档案</button></div></div>`; return; }
  const models = (await api(`/api/models?profile_id=${prof.id}`)).models;
  const latestModel = models[0] || null;
  if (!S.draft) S.draft = defaultDraft(prof);
  const d = S.draft;
  // 机型/纸张变化后确保当前选择仍然放得下
  const fitsMap = Object.fromEntries(S.meta.papers.map((p) => [p.id, p.fits]));
  if (!fitsMap[d.paper_id]) { const nd = defaultDraft(prof); d.paper_id = nd.paper_id; d.margin_mm = nd.margin_mm; }
  if (!d.ink_color && latestModel) d.ink_color = (latestModel.style || {}).ink_hex || '#1a264e';
  const gl = S.meta.glyph || { ready: false, direct_ready: false };
  if (!d.backend) d.backend = gl.direct_ready ? 'glyph_ttf' : (gl.ready ? 'glyph2hand' : 'local_sim');
  if (d.backend === 'glyph2hand' && !gl.ready) d.backend = gl.direct_ready ? 'glyph_ttf' : 'local_sim';
  if (d.backend === 'glyph_ttf' && !gl.direct_ready) d.backend = gl.ready ? 'glyph2hand' : 'local_sim';
  const backendHtml = (gl.direct_ready || gl.ready) ? `
    ${gl.direct_ready ? `<div class="backend-opt ${d.backend === 'glyph_ttf' ? 'active' : ''}" onclick="App.setBackend('glyph_ttf')"><span class="bo-radio"></span><div><b>最像 TTF 字形直出（推荐）</b><br><span class="tiny dim">逐字用「${esc(gl.font_name)}」栅格化并微调抖动；与本人细笔楷行书最接近，稳定可靠</span></div><small>${d.backend === 'glyph_ttf' ? '已选' : '可用'}</small></div>` : ''}
    ${gl.ready ? `<div class="backend-opt ${d.backend === 'glyph2hand' ? 'active' : ''}" onclick="App.setBackend('glyph2hand')"><span class="bo-radio"></span><div><b>Glyph2Hand 字形图生图（实验）</b><br><span class="tiny dim">「${esc(gl.model_font_name || '')}」字形 → 模型 → 手写单字；${gl.pairs} 对样本，验证 IoU ${gl.val_iou != null ? fmt(gl.val_iou, 3) : '—'}，输出仍模糊，仅供对比</span></div><small>${d.backend === 'glyph2hand' ? '已选' : '实验'}</small></div>` : ''}
    <div class="backend-opt ${d.backend === 'local_sim' ? 'active' : ''}" onclick="App.setBackend('local_sim')"><span class="bo-radio"></span><div><b>旧版：本地风格模拟</b><br><span class="tiny dim">整页楷体倾斜/抖动，与本人字体差异大</span></div><small>不推荐</small></div>` : `
    <div class="backend-opt active"><span class="bo-radio"></span><div><b>本地风格模拟</b><br><span class="tiny dim">字形字体尚未就绪，暂时回退旧引擎</span></div><small>可用</small></div>`;

  const prevId = S.currentCreationId;
  const { creations, creation } = await resolveCreation(prof.id);
  if (prevId !== S.currentCreationId) { S.currentVector = null; S.currentPlot = null; }
  const style = latestModel ? latestModel.style : null;

  const paperBtns = PAPER_ORDER.map((id) => S.meta.papers.find((p) => p.id === id)).filter(Boolean).map((p) => `
    <button type="button" class="paper-opt ${d.paper_id === p.id ? 'active' : ''}" data-pid="${p.id}" ${p.fits ? '' : 'disabled'} title="${esc(p.note)}${p.fits ? '' : ' · 超出当前机型热床'}" onclick="App.setPaper('${p.id}')">
      <b>${esc(p.label)}</b><small>${fmt(p.w, 0)}×${fmt(p.h, 0)} mm${p.fits ? '' : ' · 放不下'}</small>
    </button>`).join('');
  const cap = capacityInfo(d);

  $('#view').innerHTML = `
    <div class="page-lead">
      <div><h2>把文字写成你的字</h2><p>输入正文 → 选择纸张与版式 → 按字形链路生成手写稿：逐字取最接近本人笔迹的手写 TTF 字形（李国夫手写体）落成整页，或试用实验性 Glyph2Hand 字形图生图；再进入矢量化、相机对准与 G-code。</p></div>
      <div class="row" style="gap:8px"><button class="btn btn-ghost" type="button" onclick="App.go('samples')">笔迹样本</button><button class="btn btn-ghost" type="button" onclick="App.openProfileModal()">切换写作者</button></div>
    </div>
    <div class="bench">
      <div class="card panel">
        <div class="panel-title"><h3>创作参数</h3><span class="step-tag">STEP 03</span></div>
        <div class="note-box ${style ? 'teal' : ''}" style="margin-bottom:14px;padding:10px 12px">
          <div class="row" style="gap:8px"><span class="ink-dot" style="background:${esc(style ? style.ink_hex : '#e8b45a')}"></span><b style="color:#f1e9da">${esc(prof.name)}</b><span class="badge badge-amber" style="margin-left:auto">${latestModel ? esc(latestModel.name) : '未训练'}</span></div>
          <div class="tiny" style="margin-top:5px;opacity:.85">${style ? `右倾 ${style.slant_deg >= 0 ? '+' : ''}${fmt(style.slant_deg, 1)}° · 笔宽 ${fmt(style.weight, 2)}× · 抖动 ${fmt(style.jitter, 2)}×` : '还没有风格模型，请先到「笔迹样本」页训练。'}</div>
        </div>

        <div class="field"><label><span>正文内容</span><span class="val" id="charVal">${(d.text || '').length} 字</span></label>
          <div class="template-chips">${Object.entries(STUDIO_TEMPLATES).map(([k, t]) => `<button type="button" data-tpl="${k}" onclick="App.useTemplate('${k}')">${esc(t.title)}</button>`).join('')}</div>
          <textarea id="stText" rows="10" placeholder="在这里写下要手写的内容…&#10;支持中文、英文、数字与标点，换行会保留为分段。" oninput="App.draftInput()">${esc(d.text)}</textarea>
        </div>
        <div class="field"><label><span>作品标题（可选）</span></label><input id="stTitle" type="text" maxlength="60" value="${esc(d.title)}" placeholder="默认取正文前 14 个字" oninput="App.draftInput()"></div>

        <div class="field"><label><span>纸张（须放得进热床）</span><span class="val">${fmt((S.meta.papers.find((p) => p.id === d.paper_id) || {}).w, 0)}×${fmt((S.meta.papers.find((p) => p.id === d.paper_id) || {}).h, 0)} mm</span></label>
          <div class="paper-presets">${paperBtns}</div>
        </div>

        <div class="row-2">
          <div class="field"><label><span>字号</span><span class="val" id="stFontVal">${fmt(d.font_size_mm, 1)} mm</span></label><input id="stFont" type="range" min="4" max="16" step="0.2" value="${d.font_size_mm}" oninput="App.draftInput()"></div>
          <div class="field"><label><span>行距倍数</span><span class="val" id="stLineVal">${fmt(d.line_spacing, 2)}×</span></label><input id="stLine" type="range" min="1.1" max="2.6" step="0.05" value="${d.line_spacing}" oninput="App.draftInput()"></div>
        </div>
        <div class="row-2">
          <div class="field"><label><span>页边距</span><span class="val" id="stMarginVal">${fmt(d.margin_mm, 0)} mm</span></label><input id="stMargin" type="range" min="5" max="40" step="1" value="${d.margin_mm}" oninput="App.draftInput()"></div>
          <div class="field"><label><span>对齐</span></label><div class="seg" id="alignSeg"><button type="button" data-align="left" class="${d.align !== 'center' ? 'active' : ''}" onclick="App.setAlign('left')">左对齐</button><button type="button" data-align="center" class="${d.align === 'center' ? 'active' : ''}" onclick="App.setAlign('center')">居中</button></div></div>
        </div>
        <div class="field"><div class="field-label"><span>底纸预览（只影响展示图，不进入刀路）</span></div>
          <div class="seg" id="paperStyleSeg" style="width:100%">
            <button type="button" data-pstyle="plain" class="${(d.paper_style || 'plain') === 'plain' ? 'active' : ''}" onclick="App.setPaperStyle('plain')" style="flex:1">纯白</button>
            <button type="button" data-pstyle="grid" class="${d.paper_style === 'grid' ? 'active' : ''}" onclick="App.setPaperStyle('grid')" style="flex:1">方格稿纸</button>
            <button type="button" data-pstyle="ruled" class="${d.paper_style === 'ruled' ? 'active' : ''}" onclick="App.setPaperStyle('ruled')" style="flex:1">横线信纸</button>
          </div>
        </div>
        <div class="field"><label><span>墨色</span><span class="val" id="stInkVal">${esc((d.ink_color || '').toUpperCase())}</span></label>
          <div class="row"><input id="stInk" type="color" value="${/^#[0-9a-fA-F]{6}$/.test(d.ink_color || '') ? d.ink_color : '#1a264e'}" oninput="App.draftInput()"><button class="btn btn-ghost btn-sm" type="button" onclick="App.resetInk()">恢复样本墨色</button><span class="help" style="margin-left:auto">可覆盖风格模型提取的墨色</span></div>
        </div>

        <details class="adv"><summary>高级：种子与风格微调</summary><div>
          <div class="row-3">
            <div class="field"><label><span>随机种子</span></label><input id="stSeed" type="number" min="0" step="1" value="${esc(d.seed)}" placeholder="自动" oninput="App.draftInput()"></div>
            <div class="field"><label><span>倾斜角 °</span></label><input id="stSlant" type="number" min="-15" max="15" step="0.5" value="${esc(d.slant_override)}" placeholder="跟随风格" oninput="App.draftInput()"></div>
            <div class="field"><label><span>抖动幅度</span></label><input id="stJitter" type="number" min="0.3" max="2.2" step="0.05" value="${esc(d.jitter_override)}" placeholder="跟随风格" oninput="App.draftInput()"></div>
          </div>
          <p class="help">同一个种子会得到同一份手写稿；换种子可得到同一段文字的不同写法。</p>
        </div></details>

        <div class="field"><div class="field-label"><span>生成后端</span></div>
          <div class="backend-seg">${backendHtml}</div>
        </div>
        <div class="help" style="margin-bottom:12px">按当前版式约可容纳 <b class="mono" style="color:var(--amber-2)">${cap.lines}</b> 行 × 每行约 <b class="mono" style="color:var(--amber-2)">${cap.cols}</b> 个汉字（超出会自动报错，不会偷偷截断）。</div>
        <button class="btn btn-primary btn-lg btn-block" id="btnGenerate" type="button" onclick="App.generate()" ${latestModel ? '' : 'disabled'}>${latestModel ? '生成手写稿' : '请先训练风格模型'}</button>
        ${latestModel ? '' : `<p class="help" style="margin-top:8px;text-align:center">还没有风格模型，<a href="#/samples" style="color:var(--amber-2);border-bottom:1px dashed">去笔迹样本页训练 →</a></p>`}
      </div>

      <div class="bench-right">
        <div class="stage">
          <div class="stage-head"><div class="sh-title"><span class="badge badge-amber">打样预览</span><span id="pvTitle">${creation ? esc(creation.title) : '尚无作品'}</span></div>
            ${creation ? `<div class="row" style="gap:7px"><span class="badge badge-dim">${esc(creation.profile_name || prof.name)}</span><span class="badge badge-ok">${creation.latest_vector ? '已矢量化' : '待矢量化'}</span></div>` : ''}
          </div>
          <div class="stage-body" id="studioStage">${studioPreviewHtml(creation)}</div>
          <div class="stage-foot">
            <div class="meta-inline" id="studioMeta">${studioMetaHtml(creation)}</div>
            <div class="row" style="gap:7px;flex-wrap:wrap">
              ${creation ? `<a class="btn btn-ghost btn-sm" href="${creation.image_url}" download="inkplot_${creation.id}.png">下载 PNG</a><button class="btn btn-primary btn-sm" type="button" onclick="App.toVector()">矢量化 →</button>` : ''}
            </div>
          </div>
        </div>

        <div class="card card-pad" style="padding:14px 16px 10px">
          <div class="row" style="justify-content:space-between;margin-bottom:6px"><span class="card-title-sm">最近作品</span><span class="tiny dim">点击切换预览 · 共 ${creations.length} 幅</span></div>
          ${creations.length ? `<div class="recent-strip">${creations.map((c) => `<div class="recent-item ${creation && c.id === creation.id ? 'active' : ''}" onclick="App.loadCreation('${c.id}')"><div class="ri-thumb"><img src="${c.preview_url}" alt="${esc(c.title)}" loading="lazy"></div><div class="ri-title">${esc(c.title)}</div></div>`).join('')}</div>` : `<p class="help" style="padding:8px 2px 6px">还没有作品；生成第一幅后会出现在这里。</p>`}
        </div>
      </div>
    </div>`;
  bindStudio();
}

function bindStudio() {
  const ink = $('#stInk'); if (ink) ink.addEventListener('input', () => { const v = $('#stInkVal'); if (v) v.textContent = ink.value.toUpperCase(); });
}

function syncDraftFromDom() {
  if (!S.draft) S.draft = defaultDraft();
  const g = (id) => { const el = document.getElementById(id); return el ? el.value : ''; };
  S.draft.text = g('stText'); S.draft.title = g('stTitle');
  S.draft.font_size_mm = Number(g('stFont') || 8); S.draft.line_spacing = Number(g('stLine') || 1.7); S.draft.margin_mm = Number(g('stMargin') || 14);
  S.draft.ink_color = g('stInk') || ''; S.draft.seed = g('stSeed'); S.draft.slant_override = g('stSlant'); S.draft.jitter_override = g('stJitter');
  S.draft.paper_style = S.draft.paper_style || 'plain';
  return S.draft;
}

function draftInput() {
  const d = syncDraftFromDom();
  const cv = $('#charVal'); if (cv) cv.textContent = `${(d.text || '').length} 字`;
  const fv = $('#stFontVal'); if (fv) fv.textContent = `${fmt(d.font_size_mm, 1)} mm`;
  const lv = $('#stLineVal'); if (lv) lv.textContent = `${fmt(d.line_spacing, 2)}×`;
  const mv = $('#stMarginVal'); if (mv) mv.textContent = `${fmt(d.margin_mm, 0)} mm`;
  const iv = $('#stInkVal'); if (iv) iv.textContent = (d.ink_color || '').toUpperCase();
}

function setPaper(pid) { syncDraftFromDom(); S.draft.paper_id = pid; renderStudio(); }
function setAlign(v) { syncDraftFromDom(); S.draft.align = v; $$('#alignSeg button').forEach((b) => b.classList.toggle('active', b.dataset.align === v)); }
function setBackend(v) { syncDraftFromDom(); S.draft.backend = v; renderStudio(); }
function setPaperStyle(v) { syncDraftFromDom(); S.draft.paper_style = v; renderStudio(); }
function resetInk() { syncDraftFromDom(); const m = (S.models[0] || {}).style || {}; S.draft.ink_color = (m.ink_hex || '#1a264e').toLowerCase(); renderStudio(); }
function useTemplate(key) {
  const t = STUDIO_TEMPLATES[key]; if (!t) return;
  const ta = $('#stText'), ti = $('#stTitle'); if (ta) ta.value = t.text; if (ti && !ti.value) ti.value = t.title;
  draftInput(); toast('已填入示例文案，可直接修改', 'info', 2200);
}

async function generate() {
  const d = syncDraftFromDom();
  if (!d.text.trim()) return toast('请先写下要手写的文字', 'err');
  const prof = S.profiles.find((p) => p.id === S.activeProfileId); if (!prof) return;
  const paper = S.meta.papers.find((p) => p.id === d.paper_id); if (!paper) return toast('请选择纸张', 'err');
  if (!paper.fits) return toast('这张纸放不进当前机型的热床，请换小一号纸张', 'err');
  const btn = $('#btnGenerate'); if (btn) { btn.disabled = true; btn.innerHTML = '<span class="spinner"></span> 正在落笔生成…'; }
  const payload = {
    profile_id: prof.id, model_id: (S.models[0] || {}).id,
    title: d.title, text: d.text, paper_w: paper.w, paper_h: paper.h,
    margin_mm: d.margin_mm, font_size_mm: d.font_size_mm, line_spacing: d.line_spacing, align: d.align,
    ink_color: d.ink_color, paper_style: d.paper_style || 'plain', backend: d.backend || 'auto',
  };
  if (d.seed !== '' && d.seed != null) payload.seed = Number(d.seed);
  if (d.slant_override !== '') payload.slant_override = Number(d.slant_override);
  if (d.jitter_override !== '') payload.jitter_override = Number(d.jitter_override);
  try {
    const res = await api('/api/generate', { method: 'POST', body: payload });
    S.pendingCreationId = res.creation.id; S.currentCreationId = res.creation.id; S.currentVector = null; S.currentPlot = null;
    toast('手写稿已生成，可以继续矢量化', 'ok');
    await renderStudio();
  } catch (e) {
    toast(e.message, 'err', 5500);
    if (btn) { btn.disabled = false; btn.textContent = '生成手写稿'; }
  }
}

async function loadCreation(id) {
  S.pendingCreationId = id; S.currentCreationId = id; S.currentVector = null; S.currentPlot = null; S.cam.autoDone = false;
  await renderStudio();
}

function toVector() {
  const cid = S.currentCreationId || (S.currentCreation && S.currentCreation.id);
  if (!cid) return toast('请先生成一幅手写稿', 'err');
  S.pendingCreationId = cid; S.currentVector = null; S.currentPlot = null;
  go('vector');
}

/* ====================================================================== vector */
const VECTOR_DEFAULTS = { mode: 'centerline', rdp_mm: 0.14, prune_mm: 0.9, min_len_mm: 0.26, threshold: '' };

function loadImage(url) {
  return new Promise((resolve, reject) => { const im = new Image(); im.onload = () => resolve(im); im.onerror = () => reject(new Error('图片加载失败')); im.src = url; });
}

function fitCanvasSize(canvas, cssW, aspect) {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(cssW * dpr); canvas.height = Math.round(cssW * aspect * dpr);
  canvas.style.width = cssW + 'px'; canvas.style.height = Math.round(cssW * aspect) + 'px';
  return { w: cssW, h: cssW * aspect, dpr };
}

async function refreshVectorCanvas() {
  const canvas = $('#vecCanvas'); const vec = S.currentVector; if (!canvas || !vec) return;
  const view = S.vectorView || 'vector';
  const pW = Number(vec.paper_w_mm || 148), pH = Number(vec.paper_h_mm || 210);
  const scale = 3.2; // 内部像素 / mm（再按 DPR 放大绘制）
  const wrap = canvas.parentElement; const avail = Math.max(300, Math.min(760, (wrap ? wrap.clientWidth : 760) - 28));
  const cssW = Math.min(avail, 560); // 纸张画面宽度上限
  const W = cssW, H = cssW * pH / pW;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
  canvas.style.width = W + 'px'; canvas.style.height = Math.round(H) + 'px';
  canvas.style.maxHeight = 'none';
  const ctx = canvas.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const s = W / pW; const X = (x) => x * s, Y = (y) => y * s;

  let img = null;
  if (view !== 'vector' && S.currentCreation) { try { img = await loadImage(S.currentCreation.image_url); } catch (e) { img = null; } }
  if (view === 'vector' || !img) {
    ctx.fillStyle = '#0c1211'; ctx.fillRect(0, 0, W, H);
    ctx.strokeStyle = 'rgba(255,255,255,.045)'; ctx.lineWidth = 1;
    for (let x = 10; x < pW; x += 10) { ctx.beginPath(); ctx.moveTo(X(x), 0); ctx.lineTo(X(x), H); ctx.stroke(); }
    for (let y = 10; y < pH; y += 10) { ctx.beginPath(); ctx.moveTo(0, Y(y)); ctx.lineTo(W, Y(y)); ctx.stroke(); }
    ctx.strokeStyle = 'rgba(232,180,90,.18)'; ctx.setLineDash([5, 5]); ctx.strokeRect(X(4), Y(4), W - X(8), H - Y(8)); ctx.setLineDash([]);
  } else {
    ctx.fillStyle = '#f6f1e6'; ctx.fillRect(0, 0, W, H);
    ctx.drawImage(img, 0, 0, W, H);
    if (view === 'overlay') { ctx.fillStyle = 'rgba(246,241,230,.32)'; ctx.fillRect(0, 0, W, H); }
  }
  if (view === 'image') return;
  const paths = vec.paths || []; const closed = !!vec.closed;
  ctx.lineCap = 'round'; ctx.lineJoin = 'round';
  if (view === 'overlay') { ctx.strokeStyle = '#d24a2f'; ctx.fillStyle = '#d24a2f'; ctx.lineWidth = 1.6; ctx.globalAlpha = 0.92; }
  else { ctx.strokeStyle = '#f2c473'; ctx.fillStyle = '#f2c473'; ctx.lineWidth = 1.5; ctx.shadowColor = 'rgba(232,180,90,.45)'; ctx.shadowBlur = 4; }
  paths.forEach((p, pi) => {
    if (!p || !p.length) return;
    if (p.length === 1) { ctx.beginPath(); ctx.arc(X(p[0][0]), Y(p[0][1]), view === 'overlay' ? 1.8 : 2.1, 0, Math.PI * 2); ctx.fill(); return; }
    ctx.beginPath(); ctx.moveTo(X(p[0][0]), Y(p[0][1]));
    for (let i = 1; i < p.length; i++) ctx.lineTo(X(p[i][0]), Y(p[i][1]));
    if (closed) ctx.closePath();
    ctx.stroke();
    if (pi === 0) { ctx.save(); ctx.shadowBlur = 0; ctx.fillStyle = '#5ec9ae'; ctx.beginPath(); ctx.arc(X(p[0][0]), Y(p[0][1]), 3.6, 0, Math.PI * 2); ctx.fill(); ctx.restore(); }
  });
  ctx.shadowBlur = 0; ctx.globalAlpha = 1;
}

async function renderVector() {
  const prof = await ensureProfile(); if (!prof) return;
  S.meta = await api('/api/meta'); updateShell();
  const { creations, creation, detail } = await resolveCreation(prof.id);
  if (!creation) {
    $('#view').innerHTML = `<div class="card card-pad"><div class="empty-state"><div class="empty-mark"><svg viewBox="0 0 24 24"><path d="M4 19c3-8.5 5.5-12.8 8-12.4 2.5.4 2.2 5.2-.6 12.8M14.5 10.2c2.8 2.8 4.7 6 5.5 9.4"/><circle cx="5" cy="19" r="1.6"/><circle cx="19.8" cy="18.6" r="1.6"/></svg></div><h4>还没有可矢量化的手写稿</h4><p>先到创作台生成一幅手写稿，再回到这里提取单线笔画刀路。</p><button class="btn btn-primary" onclick="App.go('studio')">去创作台</button></div></div>`;
    return;
  }
  let vec = null;
  if (S.currentVector && S.currentVector.creation_id === creation.id) vec = S.currentVector;
  else if (detail.vectors && detail.vectors.length) {
    try { vec = (await api('/api/vectors/' + detail.vectors[0].id)).vector; S.currentVector = vec; } catch (e) { vec = null; }
  }
  S.vectorError = '';
  if (!vec) {
    const prefs = Object.assign({}, VECTOR_DEFAULTS, S.vectorPrefs || {});
    try {
      const res = await api('/api/vectorize', { method: 'POST', body: { creation_id: creation.id, mode: prefs.mode, rdp_mm: Number(prefs.rdp_mm), prune_mm: Number(prefs.prune_mm), min_len_mm: Number(prefs.min_len_mm), threshold: prefs.threshold === '' ? null : Number(prefs.threshold) } });
      vec = res.vector; S.currentVector = vec;
      creation.latest_vector = { id: vec.id, stats: vec.stats };
    } catch (e) { S.vectorError = e.message; }
  }
  const params = vec ? (vec.params || {}) : Object.assign({}, VECTOR_DEFAULTS, S.vectorPrefs || {});
  const st = vec ? (vec.stats || {}) : {};
  const mode = params.mode || 'centerline';
  const modeLabel = mode === 'centerline' ? '骨架中线' : '墨迹轮廓';
  const creationOpts = `<label class="field-label" style="margin-bottom:6px"><span>当前作品</span><span class="val">${fmt(creation.paper_w_mm, 0)}×${fmt(creation.paper_h_mm, 0)} mm</span></label>${creationSelectHtml(creations, creation.id, 'vecCreationSel', 'App.switchCreationTo')}`;

  const statsCells = vec ? `
    <div class="stat-strip">
      <div class="stat-cell"><span>路径数</span><b>${st.path_count || 0}<small>段</small></b></div>
      <div class="stat-cell"><span>节点数</span><b>${st.point_count || 0}<small>个</small></b></div>
      <div class="stat-cell"><span>墨线总长</span><b>${fmt(st.length_mm, 1)}<small>mm</small></b></div>
      <div class="stat-cell"><span>预估笔绘</span><b>${esc(fmtTime(st.est_seconds || 0))}</b></div>
    </div>` : '';

  $('#view').innerHTML = `
    <div class="page-lead">
      <div><h2>图像 → 单线矢量刀路</h2><p>笔绘不是喷墨：直接描字形外轮廓会得到「空心双线字」。默认用骨架细化提取笔画中心线，再在交叉口按直线原则合并、做 RDP 简化并贪心排序，让笔尖沿字的骨架走。</p></div>
      <div class="row"><button class="btn btn-ghost" type="button" onclick="App.go('studio')">← 创作台</button><button class="btn btn-ghost" type="button" onclick="App.openProfileModal()">切换写作者</button></div>
    </div>
    <div class="bench">
      <div class="card panel">
        <div class="panel-title"><h3>矢量化参数</h3><span class="step-tag">STEP 04</span></div>
        ${creationOpts}
        ${S.vectorError ? `<div class="note-box" style="border-color:rgba(226,115,98,.4);background:rgba(226,115,98,.08);color:#f2b3a8;margin-bottom:12px">自动矢量化失败：${esc(S.vectorError)}</div>` : ''}
        <div class="field"><div class="field-label"><span>提取模式</span></div>
          <div class="seg" id="vModeSeg" style="width:100%">
            <button type="button" data-mode="centerline" class="${mode === 'centerline' ? 'active' : ''}" onclick="App.setVMode('centerline')" style="flex:1">骨架中线 · 推荐</button>
            <button type="button" data-mode="outline" class="${mode === 'outline' ? 'active' : ''}" onclick="App.setVMode('outline')" style="flex:1">墨迹轮廓</button>
          </div>
        </div>
        <div class="field"><label><span>简化容差 RDP（越小越贴合）</span><span class="val" id="vRdpVal">${fmt(params.rdp_mm, 2)} mm</span></label><input id="vRdp" type="range" min="0.04" max="0.8" step="0.02" value="${params.rdp_mm}" oninput="$('#vRdpVal').textContent = fmt(this.value,2) + ' mm'"></div>
        <div class="field"><label><span>毛刺修剪（骨架端点短枝）</span><span class="val" id="vPruneVal">${fmt(params.prune_mm, 2)} mm</span></label><input id="vPrune" type="range" min="0.2" max="2.5" step="0.1" value="${params.prune_mm}" oninput="$('#vPruneVal').textContent = fmt(this.value,2) + ' mm'"></div>
        <div class="field"><label><span>最短笔画长度</span><span class="val" id="vMinVal">${fmt(params.min_len_mm, 2)} mm</span></label><input id="vMin" type="range" min="0.05" max="1" step="0.01" value="${params.min_len_mm}" oninput="$('#vMinVal').textContent = fmt(this.value,2) + ' mm'"></div>
        <div class="field"><label><span>二值化阈值（留空 = Otsu 自动）</span></label><input id="vThr" type="number" min="40" max="245" step="1" value="${params.threshold == null ? '' : params.threshold}" placeholder="自动"></div>
        <button class="btn btn-primary btn-block" id="btnVectorize" type="button" onclick="App.runVectorize()">生成矢量刀路</button>
        <p class="help" style="margin-top:9px">中心线：墨迹细化后保留单像素骨架，交叉口直连合并后做 RDP 与最近邻排序；轮廓：沿墨迹外缘与内孔描边并闭合。两种结果都可导出 SVG。</p>
        ${vec ? `<hr class="hr"><div class="kv">
          <div class="kv-row"><span>当前版本</span><b class="mono">${esc(vec.id)}</b></div>
          <div class="kv-row"><span>模式</span><b>${modeLabel}</b></div>
          <div class="kv-row"><span>空走行程</span><b class="mono">${fmt(st.travel_mm, 1)} mm</b></div>
          <div class="kv-row"><span>图稿范围</span><b class="mono">${(st.bounds_mm || []).map((v) => fmt(v, 1)).join(', ') || '—'} mm</b></div>
          <div class="kv-row"><span>矢量化耗时</span><b class="mono">${fmt(st.elapsed_s, 2)} s</b></div>
        </div>` : ''}
      </div>

      <div class="bench-right">
        ${vec ? `
        <div class="canvas-shell">
          <div class="canvas-top">
            <div class="row" style="gap:8px"><span class="card-title-sm">刀路预览</span><span class="badge badge-amber">${modeLabel}</span><span class="badge badge-dim">${esc(creation.title)}</span></div>
            <div class="row" style="gap:8px;flex-wrap:wrap">
              <div class="seg" id="vViewSeg">
                <button type="button" data-view="vector" class="${S.vectorView === 'vector' ? 'active' : ''}" onclick="App.setVectorView('vector')">矢量线稿</button>
                <button type="button" data-view="overlay" class="${S.vectorView === 'overlay' ? 'active' : ''}" onclick="App.setVectorView('overlay')">叠加原图</button>
                <button type="button" data-view="image" class="${S.vectorView === 'image' ? 'active' : ''}" onclick="App.setVectorView('image')">原图</button>
              </div>
            </div>
          </div>
          <div class="canvas-main"><canvas id="vecCanvas" aria-label="矢量刀路预览"></canvas></div>
          <div class="canvas-foot">
            <div class="legend"><span><i class="lg-line" style="border-color:#f2c473"></i>笔画中心线</span><span><i class="lg-swatch" style="background:#5ec9ae;border-radius:50%;width:8px;height:8px"></i>落笔起点</span><span>节点 ${st.point_count || 0} · 路径 ${st.path_count || 0}</span></div>
            <div class="row" style="gap:7px;flex-wrap:wrap">
              <a class="btn btn-ghost btn-sm" href="/api/vectors/${vec.id}/svg?download=1">下载 SVG</a>
              <a class="btn btn-ghost btn-sm" href="/api/vectors/${vec.id}/paths" download="inkplot_${vec.id}.paths.json">下载路径 JSON</a>
              <button class="btn btn-ghost btn-sm" type="button" onclick="App.viewSvgSource()">SVG 源码</button>
              <button class="btn btn-primary btn-sm" type="button" onclick="App.go('camera')">去相机对准 →</button>
            </div>
          </div>
        </div>
        <div class="card card-pad" style="padding:14px 16px">${statsCells}
          <p class="help" style="margin-top:10px">预估笔绘按 2400 mm/min 落笔速度、9000 mm/min 空走速度与每段抬落笔 0.38 s 估算；最终时间以上机任务页按你的笔高/速度重算为准。</p>
        </div>` : `
        <div class="card card-pad"><div class="empty-state"><div class="empty-mark"><svg viewBox="0 0 24 24"><path d="M4 19c3-8.5 5.5-12.8 8-12.4 2.5.4 2.2 5.2-.6 12.8M14.5 10.2c2.8 2.8 4.7 6 5.5 9.4"/></svg></div><h4>暂无矢量结果</h4><p>${S.vectorError ? '自动矢量化没有成功，请查看左侧报错并调整参数后重试。' : '点击左侧「生成矢量刀路」开始提取。'}</p></div></div>`}
      </div>
    </div>`;

  if (vec) refreshVectorCanvas();
  const seg = $('#vModeSeg'); if (seg) seg.dataset.mode = mode;
  onCleanup(() => {});
}

function setVMode(mode) {
  const seg = $('#vModeSeg'); if (seg) { seg.dataset.mode = mode; $$('#vModeSeg button').forEach((b) => b.classList.toggle('active', b.dataset.mode === mode)); }
  const rdp = $('#vRdp'); if (rdp && mode === 'outline' && Number(rdp.value) > 0.3) { rdp.value = '0.1'; $('#vRdpVal').textContent = '0.10 mm'; }
  if (rdp && mode === 'centerline' && Number(rdp.value) < 0.06) { rdp.value = '0.14'; $('#vRdpVal').textContent = '0.14 mm'; }
  S.vectorView = S.vectorView || 'vector';
}
function setVectorView(view) {
  S.vectorView = view; $$('#vViewSeg button').forEach((b) => b.classList.toggle('active', b.dataset.view === view)); refreshVectorCanvas();
}
async function switchCreationTo(id) { S.currentCreationId = id; S.pendingCreationId = null; S.currentVector = null; S.currentPlot = null; S.vectorView = 'vector'; await renderRoute(); }

async function runVectorize() {
  const creation = S.currentCreation; if (!creation) return toast('请先选择作品', 'err');
  const seg = $('#vModeSeg'); const mode = (seg && seg.dataset.mode) || 'centerline';
  const body = {
    creation_id: creation.id, mode,
    rdp_mm: Number($('#vRdp').value), prune_mm: Number($('#vPrune').value), min_len_mm: Number($('#vMin').value),
    threshold: ($('#vThr').value === '' ? null : Number($('#vThr').value)),
  };
  const btn = $('#btnVectorize'); if (btn) { btn.disabled = true; btn.innerHTML = '<span class="spinner"></span> 正在提取笔画骨架…'; }
  try {
    const res = await api('/api/vectorize', { method: 'POST', body });
    S.currentVector = res.vector; S.vectorPrefs = body; S.vectorView = 'vector';
    if (creation) creation.latest_vector = { id: res.vector.id, stats: res.vector.stats };
    toast(`矢量化完成：${res.vector.stats.path_count} 段笔画，墨线 ${fmt(res.vector.stats.length_mm, 1)} mm`, 'ok');
    await renderVector();
  } catch (e) {
    toast(e.message, 'err', 5200);
    if (btn) { btn.disabled = false; btn.textContent = '生成矢量刀路'; }
  }
}

async function viewSvgSource() {
  const vec = S.currentVector; if (!vec) return;
  let svg = vec.svg || '';
  if (!svg) { try { svg = await (await fetch(`/api/vectors/${vec.id}/svg`, { cache: 'no-store' })).text(); } catch (e) { svg = ''; } }
  const preview = svg.length > 40000 ? svg.slice(0, 40000) + '\n<!-- … 已截断，完整内容请下载 SVG -->' : svg;
  openModal(`${modalHead('SVG 源码', `矢量 ${vec.id} · 单位 mm，可直接用 Illustrator / Inkscape 编辑`)}<div class="modal-body"><pre class="code-box" style="max-height:55vh">${esc(preview)}</pre></div><div class="modal-foot"><a class="btn btn-ghost" href="/api/vectors/${vec.id}/svg?download=1">下载 SVG</a><button class="btn btn-primary" type="button" onclick="App.closeModal()">关闭</button></div>`, 'wide');
}

/* ====================================================================== camera / alignment */
function solveLinear(A, b) {
  const n = b.length; const M = A.map((row, i) => row.concat([b[i]]));
  for (let col = 0; col < n; col++) {
    let piv = col; for (let r = col + 1; r < n; r++) if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
    if (Math.abs(M[piv][col]) < 1e-12) return null;
    [M[col], M[piv]] = [M[piv], M[col]];
    const dv = M[col][col]; for (let j = col; j <= n; j++) M[col][j] /= dv;
    for (let r = 0; r < n; r++) { if (r === col) continue; const f = M[r][col]; if (!f) continue; for (let j = col; j <= n; j++) M[r][j] -= f * M[col][j]; }
  }
  return M.map((row) => row[n]);
}
function homographyFrom4(src, dst) {
  const A = [], b = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = src[i], [u, v] = dst[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]); b.push(v);
  }
  const h = solveLinear(A, b);
  if (!h) return [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  return [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1]];
}
function applyH(H, p) {
  const x = p[0], y = p[1], w = H[2][0] * x + H[2][1] * y + H[2][2] || 1e-12;
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / w, (H[1][0] * x + H[1][1] * y + H[1][2]) / w];
}
function mat3Mul(A, B) { const C = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) C[i][j] += A[i][k] * B[k][j]; return C; }
function inv3(m) {
  const [a, b, c] = m[0], [d, e, f] = m[1], [g, h, i] = m[2];
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C; if (Math.abs(det) < 1e-14) return [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  return [[A / det, (c * h - b * i) / det, (b * f - c * e) / det], [B / det, (a * i - c * g) / det, (c * d - a * f) / det], [C / det, (b * g - a * h) / det, (a * e - b * d) / det]];
}

async function renderCamera() {
  const prof = await ensureProfile(); if (!prof) return;
  S.meta = await api('/api/meta'); updateShell();
  const { creations, creation } = await resolveCreation(prof.id);
  if (!creation) {
    $('#view').innerHTML = `<div class="card card-pad"><div class="empty-state"><div class="empty-mark"><svg viewBox="0 0 24 24"><path d="M4 8h4l1.5-2.5h5L16 8h4v11H4V8Z"/><circle cx="12" cy="13.2" r="3.4"/></svg></div><h4>还没有需要对准的作品</h4><p>先到创作台生成一幅手写稿并完成矢量化，再回来用相机把纸张「按」到热床上。</p><button class="btn btn-primary" onclick="App.go('studio')">去创作台</button></div></div>`;
    return;
  }
  let state = await api('/api/camera/state');
  let placement = state.placement; let err = '';
  const mismatch = !placement || !placement.quad_bed_mm || Math.abs((placement.paper_w_mm || 0) - creation.paper_w_mm) > 0.6 || Math.abs((placement.paper_h_mm || 0) - creation.paper_h_mm) > 0.6;
  if (mismatch) {
    try {
      const r = await api('/api/camera/snapshot', { method: 'POST', body: { paper_w: creation.paper_w_mm, paper_h: creation.paper_h_mm, reangle: true } });
      placement = r.placement;
    } catch (e) { err = e.message; }
    state = await api('/api/camera/state'); if (!placement || err) placement = state.placement;
  }
  let vecData = null;
  if (creation.latest_vector) { try { vecData = (await api('/api/vectors/' + creation.latest_vector.id)).vector; } catch (e) { vecData = null; } }
  const prev = S.cam || {};
  S.cam = { state, placement, tipPx: prev.tipPx || null, edit: false, pickMode: false, vecData, error: err, dragIdx: null, currentQuad: null };
  renderCameraPage(creations, creation, state, placement, vecData, err);
  bindCamera();
}

function renderCameraPage(creations, creation, state, placement, vecData, err) {
  const cal = state.calibration, pd = state.plot_defaults, m = state.machine;
  const synthetic = state.camera_source === 'synthetic';
  const snapUrl = placement && placement.snapshot_url ? placement.snapshot_url : '';
  const conf = placement && placement.detection ? placement.detection.confidence : 0;
  const methodLabel = !cal ? '未标定' : cal.method === 'synthetic-demo' ? '演示相机标定' : cal.method === 'manual-4pt' ? '四点标定' : esc(cal.method);
  const thX = m.bed_w / 2, thY = m.bed_h / 2;
  const modelPaths = vecData && vecData.paths && vecData.paths.length;
  const detectBadge = placement && placement.detection ? `<span class="badge ${(placement.scale_ok === false) ? 'badge-red' : 'badge-ok'}">${placement.manual_adjusted ? '手动四角' : '自动检测'} · 置信 ${fmt(conf, 2)}</span>` : `<span class="badge badge-dim">未检测</span>`;
  const sizeBadge = placement && placement.scale_ok === false ? `<span class="badge badge-red">实测 ${fmt(placement.detected_w_mm, 1)}×${fmt(placement.detected_h_mm, 1)} mm ≠ 标称 ${fmt(placement.paper_w_mm, 0)}×${fmt(placement.paper_h_mm, 0)}</span>` : '';

  $('#view').innerHTML = `
    <div class="page-lead">
      <div><h2>相机对准：纸张 → 热床坐标</h2><p>外置相机随工具头俯拍热床。先用单应矩阵把画面像素映射到热床毫米，再检测纸张四角：图稿的纸张坐标会按这张纸在热床上的真实位置、旋转与透视变换，落笔点自动跟随；最后扣除笔尖相对工具头的偏移。</p></div>
      <div class="row"><button class="btn btn-ghost" type="button" onclick="App.go('vector')">← 矢量刀路</button><button class="btn btn-ghost" type="button" onclick="App.go('plot')">上机打印 →</button></div>
    </div>
    <div class="bench">
      <div style="display:flex;flex-direction:column;gap:14px;min-width:0">
        <div class="card panel">
          <div class="panel-title"><h3>要对准的作品</h3><span class="step-tag">STEP 05</span></div>
          ${creationSelectHtml(creations, creation.id, 'camCreationSel', 'App.switchCreationTo')}
          <div class="kv">
            <div class="kv-row"><span>纸张</span><b>${fmt(creation.paper_w_mm, 0)} × ${fmt(creation.paper_h_mm, 0)} mm</b></div>
            <div class="kv-row"><span>刀路叠加</span><b>${modelPaths ? `${vecData.stats.path_count || vecData.paths.length} 段 · ${vecData.stats.path_count ? '已矢量化' : ''}` : '尚未矢量化（可先对准纸张）'}</b></div>
            <div class="kv-row"><span>相机 / 机型</span><b>${synthetic ? '合成演示相机' : '外接真实相机'} · ${esc(m.label)}</b></div>
          </div>
          ${err ? `<div class="note-box" style="margin-top:12px;border-color:rgba(226,115,98,.4);background:rgba(226,115,98,.08);color:#f2b3a8">自动抓拍失败：${esc(err)}</div>` : ''}
        </div>

        <div class="card panel">
          <div class="panel-title"><h3>笔偏移校准</h3><span class="badge badge-dim">落笔点补偿</span></div>
          <div class="row-2">
            <div class="field"><label><span>笔尖 X 偏移 mm</span></label><input id="camOffX" type="number" step="0.5" value="${pd.pen_offset_x_mm}"></div>
            <div class="field"><label><span>笔尖 Y 偏移 mm</span></label><input id="camOffY" type="number" step="0.5" value="${pd.pen_offset_y_mm}"></div>
          </div>
          <p class="help" style="margin-bottom:10px">偏移 = 笔尖触纸点 − 工具头（相机）中心。Y 为负表示笔架装在喷头前方（靠前）。G-code 输出时工具头目标 = 落笔点 − 偏移。换笔架、换笔或重新装夹后必须重测。</p>
          <button class="btn btn-soft btn-block btn-sm" type="button" onclick="App.savePenManual()">保存笔偏移</button>
          <hr class="hr">
          <div class="field-label" style="margin-bottom:6px"><span>从画面取笔尖（真实相机）</span></div>
          <div class="row-2">
            <div class="field" style="margin-bottom:8px"><label><span>当前工具头 X mm</span></label><input id="camThX" type="number" step="0.5" value="${fmt(thX, 0)}"></div>
            <div class="field" style="margin-bottom:8px"><label><span>当前工具头 Y mm</span></label><input id="camThY" type="number" step="0.5" value="${fmt(thY, 0)}"></div>
          </div>
          <p class="help">把工具头移到已知坐标 (X, Y) 后抓拍，点下方「点击画面取笔尖」，再在画面里点笔尖触点；系统用单应矩阵把像素换成热床毫米并求差值。合成演示场景没有真实笔尖，此功能仅对真实相机有意义。</p>
        </div>

        <div class="card panel">
          <div class="panel-title"><h3>相机标定</h3><span class="badge ${cal ? 'badge-ok' : 'badge-red'}">${methodLabel}</span></div>
          <div class="kv">
            <div class="kv-row"><span>标定方式</span><b>${methodLabel}</b></div>
            <div class="kv-row"><span>画面尺寸</span><b class="mono">${cal ? cal.image_size.join(' × ') : '—'}</b></div>
            <div class="kv-row"><span>热床映射</span><b class="mono">${cal ? `[${cal.H_img_to_bed[0].map((v) => fmt(v, 4)).join(', ')}] …` : '—'}</b></div>
          </div>
          <div class="row" style="margin-top:12px;gap:8px;flex-wrap:wrap">
            <button class="btn btn-ghost btn-sm" type="button" onclick="App.openCalibWizard()">四点标定…</button>
            ${synthetic ? `<button class="btn btn-ghost btn-sm" type="button" onclick="App.resetDemoCal()">恢复演示标定</button>` : ''}
          </div>
          <p class="help" style="margin-top:9px">${synthetic ? '合成相机下，四点标定会展示一张带四个十字标记的空热床图；点击四个标记并保持默认毫米坐标即可得到真实可用的单应矩阵。' : '真实相机：把工具头移到能看到标定板的悬停位置，抓原图后依次点击热床上 4 个已知毫米坐标的基准点（左上、右上、右下、左下）。'}</p>
        </div>
      </div>

      <div class="bench-right">
        <div class="canvas-shell">
          <div class="canvas-top">
            <div class="row" style="gap:8px"><span class="card-title-sm">相机画面 · 纸张与刀路叠加</span>${detectBadge}${sizeBadge}</div>
            <div class="row" style="gap:7px"><span class="badge badge-dim">${synthetic ? '合成相机' : '实时抓拍'}</span><span class="badge badge-amber">${esc(creation.title)}</span></div>
          </div>
          ${S.cam.pickMode ? `<div class="pick-hint" style="margin:12px 14px 0">◎ 取笔尖模式：请在画面里点击笔尖接触纸面的位置（工具头坐标 ${fmt(thX, 0)}, ${fmt(thY, 0)} mm）</div>` : ''}
          <div style="padding:14px">
            ${snapUrl ? `<div class="camera-stage ${S.cam.pickMode ? 'picking' : ''}" id="camStage">
              <img class="cam-img" id="camImg" src="${snapUrl}" alt="相机快照">
              <canvas id="camCanvas"></canvas>
            </div>` : `<div class="camera-empty"><span>还没有相机画面</span><span class="help">点击下方「抓拍并检测」开始；合成演示相机会自动放一张纸到热床上。</span></div>`}
          </div>
          <div class="camera-bar">
            <button class="btn btn-primary btn-sm" type="button" onclick="App.camSnapshot(false)">抓拍并检测</button>
            ${synthetic ? `<button class="btn btn-ghost btn-sm" type="button" onclick="App.camSnapshot(true)">随机换一张摆放</button>` : ''}
            <label class="btn btn-ghost btn-sm" style="cursor:pointer">上传相机照片<input id="camUpload" type="file" accept="image/*" hidden></label>
            <span class="spacer"></span>
            <button class="btn btn-ghost btn-sm" type="button" id="camEditBtn" onclick="App.camToggleEdit()">手动微调四角</button>
            <button class="btn btn-soft btn-sm" type="button" id="camApplyBtn" onclick="App.camApplyQuad()" hidden>应用四角</button>
            <button class="btn btn-ghost btn-sm" type="button" id="camPickBtn" onclick="App.camTogglePick()">点击画面取笔尖</button>
          </div>
          <div class="canvas-foot">
            <div class="legend"><span><i class="lg-line teal"></i>纸张检测四角（可拖动）</span><span><i class="lg-line" style="border-color:#ffcf7a"></i>刀路投影</span><span>角点按 1→2→3→4 对应左上、右上、右下、左下</span></div>
            <button class="btn btn-primary btn-sm" type="button" onclick="App.go('plot')">生成上机任务 →</button>
          </div>
        </div>
        ${placement ? `<div class="card card-pad" style="padding:14px 16px">
          <div class="stat-strip">
            <div class="stat-cell"><span>纸张偏转角</span><b>${placement.angle_deg >= 0 ? '+' : ''}${fmt(placement.angle_deg, 2)}<small>°</small></b></div>
            <div class="stat-cell"><span>纸张中心</span><b>${fmt(placement.cx, 1)}, ${fmt(placement.cy, 1)}<small>mm</small></b></div>
            <div class="stat-cell"><span>实测边长</span><b>${fmt(placement.detected_w_mm, 1)}×${fmt(placement.detected_h_mm, 1)}<small>mm</small></b></div>
            <div class="stat-cell"><span>自动检测置信度</span><b>${fmt(conf, 2)}<small>${placement.scale_ok === false ? '需复核' : '比例吻合'}</small></b></div>
          </div>
          ${placement.ground_truth ? `<p class="help" style="margin-top:9px">合成真值：偏转角 ${fmt(placement.ground_truth.angle_deg, 2)}°，四角平均误差约 ${fmt((placement.quad_bed_mm || []).reduce((acc, p, i) => acc + Math.hypot(p[0] - placement.ground_truth.quad_bed_mm[i][0], p[1] - placement.ground_truth.quad_bed_mm[i][1]), 0) / 4, 2)} mm — 该误差会直接成为落笔偏差。</p>` : `<p class="help" style="margin-top:9px">纸张四角在热床坐标：${(placement.quad_bed_mm || []).map((p) => `(${fmt(p[0], 1)}, ${fmt(p[1], 1)})`).join('  ')}</p>`}
        </div>` : ''}
      </div>
    </div>`;
}

function bindCamera() {
  const img = $('#camImg'), canvas = $('#camCanvas');
  if (img && canvas) {
    if (img.complete && img.naturalWidth) App.camImgLoaded(); else img.addEventListener('load', () => App.camImgLoaded());
    canvas.addEventListener('pointerdown', (e) => {
      if (!S.cam.edit) return;
      const p = camEvtToImg(e); if (!p || !S.cam.currentQuad) return;
      const th = canvas.width * 0.035; let best = -1, bd = th * th;
      S.cam.currentQuad.forEach((q, i) => { const d = (q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2; if (d < bd) { bd = d; best = i; } });
      if (best >= 0) { S.cam.dragIdx = best; try { canvas.setPointerCapture(e.pointerId); } catch (err) { /* ignore */ } }
    });
    canvas.addEventListener('pointermove', (e) => {
      if (!S.cam.edit || S.cam.dragIdx == null) return;
      const p = camEvtToImg(e); if (!p) return;
      S.cam.currentQuad[S.cam.dragIdx] = p; drawCameraOverlay();
    });
    const endDrag = () => { if (S.cam.dragIdx != null) { S.cam.dragIdx = null; } };
    canvas.addEventListener('pointerup', endDrag); canvas.addEventListener('pointercancel', endDrag);
    canvas.addEventListener('click', (e) => {
      if (S.cam.edit || !S.cam.pickMode) return;
      const p = camEvtToImg(e); if (p) handlePenPick(p);
    });
  }
  const up = $('#camUpload');
  if (up) up.addEventListener('change', () => { const f = up.files && up.files[0]; up.value = ''; if (f) App.camUploadFile(f); });
}

function camEvtToImg(e) {
  const canvas = $('#camCanvas'); if (!canvas) return null;
  const r = canvas.getBoundingClientRect(); if (!r.width || !r.height) return null;
  const x = (e.clientX - r.left) / r.width * canvas.width, y = (e.clientY - r.top) / r.height * canvas.height;
  return [Math.max(0, Math.min(canvas.width, x)), Math.max(0, Math.min(canvas.height, y))];
}

function camImgLoaded() {
  const img = $('#camImg'), canvas = $('#camCanvas'); if (!img || !canvas) return;
  if (!img.naturalWidth) return;
  canvas.width = img.naturalWidth; canvas.height = img.naturalHeight;
  drawCameraOverlay();
}

function drawCameraOverlay() {
  const canvas = $('#camCanvas'); const cam = S.cam; if (!canvas) return;
  const W = canvas.width, H = canvas.height; if (!W || !H) return;
  const ctx = canvas.getContext('2d'); ctx.clearRect(0, 0, W, H);
  const state = cam.state, placement = cam.placement, cal = state && state.calibration;
  if (!cal || !placement) return;
  const Hm = cal.H_img_to_bed, Hinv = inv3(Hm);
  let quad = cam.currentQuad;
  if (!quad) {
    quad = placement.quad_img_px && placement.quad_img_px.length === 4 ? placement.quad_img_px.map((p) => [p[0], p[1]]) : placement.quad_bed_mm.map((p) => applyH(Hinv, p));
    cam.currentQuad = quad.map((p) => [p[0], p[1]]);
  }
  const quadBed = quad.map((p) => applyH(Hm, p));
  const kw = W / 1280;
  // 纸张多边形
  ctx.save();
  ctx.beginPath(); quad.forEach((p, i) => { if (i === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]); }); ctx.closePath();
  ctx.fillStyle = 'rgba(94,201,174,.10)'; ctx.fill();
  ctx.strokeStyle = cam.edit ? '#f2c473' : '#65d6bb'; ctx.lineWidth = 3.2 * kw; ctx.shadowColor = 'rgba(0,0,0,.5)'; ctx.shadowBlur = 6 * kw; ctx.stroke();
  ctx.restore();
  // 刀路投影
  const vec = cam.vecData;
  if (vec && vec.paths && vec.paths.length) {
    const pW = Number(vec.paper_w_mm || placement.paper_w_mm), pH = Number(vec.paper_h_mm || placement.paper_h_mm);
    const Hpb = homographyFrom4([[0, 0], [pW, 0], [pW, pH], [0, pH]], quadBed);
    const Hpi = mat3Mul(Hinv, Hpb);
    ctx.save(); ctx.lineCap = 'round'; ctx.lineJoin = 'round'; ctx.strokeStyle = '#ffcf7a'; ctx.fillStyle = '#ffcf7a'; ctx.lineWidth = 2.1 * kw; ctx.globalAlpha = .95;
    ctx.shadowColor = 'rgba(0,0,0,.55)'; ctx.shadowBlur = 3 * kw;
    vec.paths.forEach((p) => {
      if (!p || !p.length) return;
      if (p.length === 1) { const q = applyH(Hpi, p[0]); ctx.beginPath(); ctx.arc(q[0], q[1], 2.4 * kw, 0, Math.PI * 2); ctx.fill(); return; }
      ctx.beginPath(); p.forEach((pt, i) => { const q = applyH(Hpi, pt); if (i === 0) ctx.moveTo(q[0], q[1]); else ctx.lineTo(q[0], q[1]); }); ctx.stroke();
    });
    ctx.restore();
  }
  // 四角手柄
  ctx.save(); ctx.font = `600 ${13 * kw}px "Microsoft YaHei", sans-serif`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  quad.forEach((p, i) => {
    const r = (cam.edit ? 14 : 11) * kw;
    ctx.beginPath(); ctx.arc(p[0], p[1], r + 2.5 * kw, 0, Math.PI * 2); ctx.fillStyle = 'rgba(9,14,13,.85)'; ctx.fill();
    ctx.beginPath(); ctx.arc(p[0], p[1], r, 0, Math.PI * 2); ctx.fillStyle = cam.edit ? '#e8b45a' : '#13211d'; ctx.fill();
    ctx.lineWidth = 2.4 * kw; ctx.strokeStyle = cam.edit ? '#2a1b08' : '#65d6bb'; ctx.stroke();
    ctx.fillStyle = cam.edit ? '#24180a' : '#d8efe8'; ctx.fillText(String(i + 1), p[0], p[1] + 0.5 * kw);
  });
  ctx.restore();
  // 笔尖拾取十字
  if (cam.tipPx) {
    const [x, y] = cam.tipPx; const r = 15 * kw;
    ctx.save(); ctx.strokeStyle = '#ff8f7a'; ctx.lineWidth = 2.6 * kw; ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(x - r * 1.5, y); ctx.lineTo(x + r * 1.5, y); ctx.moveTo(x, y - r * 1.5); ctx.lineTo(x, y + r * 1.5); ctx.stroke(); ctx.restore();
  }
}

async function camSnapshot(reangle) {
  const c = S.currentCreation; if (!c) return;
  try {
    const r = await api('/api/camera/snapshot', { method: 'POST', body: { paper_w: c.paper_w_mm, paper_h: c.paper_h_mm, reangle: !!reangle } });
    toast(`已抓拍并检测：偏转 ${fmt(r.placement.angle_deg, 2)}°，置信度 ${fmt(r.detection.confidence, 2)}`, 'ok');
    await renderCamera();
  } catch (e) { toast(e.message, 'err', 5500); }
}

async function camUploadFile(file) {
  const c = S.currentCreation; if (!c) return;
  const fd = new FormData(); fd.append('file', file, file.name); fd.append('paper_w', c.paper_w_mm); fd.append('paper_h', c.paper_h_mm);
  try {
    const r = await api('/api/camera/detect-upload', { method: 'POST', form: fd });
    toast(`已检测上传照片中的纸张，偏转 ${fmt(r.placement.angle_deg, 2)}°`, 'ok');
    await renderCamera();
  } catch (e) { toast(e.message, 'err', 5500); }
}

function camToggleEdit() {
  S.cam.edit = !S.cam.edit; S.cam.pickMode = false; S.cam.dragIdx = null;
  const b = $('#camEditBtn'), a = $('#camApplyBtn'), p = $('#camPickBtn'), st = $('#camStage');
  if (b) { b.classList.toggle('btn-soft', S.cam.edit); b.textContent = S.cam.edit ? '退出微调' : '手动微调四角'; }
  if (a) a.hidden = !S.cam.edit;
  if (p) p.classList.remove('btn-soft');
  if (st) st.classList.remove('picking');
  drawCameraOverlay();
  if (S.cam.edit) toast('拖动画面中的四个圆点调整纸张边界，完成后点「应用四角」', 'info', 3500);
}

async function camApplyQuad() {
  const c = S.currentCreation, p = S.cam.placement, cam = S.cam; if (!c || !p || !cam.currentQuad) return;
  try {
    const r = await api('/api/camera/placement', { method: 'PUT', body: { quad_img_px: cam.currentQuad, paper_w: c.paper_w_mm, paper_h: c.paper_h_mm, snapshot: { snapshot_url: p.snapshot_url, snapshot_path: p.snapshot_path, image_width: p.image_width, image_height: p.image_height, source: p.source } } });
    toast(`四角已应用：偏转 ${fmt(r.placement.angle_deg, 2)}°，中心 (${fmt(r.placement.cx, 1)}, ${fmt(r.placement.cy, 1)}) mm`, 'ok');
    await renderCamera();
  } catch (e) { toast(e.message, 'err'); }
}

function camTogglePick() {
  S.cam.pickMode = !S.cam.pickMode; S.cam.edit = false; S.cam.tipPx = null;
  const p = $('#camPickBtn'), st = $('#camStage'), b = $('#camEditBtn'), a = $('#camApplyBtn');
  if (p) p.classList.toggle('btn-soft', S.cam.pickMode);
  if (st) st.classList.toggle('picking', S.cam.pickMode);
  if (b) { b.classList.remove('btn-soft'); b.textContent = '手动微调四角'; }
  if (a) a.hidden = true;
  renderCameraPageRefreshHint();
}
function renderCameraPageRefreshHint() {
  // 轻量更新取笔尖提示条，不重绘整个页面以保留当前画面
  const shell = $('.bench-right .canvas-shell'); if (!shell) return;
  const old = $('.pick-hint', shell); if (old) old.remove();
  if (S.cam.pickMode && S.cam.state && S.cam.placement) {
    const div = document.createElement('div'); div.className = 'pick-hint'; div.style.margin = '12px 14px 0';
    div.textContent = '◎ 取笔尖模式：请在画面里点击笔尖接触纸面的位置（先确认左侧「当前工具头 X / Y」与抓拍时的工具头坐标一致）';
    shell.insertBefore(div, shell.children[1]);
  }
  drawCameraOverlay();
}

async function handlePenPick(p) {
  const tx = Number(($('#camThX') || {}).value || 0), ty = Number(($('#camThY') || {}).value || 0);
  S.cam.pickMode = false; S.cam.tipPx = p; drawCameraOverlay();
  try {
    const r = await api('/api/camera/calibrate-pen', { method: 'POST', body: { tip_px: p, toolhead_x: tx, toolhead_y: ty } });
    toast(`笔偏移已更新：X ${fmt(r.pen_offset[0], 2)} mm · Y ${fmt(r.pen_offset[1], 2)} mm（笔尖像素 → 热床 ${fmt(r.tip_bed_mm[0], 1)}, ${fmt(r.tip_bed_mm[1], 1)} mm）`, 'ok', 5200);
    await renderCamera();
  } catch (e) { toast(e.message, 'err'); }
}

async function savePenManual() {
  const ox = Number(($('#camOffX') || {}).value), oy = Number(($('#camOffY') || {}).value);
  if (!isFinite(ox) || !isFinite(oy)) return toast('笔偏移必须是数字', 'err');
  try { await api('/api/plot/defaults', { method: 'PUT', body: { pen_offset_x_mm: ox, pen_offset_y_mm: oy } }); toast('笔偏移已保存，将在生成 G-code 时生效', 'ok'); await renderCamera(); }
  catch (e) { toast(e.message, 'err'); }
}

async function resetDemoCal() {
  try { await api('/api/camera/calibrate', { method: 'POST', body: { simulated: true } }); toast('已恢复演示相机标定', 'ok'); await renderCamera(); }
  catch (e) { toast(e.message, 'err'); }
}

async function openCalibWizard() {
  let raw;
  try { raw = (await api('/api/camera/raw', { method: 'POST', body: {} })).snapshot; } catch (e) { return toast(e.message, 'err', 5000); }
  const state = S.cam.state || {}; const machine = state.machine || S.meta.machine;
  const demo = state.demo_corners_bed || [[16, 16], [machine.bed_w - 16, 16], [machine.bed_w - 16, machine.bed_h - 16], [16, machine.bed_h - 16]];
  S.calib = { raw, pts: [], beds: demo.map((p) => [p[0], p[1]]), imgW: raw.width, imgH: raw.height };
  const rows = [0, 1, 2, 3].map((i) => `<div class="calib-point"><span class="cp-idx">${i + 1}</span><span class="mono dim" id="cpPix${i}" style="font-size:11px">未点击</span><input id="cpBx${i}" type="number" step="0.5" value="${demo[i][0]}" title="热床 X mm"><input id="cpBy${i}" type="number" step="0.5" value="${demo[i][1]}" title="热床 Y mm"></div>`).join('');
  openModal(`${modalHead('四点标定：画面像素 ↔ 热床毫米', `当前机型 ${machine.label} · ${machine.bed_w}×${machine.bed_h} mm · 画面 ${raw.width}×${raw.height}`)}
    <div class="modal-body">
      <div class="calib-wizard">
        <div>
          <div class="calib-stage" id="calibStage"><img id="calibImg" src="${raw.url}" alt="原始画面"><canvas id="calibCanvas"></canvas></div>
          <p class="help" id="calibHint" style="margin-top:8px">请按 ① 左上 → ② 右上 → ③ 右下 → ④ 左下 的顺序，在画面中点击 4 个已知热床坐标的基准点。已选 0 / 4。</p>
        </div>
        <div>
          <div class="note-box" style="margin-bottom:10px">${state.camera_source === 'synthetic' ? '合成演示相机：空热床四角各有一个小十字，默认毫米坐标 (16,16)、(W−16,16)、(W−16,H−16)、(16,H−16) 就是这些十字的真实位置。逐个点中四个十字即可；也可以直接关闭本窗口并使用当前演示标定。' : '真实相机：请先在热床上放置标定参照（例如在 Bambu Studio 里打印 4 个已知坐标的十字，或直接用热床网格已知点）。X 向右、Y 向后，原点在热床前左角。'}</div>
          <div class="calib-point" style="color:var(--dim);font-size:11px"><span></span><span>画面像素</span><span>热床 X (mm)</span><span>热床 Y (mm)</span></div>
          <div class="calib-points">
            ${[0, 1, 2, 3].map((i) => `<div class="calib-point"><span class="cp-idx">${i + 1}</span><span class="mono dim" id="cpPix${i}" style="font-size:11px">未点击</span><input id="cpBx${i}" type="number" step="0.5" value="${demo[i][0]}" title="热床 X mm" oninput="App.calibBedInput(${i})"><input id="cpBy${i}" type="number" step="0.5" value="${demo[i][1]}" title="热床 Y mm" oninput="App.calibBedInput(${i})"></div>`).join('')}
          </div>
          <p class="help" style="margin-top:10px">点错可「清空重选」。保存后旧的纸张摆放记录会失效，系统会重新抓拍检测。</p>
        </div>
      </div>
    </div>
    <div class="modal-foot"><button class="btn btn-ghost" type="button" onclick="App.calibClear()">清空重选</button><button class="btn btn-ghost" type="button" onclick="App.closeModal()">取消</button><button class="btn btn-primary" id="calibSaveBtn" type="button" onclick="App.saveCalibration()" disabled>保存标定</button></div>`, 'xwide');
  const img = $('#calibImg'), cv = $('#calibCanvas'), stage = $('#calibStage');
  const onReady = () => { cv.width = img.naturalWidth || raw.width; cv.height = img.naturalHeight || raw.height; drawCalibOverlay(); };
  if (img.complete && img.naturalWidth) onReady(); else img.addEventListener('load', onReady);
  stage.addEventListener('click', (e) => {
    if (!S.calib || S.calib.pts.length >= 4) return;
    const r = cv.getBoundingClientRect(); if (!r.width) return;
    const x = (e.clientX - r.left) / r.width * cv.width, y = (e.clientY - r.top) / r.height * cv.height;
    S.calib.pts.push([Math.round(x * 10) / 10, Math.round(y * 10) / 10]);
    updateCalibUI(); drawCalibOverlay();
  });
}

function drawCalibOverlay() {
  const cv = $('#calibCanvas'); const c = S.calib; if (!cv || !c) return;
  const W = cv.width, H = cv.height; const ctx = cv.getContext('2d'); ctx.clearRect(0, 0, W, H);
  const kw = W / 1280;
  c.pts.forEach((p, i) => {
    if (i > 0) { ctx.beginPath(); ctx.moveTo(c.pts[i - 1][0], c.pts[i - 1][1]); ctx.lineTo(p[0], p[1]); ctx.strokeStyle = 'rgba(232,180,90,.55)'; ctx.lineWidth = 2 * kw; ctx.setLineDash([6 * kw, 5 * kw]); ctx.stroke(); ctx.setLineDash([]); }
    ctx.beginPath(); ctx.arc(p[0], p[1], 16 * kw, 0, Math.PI * 2); ctx.fillStyle = 'rgba(9,14,13,.78)'; ctx.fill();
    ctx.beginPath(); ctx.arc(p[0], p[1], 12 * kw, 0, Math.PI * 2); ctx.fillStyle = '#e8b45a'; ctx.fill();
    ctx.fillStyle = '#24180a'; ctx.font = `700 ${14 * kw}px "Microsoft YaHei", sans-serif`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText(String(i + 1), p[0], p[1] + 0.5 * kw);
  });
}
function updateCalibUI() {
  const c = S.calib; if (!c) return;
  c.pts.forEach((p, i) => { const el = document.getElementById('cpPix' + i); if (el) el.textContent = `${fmt(p[0], 1)}, ${fmt(p[1], 1)}`; });
  const hint = $('#calibHint'); if (hint) hint.textContent = c.pts.length >= 4 ? '已选 4 / 4。确认右侧每个点的热床毫米坐标后点击「保存标定」。' : `请按 ① 左上 → ② 右上 → ③ 右下 → ④ 左下 的顺序点击基准点。已选 ${c.pts.length} / 4。`;
  const btn = $('#calibSaveBtn'); if (btn) btn.disabled = !(c.pts.length === 4);
}
function calibClear() { if (!S.calib) return; S.calib.pts = []; updateCalibUI(); drawCalibOverlay(); }
function calibBedInput(i) {
  if (!S.calib) return;
  const x = Number(($('#cpBx' + i) || {}).value), y = Number(($('#cpBy' + i) || {}).value);
  if (isFinite(x) && isFinite(y)) S.calib.beds[i] = [x, y];
}
async function saveCalibration() {
  const c = S.calib; if (!c || c.pts.length !== 4) return toast('请先在画面中点击 4 个基准点', 'err');
  const beds = [];
  for (let i = 0; i < 4; i++) { const x = Number(($('#cpBx' + i) || {}).value), y = Number(($('#cpBy' + i) || {}).value); if (!isFinite(x) || !isFinite(y)) return toast(`第 ${i + 1} 个热床坐标不完整`, 'err'); beds.push([x, y]); }
  // 简单共线校验
  const area = Math.abs((c.pts[1][0] - c.pts[0][0]) * (c.pts[2][1] - c.pts[0][1]) - (c.pts[2][0] - c.pts[0][0]) * (c.pts[1][1] - c.pts[0][1]));
  if (area < 400) return toast('前三个点太接近或共线，请重新选点', 'err');
  try {
    await api('/api/camera/calibrate', { method: 'POST', body: { image_size: [c.imgW, c.imgH], img_points: c.pts, bed_points: beds, method: 'manual-4pt' } });
    App.closeModal(); S.calib = null; toast('相机标定已保存', 'ok'); await renderCamera();
  } catch (e) { toast(e.message, 'err', 5000); }
}

/* ====================================================================== plotter */
async function renderPlot() {
  const prof = await ensureProfile(); if (!prof) return;
  S.meta = await api('/api/meta'); updateShell();
  const { creations, creation } = await resolveCreation(prof.id);
  if (!creation) {
    $('#view').innerHTML = `<div class="card card-pad"><div class="empty-state"><div class="empty-mark"><svg viewBox="0 0 24 24"><path d="M4 19h16M6 16V9.5h12V16M8 9.5V6h8v3.5M10 6V3.5h4V6M9 16v-2.6h6V16"/></svg></div><h4>还没有作品可上机</h4><p>创作台写一幅手写稿，经矢量化与相机对准后，就能生成拓竹可读的 G-code 与 .gcode.3mf。</p><button class="btn btn-primary" onclick="App.go('studio')">去创作台</button></div></div>`;
    return;
  }
  if (!creation.latest_vector) {
    $('#view').innerHTML = `<div class="page-lead"><div><h2>上机打印</h2><p>先生成矢量刀路，再回来把纸面坐标变成拓竹工具头的运动。</p></div></div><div class="card card-pad"><div class="empty-state"><div class="empty-mark"><svg viewBox="0 0 24 24"><path d="M4 19c3-8.5 5.5-12.8 8-12.4 2.5.4 2.2 5.2-.6 12.8M14.5 10.2c2.8 2.8 4.7 6 5.5 9.4"/></svg></div><h4>还差一步：矢量化</h4><p>作品「${esc(creation.title)}」还没有矢量刀路。点下方按钮会自动提取一次默认的中心线刀路。</p><button class="btn btn-primary" onclick="App.toVector()">去矢量化「${esc(truncate(creation.title, 12))}」</button></div></div>`;
    return;
  }
  const [plotList, camState] = await Promise.all([api('/api/plots'), api('/api/camera/state')]);
  const found = plotList.plots.find((p) => p.creation_id === creation.id && p.vector_id === creation.latest_vector.id);
  let plot = null;
  if (found) { try { plot = (await api('/api/plots/' + found.id)).plot; } catch (e) { plot = null; } }
  S.currentPlot = plot;
  const placement = camState.placement;
  const placedOk = !!(placement && placement.quad_bed_mm && Math.abs((placement.paper_w_mm || 0) - creation.paper_w_mm) < 0.6 && Math.abs((placement.paper_h_mm || 0) - creation.paper_h_mm) < 0.6);
  const params = plot ? plot.params : camState.plot_defaults;
  renderPlotPage(creations, creation, plot, placement, placedOk, params, camState);
  if (plot) bindPlotCanvas(plot);
}

function numField(id, label, value, step, unit = '') {
  return `<div class="field"><label><span>${esc(label)}</span>${unit ? `<span class="val">${esc(unit)}</span>` : ''}</label><input id="${id}" type="number" step="${step}" value="${value}"></div>`;
}

function renderPlotPage(creations, creation, plot, placement, placedOk, params, camState) {
  const machine = camState.machine;
  let vecId = creation.latest_vector.id;
  const locked = !placedOk;
  const left = `
    <div class="card panel">
      <div class="panel-title"><h3>笔绘参数</h3><span class="step-tag">STEP 06</span></div>
      ${creationSelectHtml(creations, creation.id, 'plotCreationSel', 'App.switchCreationTo')}
      <div class="kv" style="margin-bottom:12px">
        <div class="kv-row"><span>机型 / 热床</span><b>${esc(machine.label)} · ${fmt(machine.bed_w, 0)}×${fmt(machine.bed_h, 0)} mm</b></div>
        <div class="kv-row"><span>纸张</span><b>${fmt(creation.paper_w_mm, 0)} × ${fmt(creation.paper_h_mm, 0)} mm</b></div>
        <div class="kv-row"><span>矢量刀路</span><b class="mono">${esc(vecId)}</b></div>
        <div class="kv-row"><span>当前摆放</span><b>${placedOk ? `偏转 ${fmt(placement.angle_deg, 2)}° · 中心 (${fmt(placement.cx, 1)}, ${fmt(placement.cy, 1)})` : '未对准'}</b></div>
      </div>
      ${!placedOk ? `<div class="note-box" style="border-color:rgba(226,115,98,.4);background:rgba(226,115,98,.08);color:#f2b3a8;margin-bottom:12px">当前作品还没有匹配尺寸的纸张对准记录。请先到「相机对准」页抓拍并检测纸张，再回来生成刀路。</div>` : ''}
      <div class="row-2">
        ${numField('pPenUp', '抬笔 Z（安全高度）', params.pen_up_z, 0.1, 'mm')}
        ${numField('pPenDown', '落笔 Z（笔尖触纸）', params.pen_down_z, 0.05, 'mm')}
      </div>
      <div class="row-2">
        ${numField('pOffX', '笔尖 X 偏移', params.pen_offset_x_mm, 0.5, 'mm')}
        ${numField('pOffY', '笔尖 Y 偏移', params.pen_offset_y_mm, 0.5, 'mm')}
      </div>
      <div class="row-2">
        ${numField('pDraw', '落笔速度', params.draw_feed, 100, 'mm/min')}
        ${numField('pTravel', '空走速度', params.travel_feed, 500, 'mm/min')}
      </div>
      <div class="row-2">
        ${numField('pZFeed', 'Z 轴速度', params.z_feed, 100, 'mm/min')}
        ${numField('pSetup', '起笔停留', params.setup_hold_s, 1, '秒')}
      </div>
      <details class="adv"><summary>这些参数怎么定？</summary><div><p class="help">抬笔 Z 是抬笔时喷嘴/笔架的高度（默认 5 mm，必须真正离开纸面）；落笔 Z 是笔尖刚好压到纸面的高度，与笔架长度、弹簧预压有关，需要人在旁边用「起笔停留」的 3 秒现场微调。落笔速度建议 1800–3000 mm/min；Z 轴速度影响每段笔画之间的抬落笔耗时。笔尖偏移必须与相机页一致。</p></div></details>
      ${locked ? `<button class="btn btn-soft btn-block" type="button" onclick="App.go('camera')">先去相机对准 →</button>` : `<button class="btn btn-primary btn-block" id="btnMakePlot" type="button" onclick="App.makeOrUpdatePlot()">${plot ? '应用参数并重新生成 G-code' : '生成 G-code 刀路'}</button>`}
      <p class="help" style="margin-top:9px">导出的 .gcode.3mf 是在 MIT 许可的 A1 骨架 3MF 上替换内嵌 G-code 并更新 MD5 得到的实验性文件；首次务必先干跑、再垫旧板/薄塑料片试写。</p>
    </div>`;

  let right;
  if (!plot) {
    right = `<div class="stage"><div class="stage-head"><div class="sh-title"><span class="badge badge-dim">等待生成</span><span>${esc(creation.title)}</span></div></div><div class="stage-body"><div class="stage-empty"><div class="big-glyph">轨</div><h4 class="serif" style="color:#e7e0d4;font-size:18px">坐标 → 笔尖轨迹 → 拓竹 G-code</h4><p class="help" style="max-width:470px;line-height:1.85">纸张坐标先按单应矩阵落到热床，再扣除笔尖偏移得到工具头坐标；随后生成含抬笔/落笔、边界空跑、起笔停留与进度标记的 G-code，并封装为可直接交给拓竹的 .gcode.3mf。确认左侧参数后点击「生成 G-code 刀路」。</p></div></div></div>`;
  } else {
    const st = plot.stats || {};
    right = `
      <div class="canvas-shell">
        <div class="canvas-top">
          <div class="row" style="gap:8px"><span class="card-title-sm">热床刀路模拟</span><span class="badge badge-ok">边界检查通过</span><span class="badge badge-dim">${esc(machine.label)} · 俯视</span></div>
          <div class="row" style="gap:7px"><span class="badge badge-amber">${esc(plot.name || creation.title)}</span><span class="badge badge-dim mono">${esc(plot.id)}</span></div>
        </div>
        <div class="canvas-main"><canvas id="plotCanvas" aria-label="热床刀路俯视图"></canvas></div>
        <div class="sim-controls">
          <button class="btn btn-soft btn-sm" id="simPlay" type="button" onclick="App.toggleSim()">▶ 模拟运行</button>
          <button class="btn btn-ghost btn-sm" type="button" onclick="App.resetSim()">重置</button>
          <div class="seg" id="simSpeedSeg">
            <button type="button" data-speed="1" onclick="App.setSimSpeed(1)">1×</button>
            <button type="button" data-speed="4" class="active" onclick="App.setSimSpeed(4)">4×</button>
            <button type="button" data-speed="8" onclick="App.setSimSpeed(8)">8×</button>
            <button type="button" data-speed="20" onclick="App.setSimSpeed(20)">20×</button>
          </div>
          <div class="progress" style="flex:1;min-width:120px"><i id="simFill" style="width:0%"></i></div>
          <span class="sim-time" id="simTime">00:00 / ${fmtClock(st.est_seconds || 0)}</span>
        </div>
        <div class="canvas-foot">
          <div class="legend"><span><i class="lg-swatch" style="background:#f2c473;width:8px;height:8px;border-radius:50%"></i>当前落笔点 / 笔尖</span><span><i class="lg-swatch" style="background:#5ec9ae;width:8px;height:8px"></i>工具头</span><span><i class="lg-line"></i>图稿笔画</span><span><i class="lg-line dash"></i>空走</span><span><i class="lg-line teal"></i>纸张边界</span></div>
          <div class="row" style="gap:7px;flex-wrap:wrap">
            <a class="btn btn-primary btn-sm" href="${plot.gcode3mf_url}" download="inkplot_${esc(plot.id)}.gcode.3mf">下载 .gcode.3mf（拓竹）</a>
            <a class="btn btn-ghost btn-sm" href="${plot.gcode_url}" download="inkplot_${esc(plot.id)}.gcode">下载 .gcode（SD 卡）</a>
            <a class="btn btn-ghost btn-sm" href="${plot.gcode_url}?dry_run=1" download="inkplot_dryrun_${esc(plot.id)}.gcode">干跑 G-code</a>
            <button class="btn btn-ghost btn-sm" type="button" onclick="App.viewGcode()">查看 G-code</button>
            <button class="btn btn-ghost btn-sm" type="button" onclick="App.openHowto()">上机说明</button>
          </div>
        </div>
      </div>
      <div class="card card-pad" style="padding:14px 16px">
        <div class="stat-strip">
          <div class="stat-cell"><span>笔画路径</span><b>${st.path_count || 0}<small>段 · ${st.point_count || 0} 点</small></b></div>
          <div class="stat-cell"><span>墨线长度</span><b>${fmt(st.draw_length_mm, 1)}<small>mm</small></b></div>
          <div class="stat-cell"><span>空走行程</span><b>${fmt(st.travel_length_mm, 1)}<small>mm</small></b></div>
          <div class="stat-cell"><span>预计总耗时</span><b>${esc(fmtTime(st.est_seconds || 0))}<small>含起笔停留</small></b></div>
        </div>
        <div class="meta-inline" style="margin-top:10px">
          <span>落笔 Z <b>${fmt(params.pen_down_z, 2)} mm</b></span><span>抬笔 Z <b>${fmt(params.pen_up_z, 2)} mm</b></span><span>落笔 <b>${fmt(params.draw_feed, 0)} mm/min</b></span><span>空走 <b>${fmt(params.travel_feed, 0)} mm/min</b></span><span>笔偏移 <b>(${fmt(params.pen_offset_x_mm, 1)}, ${fmt(params.pen_offset_y_mm, 1)}) mm</b></span><span>纸张偏转 <b>${fmt(placement.angle_deg, 2)}°</b></span>
        </div>
      </div>
      <div class="note-box">安全提示：这是把拓竹当笔绘仪的非官方用法，固件层面的热床调平、Z 归零与异常保护都会影响落笔。首次上机务必先用「干跑 G-code」在抬笔状态下看完整轨迹；热床上垫旧 PEI 板或光滑薄塑料片；弹簧笔架保持浮动；全程有人看护，并记住急停位置。</div>`;
  }

  $('#view').innerHTML = `
    <div class="page-lead">
      <div><h2>坐标 → 拓竹 G-code</h2><p>在纸面坐标的基础上叠加单应变换与笔尖偏移，输出冷机笔绘 G-code：加热关闭、Z 轴抬落笔、边界空跑检查、起笔停留调笔高，并打包为拓竹可直接读取的 .gcode.3mf。</p></div>
      <div class="row"><button class="btn btn-ghost" type="button" onclick="App.go('camera')">← 相机对准</button><button class="btn btn-ghost" type="button" onclick="App.go('vector')">矢量刀路</button></div>
    </div>
    <div class="bench">
      ${left}
      <div class="bench-right">${right}</div>
    </div>`;
}

function bindPlotCanvas(plot) {
  S.sim = buildSim(plot);
  const canvas = $('#plotCanvas'); if (!canvas) return;
  canvas.width = 1000; canvas.height = Math.round(1000 * plot.machine.bed_h / plot.machine.bed_w);
  drawPlotCanvas(canvas, plot, S.sim, null, false);
  updateSimUI();
  onCleanup(() => { if (S.sim && S.sim.raf) cancelAnimationFrame(S.sim.raf); });
}

function buildSim(plot) {
  const ox = Number(plot.params.pen_offset_x_mm) || 0, oy = Number(plot.params.pen_offset_y_mm) || 0;
  const vDraw = Math.max(1, Number(plot.params.draw_feed) / 60), vTravel = Math.max(1, Number(plot.params.travel_feed) / 60);
  let t = 0, cur = [10 + ox, 10 + oy]; const segs = [];
  (plot.bed_paths || []).forEach((path, pi) => {
    if (!path || !path.length) return;
    const p0 = path[0]; const d = Math.hypot(p0[0] - cur[0], p0[1] - cur[1]);
    if (d > 0.03) { const dur = d / vTravel; segs.push({ a: cur, b: p0, t0: t, t1: t + dur, kind: 'travel', pi }); t += dur; }
    else { segs.push({ a: cur, b: p0, t0: t, t1: t + 0.03, kind: 'pause', pi }); t += 0.03; }
    for (let i = 1; i < path.length; i++) {
      const a = path[i - 1], b = path[i]; const dd = Math.hypot(b[0] - a[0], b[1] - a[1]); const dur = Math.max(0.006, dd / vDraw);
      segs.push({ a, b, t0: t, t1: t + dur, kind: 'draw', pi }); t += dur;
    }
    cur = path[path.length - 1];
  });
  return { plotId: plot.id, segs, total: Math.max(0.1, t), t: 0, speed: 4, playing: false, started: false, raf: null };
}

function drawPlotCanvas(canvas, plot, sim, time, animating) {
  const ctx = canvas.getContext('2d'); const W = canvas.width, H = canvas.height;
  const bedW = Number(plot.machine.bed_w), bedH = Number(plot.machine.bed_h);
  const pad = 54, s = Math.min((W - pad * 2) / bedW, (H - pad * 2) / bedH), offX = (W - bedW * s) / 2, offY = (H - bedH * s) / 2;
  const P = (x, y) => [offX + x * s, offY + (bedH - y) * s];
  const ox = Number(plot.params.pen_offset_x_mm) || 0, oy = Number(plot.params.pen_offset_y_mm) || 0;

  ctx.fillStyle = '#0a100f'; ctx.fillRect(0, 0, W, H);
  // 热床底板
  ctx.fillStyle = '#121a18'; ctx.fillRect(offX, offY, bedW * s, bedH * s);
  ctx.strokeStyle = 'rgba(255,255,255,.045)'; ctx.lineWidth = 1;
  for (let x = 0; x <= bedW; x += 20) { const [sx, sy1] = P(x, 0), [, sy2] = P(x, bedH); ctx.beginPath(); ctx.moveTo(sx, sy1); ctx.lineTo(sx, sy2); ctx.stroke(); }
  for (let y = 0; y <= bedH; y += 20) { const [sx1, sy] = P(0, y), [sx2] = P(bedW, y); ctx.beginPath(); ctx.moveTo(sx1, sy); ctx.lineTo(sx2, sy); ctx.stroke(); }
  ctx.strokeStyle = 'rgba(232,180,90,.3)'; ctx.lineWidth = 2; ctx.strokeRect(offX, offY, bedW * s, bedH * s);
  ctx.fillStyle = 'rgba(160,175,168,.65)'; ctx.font = '13px Consolas, monospace'; ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  for (let x = 0; x <= bedW; x += 50) { const [sx] = P(x, 0); ctx.fillText(String(x), sx, offY + bedH * s + 9); }
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  for (let y = 0; y <= bedH; y += 50) { const [, sy] = P(0, y); ctx.fillText(String(y), offX - 9, sy); }
  ctx.textAlign = 'left'; ctx.textBaseline = 'top'; ctx.fillStyle = 'rgba(160,175,168,.5)'; ctx.fillText('热床 Y ↑ / X →（mm）', offX, 16);

  // 纸张
  const quad = plot.placement.quad_bed_mm;
  ctx.save(); ctx.beginPath(); quad.forEach((p, i) => { const q = P(p[0], p[1]); if (i === 0) ctx.moveTo(q[0], q[1]); else ctx.lineTo(q[0], q[1]); }); ctx.closePath();
  ctx.fillStyle = 'rgba(246,241,230,.055)'; ctx.fill(); ctx.strokeStyle = 'rgba(94,201,174,.65)'; ctx.lineWidth = 2.4; ctx.setLineDash([9, 6]); ctx.stroke(); ctx.setLineDash([]);
  const cTop = P(quad[0][0], quad[0][1]), cBot = P(quad[2][0], quad[2][1]);
  ctx.fillStyle = 'rgba(143,224,203,.7)'; ctx.font = '13px "Microsoft YaHei", sans-serif'; ctx.fillText('纸张', (cTop[0] + cBot[0]) / 2 - 12, Math.min(cTop[1], cBot[1]) - 22);
  ctx.restore();

  const bed = plot.bed_paths || [];
  const drawPaths = (color, lw) => {
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = lw; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    bed.forEach((path) => {
      if (!path || !path.length) return;
      if (path.length === 1) { const q = P(path[0][0], path[0][1]); ctx.beginPath(); ctx.arc(q[0], q[1], lw * 1.1, 0, Math.PI * 2); ctx.fill(); return; }
      ctx.beginPath(); path.forEach((pt, i) => { const q = P(pt[0], pt[1]); if (i === 0) ctx.moveTo(q[0], q[1]); else ctx.lineTo(q[0], q[1]); }); ctx.stroke();
    });
  };
  // 空走虚线
  ctx.save(); ctx.strokeStyle = 'rgba(150,165,158,.30)'; ctx.lineWidth = 1; ctx.setLineDash([5, 6]);
  let cur = [10 + ox, 10 + oy];
  bed.forEach((path) => { if (!path || !path.length) return; const a = P(cur[0], cur[1]), b = P(path[0][0], path[0][1]); ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); cur = path[path.length - 1]; });
  ctx.restore();

  const marker = (penBed) => {
    const t = P(penBed[0] - ox, penBed[1] - oy), p = P(penBed[0], penBed[1]);
    ctx.save();
    ctx.strokeStyle = 'rgba(94,201,174,.75)'; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(t[0], t[1]); ctx.lineTo(p[0], p[1]); ctx.stroke();
    ctx.fillStyle = '#5ec9ae'; ctx.strokeStyle = '#0b1110'; ctx.lineWidth = 2; ctx.fillRect(t[0] - 4.5, t[1] - 4.5, 9, 9); ctx.strokeRect(t[0] - 4.5, t[1] - 4.5, 9, 9);
    ctx.shadowColor = 'rgba(242,196,115,.9)'; ctx.shadowBlur = 16; ctx.beginPath(); ctx.arc(p[0], p[1], 8, 0, Math.PI * 2); ctx.fillStyle = '#f2c473'; ctx.fill(); ctx.shadowBlur = 0;
    ctx.beginPath(); ctx.arc(p[0], p[1], 8, 0, Math.PI * 2); ctx.strokeStyle = '#2a1b08'; ctx.lineWidth = 2; ctx.stroke();
    ctx.restore();
  };

  if (!animating || time == null) {
    drawPaths('rgba(242,196,115,.92)', 2.2);
    // 起笔点
    if (bed.length && bed[0].length) { const q = P(bed[0][0][0], bed[0][0][1]); ctx.beginPath(); ctx.arc(q[0], q[1], 5, 0, Math.PI * 2); ctx.fillStyle = '#5ec9ae'; ctx.fill(); }
    marker([10 + ox, 10 + oy]);
    return;
  }
  // 动画：暗底 + 已走部分高亮
  drawPaths('rgba(242,196,115,.18)', 1.8);
  let pos = [10 + ox, 10 + oy];
  ctx.lineCap = 'round'; ctx.lineJoin = 'round';
  for (const sg of sim.segs) {
    if (sg.t0 >= time) break;
    const f = Math.min(1, (time - sg.t0) / Math.max(1e-6, sg.t1 - sg.t0));
    const bx = sg.a[0] + (sg.b[0] - sg.a[0]) * f, by = sg.a[1] + (sg.b[1] - sg.a[1]) * f;
    if (sg.kind === 'draw') {
      const a = P(sg.a[0], sg.a[1]), b = P(bx, by);
      ctx.strokeStyle = '#f6cc80'; ctx.lineWidth = 3.2; ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    } else if (sg.kind === 'travel') {
      const a = P(sg.a[0], sg.a[1]), b = P(bx, by);
      ctx.strokeStyle = 'rgba(94,201,174,.75)'; ctx.lineWidth = 1.6; ctx.setLineDash([6, 5]); ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); ctx.setLineDash([]);
    }
    pos = [bx, by];
    if (f < 1) break;
  }
  marker(pos);
}

function updateSimUI() {
  const sim = S.sim; if (!sim) return;
  const fill = $('#simFill'), tm = $('#simTime'); const t = sim.started ? sim.t : 0;
  if (fill) fill.style.width = `${Math.min(100, 100 * t / sim.total)}%`;
  if (tm) tm.textContent = `${fmtClock(t)} / ${fmtClock(sim.total)}（动画）`;
  const btn = $('#simPlay'); if (btn) btn.textContent = sim.playing ? '⏸ 暂停' : (sim.started && sim.t >= sim.total ? '↻ 重新模拟' : (sim.started && sim.t > 0 ? '▶ 继续模拟' : '▶ 模拟运行'));
  $$('#simSpeedSeg button').forEach((b) => b.classList.toggle('active', Number(b.dataset.speed) === sim.speed));
}

function toggleSim() {
  const plot = S.currentPlot, canvas = $('#plotCanvas'); if (!plot || !canvas || !S.sim) return;
  const sim = S.sim;
  if (sim.playing) { sim.playing = false; if (sim.raf) cancelAnimationFrame(sim.raf); sim.raf = null; updateSimUI(); return; }
  if (!sim.started || sim.t >= sim.total) { sim.t = 0; sim.started = true; }
  sim.playing = true; let last = performance.now();
  const step = (now) => {
    if (!S.sim || S.sim !== sim) return;
    const dt = Math.min(0.1, (now - last) / 1000); last = now;
    sim.t = Math.min(sim.total, sim.t + dt * sim.speed);
    drawPlotCanvas($('#plotCanvas'), plot, sim, sim.t, true);
    updateSimUI();
    if (sim.t < sim.total && sim.playing) sim.raf = requestAnimationFrame(step);
    else { sim.playing = false; sim.raf = null; updateSimUI(); }
  };
  sim.raf = requestAnimationFrame(step); updateSimUI();
}
function resetSim() {
  if (!S.sim) return; if (S.sim.raf) cancelAnimationFrame(S.sim.raf);
  S.sim.playing = false; S.sim.started = false; S.sim.t = 0; S.sim.raf = null;
  const canvas = $('#plotCanvas'); if (canvas && S.currentPlot) drawPlotCanvas(canvas, S.currentPlot, S.sim, null, false);
  updateSimUI();
}
function setSimSpeed(v) { if (S.sim) { S.sim.speed = Number(v); updateSimUI(); } }

function plotParamsFromDom() {
  const g = (id) => { const el = document.getElementById(id); return el ? Number(el.value) : NaN; };
  const p = { pen_up_z: g('pPenUp'), pen_down_z: g('pPenDown'), pen_offset_x_mm: g('pOffX'), pen_offset_y_mm: g('pOffY'), draw_feed: g('pDraw'), travel_feed: g('pTravel'), z_feed: g('pZFeed'), setup_hold_s: g('pSetup') };
  for (const [k, v] of Object.entries(p)) if (!isFinite(v)) { toast(`参数 ${k} 必须是数字`, 'err'); return null; }
  return p;
}

async function makeOrUpdatePlot() {
  const c = S.currentCreation; if (!c) return toast('请先选择作品', 'err');
  const params = plotParamsFromDom(); if (!params) return;
  const btn = $('#btnMakePlot'); if (btn) { btn.disabled = true; btn.innerHTML = '<span class="spinner"></span> 正在计算刀路…'; }
  try {
    let res;
    if (S.currentPlot) res = await api('/api/plots/' + S.currentPlot.id, { method: 'PATCH', body: params });
    else res = await api('/api/plots', { method: 'POST', body: { creation_id: c.id, vector_id: c.latest_vector.id, name: c.title, params } });
    S.currentPlot = res.plot;
    if (S.sim && S.sim.raf) cancelAnimationFrame(S.sim.raf); S.sim = null;
    toast(S.currentPlot ? 'G-code 与 .gcode.3mf 已生成' : '刀路已生成', 'ok');
    await renderPlot();
  } catch (e) { toast(e.message, 'err', 6000); if (btn) { btn.disabled = false; btn.textContent = '应用参数并重新生成 G-code'; } }
}

async function viewGcode() {
  const p = S.currentPlot; if (!p) return;
  let text = '';
  try { text = await (await fetch(p.gcode_url, { cache: 'no-store' })).text(); } catch (e) { return toast('读取 G-code 失败', 'err'); }
  const preview = text.length > 30000 ? text.slice(0, 30000) + '\n; … 已截断，完整内容请下载文件' : text;
  openModal(`${modalHead('G-code 预览', `${p.name} · 共 ${text.split('\n').length} 行 · 冷机笔绘，加热关闭`)}<div class="modal-body"><pre class="code-box" style="max-height:56vh">${esc(preview)}</pre></div><div class="modal-foot"><a class="btn btn-ghost" href="${p.gcode_url}" download>下载 .gcode</a><a class="btn btn-primary" href="${p.gcode3mf_url}" download>下载 .gcode.3mf</a></div>`, 'xwide');
}

function openHowto() {
  const m = (S.meta && S.meta.machine) || { label: '拓竹', bed_w: 256, bed_h: 256 };
  openModal(`${modalHead('上机说明与安全清单', `${m.label} · 笔绘改装冷机运行`)}
    <div class="modal-body">
      <div class="checklist">
        <div class="check-item"><span class="ck"><svg viewBox="0 0 12 12"><path d="M2 6.2 4.8 9 10 3.2"/></svg></span><div><b>硬件：</b>把笔架刚性固定在工具头上（常见为前置 / 侧挂），笔尖相对工具头中心的 X/Y 偏移必须与相机页记录一致；弹簧浮动笔架让纸面轻微不平也能着墨；热床上垫旧 PEI 板或光滑薄塑料片，纸用磁铁/美纹纸固定。</div></div>
        <div class="check-item"><span class="ck"><svg viewBox="0 0 12 12"><path d="M2 6.2 4.8 9 10 3.2"/></svg></span><div><b>G-code 做了什么：</b>先 <code>G28</code> 回零，关加热，抬笔到安全 Z；到图稿起点落笔并停留数秒（调笔高）；抬笔沿包围盒空跑一圈检查不超界；然后逐段移动，靠 <code>Z</code> 升降实现抬笔/落笔；结束关加热、回停靠点、释放电机。</div></div>
        <div class="check-item warn"><span class="ck">!</span><div><b>先干跑：</b>下载「干跑 G-code」——全程抬笔按同样轨迹走一遍，确认笔架不撞、不出热床、纸张位置正确。</div></div>
        <div class="check-item warn"><span class="ck">!</span><div><b>.gcode.3mf 怎么用：</b>文件内已经替换了 <code>Metadata/plate_1.gcode</code> 并更新了 MD5（骨架来自 MIT 许可的社区 A1 3MF）。在切片软件/打印机上导入后 <b>不要重新切片</b>，否则会按模型重新生成打印路径。也可以把导出的 <code>.gcode</code> 拷到 SD 卡插到打印机上从屏幕运行（A1 系列拔卡前先在屏幕点「弹出」）。</div></div>
        <div class="check-item warn"><span class="ck">!</span><div><b>热床调平与 Z 归零：</b>回零/调平会碰触热床，笔尖若低于喷嘴可能顶到热床。建议先卸笔回零，或使用弹簧笔架并手动确认高度；首次不熟悉流程时不要离开机器。</div></div>
        <div class="check-item"><span class="ck"><svg viewBox="0 0 12 12"><path d="M2 6.2 4.8 9 10 3.2"/></svg></span><div><b>笔高微调：</b>起笔停留期间，若笔尖悬空或压得太重，轻轻调节笔架高度；确保抬笔 Z 时笔尖完全离开纸面，否则空走会拖出墨线。</div></div>
      </div>
      <p class="help" style="margin-top:12px">说明：本上位机当前不直接通过局域网向打印机下发任务，也不调用云服务；请通过导出的 .gcode.3mf / .gcode 在拓竹官方流程中启动。这是把打印机当作绘图仪的非官方用法，请在理解风险后自行承担。</p>
    </div>
    <div class="modal-foot"><button class="btn btn-primary" type="button" onclick="App.closeModal()">我知道了</button></div>`, 'wide');
}

/* ====================================================================== models & settings */
function tierBadge(t) {
  const cls = t === '推荐' ? 'badge-amber' : (t === '仅作调研' || t === '英文参考' ? 'badge-dim' : 'badge-blue');
  return `<span class="badge ${cls}">${esc(t)}</span>`;
}

async function renderModels() {
  const [rtRes, visRes, settings, meta] = await Promise.all([api('/api/runtime'), api('/api/vision/status'), api('/api/settings'), api('/api/meta')]);
  S.meta = meta; updateShell();
  const rt = rtRes.runtime, catalog = rtRes.catalog, vis = visRes.vision, last = vis.last_check;
  const gpu = rt.gpu;

  const cards = catalog.map((m) => {
    const pr = m.probe || {};
    return `<div class="model-card ${m.id === 'diffbrush' ? 'rec' : ''}">
      <div>
        <div class="model-head"><h4>${esc(m.name)}</h4>${tierBadge(m.tier)}<span class="badge badge-dim">${esc(m.venue)}</span><span class="badge ${/MIT|公开/.test(m.license) ? 'badge-ok' : 'badge-amber'}">${esc(m.license)}</span></div>
        <div class="model-paper">${esc(m.paper)}</div>
        <div class="model-role"><b style="color:#f0e9db">定位：</b>${esc(m.role)}</div>
        <div class="model-facts">
          <span><b>中文：</b>${esc(m.chinese)}</span>
          <span><b>输入：</b>${esc(m.input)}</span>
          <span><b>样本：</b>${esc(m.samples)}</span>
          <span><b>算力：</b>${esc(m.gpu)}</span>
          <span><b>权重：</b>${esc(m.weights)}</span>
        </div>
      </div>
      <div class="model-side">
        ${tierBadge(m.tier)}
        <div class="probe-row">
          <span class="badge ${pr.repo_present ? 'badge-ok' : 'badge-dim'}">仓库 ${pr.repo_present ? '已放置' : '未放置'}</span>
          <span class="badge ${pr.weights_present ? 'badge-ok' : 'badge-dim'}">权重 ${pr.weights_present ? '已检测' : '未下载'}</span>
          <span class="badge ${pr.ready && rt.any_diffusion_ready ? 'badge-ok' : 'badge-amber'}">${pr.ready && rt.any_diffusion_ready ? '可执行' : '未接入'}</span>
        </div>
        <a href="${esc(m.repo)}" target="_blank" rel="noopener">GitHub 仓库 ↗</a>
      </div>
    </div>`;
  }).join('');

  const gpuNote = gpu ? `${gpu.name} · ${fmt(gpu.memory_total_mb / 1024, 1)} GB 显存` : '未检测到 NVIDIA GPU';
  const lastBox = last ? (last.ok
    ? `<div class="note-box teal" style="margin-top:10px">最近一次测试通过：${esc(last.checked_at ? fmtDate(last.checked_at) : '')} · 模型 ${esc(last.model || '')} · 耗时 ${fmt(last.elapsed_s, 2)} s · 识别示例「${esc(last.sample_text || '')}」</div>`
    : `<div class="note-box" style="margin-top:10px;border-color:rgba(226,115,98,.4);background:rgba(226,115,98,.08);color:#f2b3a8">最近一次测试失败：${esc(last.error || '')}</div>`) : `<p class="help" style="margin-top:10px">还没有测试过连通性；点击上方按钮会用一张生成的小图做真实识图。</p>`;

  const machineOpts = settings.machines.map((x) => `<option value="${x.id}" ${x.id === settings.machine_id ? 'selected' : ''}>${esc(x.label)}（${x.bed_w}×${x.bed_h} mm）</option>`).join('');

  $('#view').innerHTML = `
    <div class="page-lead">
      <div><h2>开源扩散模型选型与本机设置</h2><p>把「笔迹风格」做成可落地的上位机，先把开源模型摸清楚：哪些能直接跑、哪些只支持英文、哪些需要自己用中文数据重训、许可证是否允许商用。下面的结论来自对论文与仓库的逐项核对，并实时探测本机是否放好了仓库与权重。</p></div>
      <div class="row"><button class="btn btn-ghost" type="button" onclick="App.go('samples')">训练清单</button><button class="btn btn-ghost" type="button" onclick="App.go('camera')">相机标定</button></div>
    </div>

    <div class="card card-pad" style="margin-bottom:16px">
      <div class="card-head"><div><h3>选型结论（按适配度排序）</h3><p>面向「整页 / 整行中文手写 + 拓竹笔绘」的优先级建议</p></div><span class="badge badge-dim">核对时间 2026-12</span></div>
      <div class="note-box" style="margin-bottom:14px">
        <b>推荐路线：</b>主力选 <b>DiffBrush</b>（ICCV 2025，MIT，整行级扩散；论文含中文行级实验，但官方公开权重是 IAM 英文，中文需要用 CASIA-HWDB 或本软件导出的清单自训/微调）；样本极少时用 <b>One-DM</b>（ECCV 2024，MIT，单张参考即可模仿词级风格，同样需要中文重训）；<b>DiffusionPen</b> 是英文 5-shot 基线；<b>TGC-Diff</b> 是中文行级备选但许可证未明；<b>FontDiffuser</b> 是印刷字形扩散，不是手写，不建议直接拿来用。
      </div>
      <div class="model-list">${cards}</div>
    </div>

    <div class="env-grid" style="margin-bottom:16px">
      <div class="card card-pad">
        <div class="card-head"><div><h3>本机运行环境</h3><p>diff 推理是否可用的实时探测</p></div><span class="badge ${rt.any_diffusion_ready ? 'badge-ok' : 'badge-amber'}">${rt.any_diffusion_ready ? '扩散运行时就绪' : '本地风格模拟'}</span></div>
        <div class="kv">
          <div class="kv-row"><span>GPU</span><b>${esc(gpuNote)}</b></div>
          <div class="kv-row"><span>显存 / 驱动</span><b>${gpu ? `${fmt(gpu.memory_used_mb / 1024, 1)} / ${fmt(gpu.memory_total_mb / 1024, 1)} GB · 驱动 ${esc(gpu.driver || '—')}` : '—'}</b></div>
          <div class="kv-row"><span>PyTorch</span><b>${rt.torch && rt.torch.installed ? `${esc(rt.torch.version)} · CUDA ${rt.torch.cuda_available ? '可用' : '不可用'}` : '未安装在本机 Python 环境'}</b></div>
          <div class="kv-row"><span>当前生成后端</span><b>${rt.execution_mode === 'diffusion_runtime' ? '外部扩散运行时' : '本地风格模拟（非扩散）'}</b></div>
          <div class="kv-row"><span>运行时仓库根目录</span><b class="mono" style="font-size:11px">runtime/repos/</b></div>
          <div class="kv-row"><span>已探测后端</span><b>${rt.backends.map((b) => `${esc(b.name)} ${b.ready ? '✓' : '·'}`).join('  ')}</b></div>
        </div>
        <div class="note-box" style="margin-top:12px">${esc(rt.note || '')} ${gpu && gpu.memory_total_mb < 16384 ? `本机显存 ${fmt(gpu.memory_total_mb / 1024, 1)} GB 低于 DiffBrush 建议的 16 GB，更适合先在本机跑通样本采集、GLM 标注、打样、矢量化、相机对准与 G-code 全流程；真扩散训练/推理请把 data/models 下的清单带到合适显卡的机器或云端 GPU 上运行。` : ''}</div>
      </div>

      <div class="card card-pad">
        <div class="card-head"><div><h3>GLM 识图</h3><p>为笔迹样本自动转写文字标签</p></div><span class="badge ${vis.configured ? 'badge-ok' : 'badge-amber'}">${vis.configured ? 'Key 已配置' : '未配置 Key'}</span></div>
        <div class="kv">
          <div class="kv-row"><span>服务</span><b>智谱开放平台 OpenAI 兼容接口</b></div>
          <div class="kv-row"><span>主模型</span><b class="mono">${esc(vis.primary_model)}</b></div>
          <div class="kv-row"><span>降级队列</span><b class="mono">${esc((vis.models || []).slice(1).join(', ') || '—')}</b></div>
          <div class="kv-row"><span>接口地址</span><b class="mono" style="font-size:11px">${esc(vis.api_base || '')}</b></div>
          <div class="kv-row"><span>密钥存放</span><b>本机 .env（不回传前端、不写入日志）</b></div>
        </div>
        ${lastBox}
        <div class="row" style="margin-top:12px"><button class="btn btn-soft btn-sm" id="btnTestVision" type="button" onclick="App.testVision()">测试 GLM 识图连通性</button><a class="btn btn-ghost btn-sm" href="#/samples">去样本页上传并自动转写 →</a></div>
        <p class="help" style="margin-top:9px">识别链路：上传样本 → 预处理 → 原图压缩到最长边 1600 px → 调用 GLM-4V-Flash 逐行转录（不可用时自动降级 GLM-4.1V-Thinking-Flash） → 自动清理思维链与 &lt;answer&gt; 包装 → 写入样本标签与 labels.tsv；限流或失败时自动降级到 glm-4v-flash。</p>
      </div>
    </div>

    <div class="env-grid" style="margin-bottom:16px">
      <div class="card card-pad">
        <div class="card-head"><div><h3>机型与相机源</h3><p>改机型或切换真实相机会让旧标定失效</p></div></div>
        <div class="field"><label><span>打印机型</span></label><select id="setMachine">${machineOpts}</select></div>
        <div class="field"><label><span>摄像头源</span></label><input id="setCamera" type="text" value="${esc(settings.camera_source)}" placeholder="synthetic 或 0 或 http://192.168.x.x:8080/video"></div>
        <p class="help" style="margin-bottom:12px"><b>synthetic</b>：合成演示相机（无需硬件，自动生成带纸张的热床俯视图）；<b>0 / 1</b>：本机 USB 摄像头索引；<b>http://…</b>：手机 IP Webcam 或 ESP32-CAM 的 MJPEG 流地址。真实相机首次使用前需要四点标定。</p>
        <button class="btn btn-soft btn-block btn-sm" type="button" onclick="App.saveSettings()">保存设备设置</button>
      </div>
      <div class="card card-pad">
        <div class="card-head"><div><h3>安全与使用边界</h3><p>请先读再上机</p></div></div>
        <div class="checklist">
          <div class="check-item"><span class="ck"><svg viewBox="0 0 12 12"><path d="M2 6.2 4.8 9 10 3.2"/></svg></span><div>生成阶段默认走 <b>本地风格模拟</b>，它受样本分析出的倾斜角、笔画粗细、墨色与抖动驱动，但<b>不是扩散模型</b>；界面与导出清单中都明确标注，不混淆。</div></div>
          <div class="check-item warn"><span class="ck">!</span><div>笔绘属于拓竹非官方用法：冷机运行、关闭加热；先在热床上垫保护板；首次必须干跑；全程有人看护。</div></div>
          <div class="check-item warn"><span class="ck">!</span><div>DiffBrush / One-DM / TGC-Diff 的中文权重并未开箱即用；CASIA-HWDB 仅限学术免费、商用需授权；商业发布前请核对数据集与仓库许可证。</div></div>
          <div class="check-item"><span class="ck"><svg viewBox="0 0 12 12"><path d="M2 6.2 4.8 9 10 3.2"/></svg></span><div>本机服务只监听 127.0.0.1；API Key 仅存在本机 <code>.env</code>，已被 <code>.gitignore</code> 忽略，不会发给浏览器或写入 G-code。</div></div>
        </div>
      </div>
    </div>`;
}

async function testVision() {
  const btn = $('#btnTestVision'); if (btn) { btn.disabled = true; btn.innerHTML = '<span class="spinner"></span> 正在调用视觉模型…'; }
  try {
    const r = (await api('/api/vision/check', { method: 'POST', body: {} })).result;
    if (r.ok) toast(`GLM 识图正常：${r.model} · ${fmt(r.elapsed_s, 2)}s · 识别「${r.sample_text}」`, 'ok', 4200);
    else toast('GLM 识图失败：' + (r.error || ''), 'err', 5200);
  } catch (e) { toast(e.message, 'err', 5000); }
  await renderModels();
}

async function saveSettings() {
  const machine_id = ($('#setMachine') || {}).value, camera_source = (($('#setCamera') || {}).value || '').trim();
  try {
    await api('/api/settings', { method: 'PUT', body: { machine_id, camera_source } });
    S.meta = await api('/api/meta'); await boot(); toast('设备设置已保存；如更换了机型或相机源，请重新做相机标定与纸张对准', 'ok', 4500);
    await renderModels();
  } catch (e) { toast(e.message, 'err'); }
}

/* ====================================================================== app exports & init */
const App = {
  go, closeModal, openProfileModal, activateProfile, createProfile, openCreation, switchCreation, switchCreationTo, viewImage,
  ocrSample, deleteSample, editLabel, saveLabel, startOcrAll, startTraining, useTemplate, draftInput, setPaper, setAlign, setPaperStyle, setBackend, resetInk, generate, loadCreation,
  toVector, setVMode, setVectorView, runVectorize, viewSvgSource,
  camImgLoaded, camSnapshot, camUploadFile, camToggleEdit, camApplyQuad, camTogglePick, savePenManual, resetDemoCal,
  openCalibWizard, calibClear, calibBedInput, saveCalibration,
  toggleSim, resetSim, setSimSpeed, makeOrUpdatePlot, viewGcode, openHowto,
  testVision, saveSettings,
  confirmOk: () => { const cb = S._confirmCb; S._confirmCb = null; if (cb) cb(); },
};
window.App = App;
window.renderRoute = renderRoute;

async function initApp() {
  bindShell();
  window.addEventListener('hashchange', handleRoute);
  $('.brand').addEventListener('click', (e) => { e.preventDefault(); App.go('dashboard'); });
  try { await boot(); } catch (e) { console.error(e); toast('初始化失败：' + e.message, 'err', 6000); }
  if (!location.hash) location.hash = '#/dashboard'; else handleRoute();
}

if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', initApp); else initApp();
