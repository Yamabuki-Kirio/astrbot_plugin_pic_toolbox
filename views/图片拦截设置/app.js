'use strict';

const $ = id => document.getElementById(id);
const bridge = window.AstrBotPluginView;
let state = null;
const thumbCache = new Map();
let openEditId = '';

function toast(text, type = '') {
  const el = $('toast');
  el.textContent = text;
  el.className = 'toast' + (type ? ' ' + type : '');
}

function unwrap(response) {
  if (response?.status === 'error') {
    throw new Error(response.message || '请求未完成');
  }
  if (response?.data?.status === 'error') {
    throw new Error(response.data.message || '请求未完成');
  }
  if (response?.status === 'ok' && response.data !== undefined) {
    return response.data;
  }
  return response;
}

async function apiGet(path, params = {}) {
  if (!bridge) throw new Error('请从 AstrBot 插件详情的 Views 中打开此页面。');
  return unwrap(await bridge.apiGet(path, params));
}

async function apiPost(path, body = {}) {
  if (!bridge) throw new Error('请从 AstrBot 插件详情的 Views 中打开此页面。');
  return unwrap(await bridge.apiPost(path, body));
}

function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ''));
    reader.onerror = () => reject(new Error('读取文件失败'));
    reader.readAsDataURL(file);
  });
}

function formatSize(bytes) {
  if (bytes < 1024) return bytes + ' B';
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
  return (bytes / (1024 * 1024)).toFixed(2) + ' MB';
}

async function loadThumb(scope, refId, imgEl) {
  const key = `${scope}/${refId}`;
  if (thumbCache.has(key)) {
    imgEl.src = thumbCache.get(key);
    return;
  }
  try {
    const data = await apiGet('thumb', { scope, id: refId });
    thumbCache.set(key, data.data_url);
    imgEl.src = data.data_url;
  } catch {
    imgEl.alt = '加载失败';
  }
}

async function uploadFiles(scope, fileList) {
  const files = [...(fileList || [])].filter(f => f && f.type.startsWith('image/'));
  if (!files.length) {
    toast('请选择图片文件', 'error');
    return;
  }
  let dup = 0;
  let ok = 0;
  for (let i = 0; i < files.length; i++) {
    const file = files[i];
    toast(`正在上传并提取特征 (${i + 1}/${files.length}): ${file.name}…`);
    const b64 = await fileToBase64(file);
    const data = await apiPost('upload', {
      scope,
      filename: file.name,
      data_base64: b64,
    });
    state = data.state || data;
    if (data.item?.duplicate) dup += 1;
    else ok += 1;
  }
  renderAll();
  const suffix = dup ? `，去重跳过 ${dup} 张` : '';
  toast(`已添加 ${ok} 张参考图${suffix}`, 'ok');
}

function bindDropzone(el, scope) {
  el.addEventListener('dragover', e => {
    e.preventDefault();
    el.classList.add('dragover');
  });
  el.addEventListener('dragleave', () => el.classList.remove('dragover'));
  el.addEventListener('drop', async e => {
    e.preventDefault();
    el.classList.remove('dragover');
    try {
      await uploadFiles(scope, e.dataTransfer?.files);
    } catch (err) {
      toast(err.message, 'error');
    }
  });
}

function renderThumbGrid(container, scope, refs) {
  container.replaceChildren();
  if (!refs.length) {
    const p = document.createElement('p');
    p.className = 'empty-hint';
    p.textContent = scope === 'allow'
      ? '暂无防误杀对照图（可选）。例如上传几张真熊猫，可避免误杀普通熊猫。'
      : '暂无参考图，上传图片后该分类立即生效。';
    container.append(p);
    return;
  }
  refs.forEach(ref => {
    const card = document.createElement('div');
    card.className = 'thumb-item';
    const img = document.createElement('img');
    img.alt = ref.file;
    img.loading = 'lazy';
    const foot = document.createElement('div');
    foot.className = 'thumb-foot';
    const size = document.createElement('span');
    size.textContent = formatSize(ref.size || 0);
    const del = document.createElement('button');
    del.type = 'button';
    del.className = 'thumb-del';
    del.textContent = '删除';
    del.title = '删除该参考图';
    del.onclick = async () => {
      try {
        const data = await apiPost('delete_ref', { scope, id: ref.id });
        thumbCache.delete(`${scope}/${ref.id}`);
        state = data.state || data;
        renderAll();
        toast(data.message || '已删除', 'ok');
      } catch (err) {
        toast(err.message, 'error');
      }
    };
    foot.append(size, del);
    card.append(img, foot);
    container.append(card);
    loadThumb(scope, ref.id, img);
  });
}

function renderRules() {
  const wrap = $('rulesList');
  wrap.replaceChildren();
  const defaults = state.settings;

  state.rules.forEach(rule => {
    const card = document.createElement('div');
    card.className = 'card';

    const head = document.createElement('div');
    head.className = 'rule-head';

    const left = document.createElement('div');
    const titleRow = document.createElement('div');
    titleRow.className = 'rule-title-row';
    const h3 = document.createElement('h3');
    h3.textContent = rule.name;
    const badge = document.createElement('span');
    badge.className = 'badge' + (rule.enabled ? '' : ' off');
    badge.textContent = rule.enabled ? `${rule.refs.length} 张参考图` : '已停用';
    titleRow.append(h3, badge);

    const meta = document.createElement('div');
    meta.className = 'rule-meta';
    const banVal = rule.ban_seconds == null ? `${defaults.guard_ban_seconds}s（默认）` : (rule.ban_seconds === 0 ? '不禁言' : `${rule.ban_seconds}s`);
    const thVal = rule.threshold == null ? `${Number(defaults.guard_threshold).toFixed(2)}（默认）` : Number(rule.threshold).toFixed(2);
    meta.textContent = `回复：「${rule.reply}」 · 禁言：${banVal} · 阈值：${thVal}`;
    left.append(titleRow, meta);

    const right = document.createElement('div');
    right.className = 'rule-actions';

    const uploadLabel = document.createElement('label');
    uploadLabel.className = 'btn secondary upload-btn';
    uploadLabel.textContent = '上传参考图';
    const fileInput = document.createElement('input');
    fileInput.type = 'file';
    fileInput.accept = 'image/*';
    fileInput.multiple = true;
    fileInput.hidden = true;
    fileInput.onchange = async () => {
      try {
        await uploadFiles(rule.id, fileInput.files);
      } catch (err) {
        toast(err.message, 'error');
      } finally {
        fileInput.value = '';
      }
    };
    uploadLabel.append(fileInput);

    const editBtn = document.createElement('button');
    editBtn.type = 'button';
    editBtn.className = 'btn ghost';
    editBtn.textContent = openEditId === rule.id ? '收起' : '编辑';
    editBtn.onclick = () => {
      openEditId = openEditId === rule.id ? '' : rule.id;
      renderRules();
    };

    const delBtn = document.createElement('button');
    delBtn.type = 'button';
    delBtn.className = 'btn danger';
    delBtn.textContent = '删除分类';
    delBtn.onclick = async () => {
      if (!confirm(`确定删除分类「${rule.name}」及其全部参考图吗？`)) return;
      try {
        const data = await apiPost('rule_delete', { id: rule.id });
        state = data.state || data;
        renderAll();
        toast(data.message || '分类已删除', 'ok');
      } catch (err) {
        toast(err.message, 'error');
      }
    };

    right.append(uploadLabel, editBtn, delBtn);
    head.append(left, right);
    card.append(head);

    if (openEditId === rule.id) {
      const form = document.createElement('form');
      form.className = 'rule-edit-box';
      const grid = document.createElement('div');
      grid.className = 'form-grid';

      const makeInput = (labelText, type, val, attrs = {}) => {
        const l = document.createElement('label');
        l.textContent = labelText;
        const inp = document.createElement('input');
        inp.type = type;
        if (type === 'checkbox') inp.checked = Boolean(val);
        else inp.value = val ?? '';
        Object.entries(attrs).forEach(([k, v]) => inp.setAttribute(k, v));
        if (type === 'checkbox') {
          l.className = 'checkbox-row';
          l.textContent = '';
          const span = document.createElement('span');
          span.textContent = labelText;
          l.append(inp, span);
        } else {
          l.append(inp);
        }
        return { label: l, input: inp };
      };

      const nameF = makeInput('分类名称', 'text', rule.name, { maxlength: 40, required: '' });
      const replyF = makeInput('固定拦截文案', 'text', rule.reply, { maxlength: 200, required: '' });
      const banF = makeInput('禁言秒数（留空跟随默认，0 不禁言）', 'number', rule.ban_seconds ?? '', { min: 0, max: 2592000, step: 1 });
      const thF = makeInput('阈值（留空跟随默认）', 'number', rule.threshold ?? '', { min: 0.3, max: 0.98, step: 0.01 });
      const enF = makeInput('启用该分类', 'checkbox', rule.enabled);

      grid.append(nameF.label, replyF.label, banF.label, thF.label, enF.label);
      const actions = document.createElement('div');
      actions.className = 'actions';
      const saveBtn = document.createElement('button');
      saveBtn.type = 'submit';
      saveBtn.className = 'btn primary';
      saveBtn.textContent = '保存分类';
      actions.append(saveBtn);
      form.append(grid, actions);
      form.onsubmit = async e => {
        e.preventDefault();
        try {
          const data = await apiPost('rule_upsert', {
            id: rule.id,
            name: nameF.input.value.trim(),
            reply: replyF.input.value.trim(),
            ban_seconds: banF.input.value.trim() === '' ? null : Number(banF.input.value),
            threshold: thF.input.value.trim() === '' ? null : Number(thF.input.value),
            enabled: enF.input.checked,
          });
          openEditId = '';
          state = data.state || data;
          renderAll();
          toast(data.message || '已保存', 'ok');
        } catch (err) {
          toast(err.message, 'error');
        }
      };
      card.append(form);
    }

    const drop = document.createElement('div');
    drop.className = 'dropzone';
    drop.textContent = `拖拽图片到这里上传至「${rule.name}」`;
    bindDropzone(drop, rule.id);
    card.append(drop);

    const grid = document.createElement('div');
    grid.className = 'thumb-grid';
    renderThumbGrid(grid, rule.id, rule.refs);
    card.append(grid);

    wrap.append(card);
  });
}

function renderSettings() {
  const s = state.settings;
  $('cfgEnabled').checked = Boolean(s.enable_content_guard);
  $('cfgDeductQuota').checked = Boolean(s.guard_deduct_quota);
  $('cfgScope').value = s.guard_scope === 'mirror_only' ? 'mirror_only' : 'all';
  $('cfgThreshold').value = s.guard_threshold;
  $('cfgMargin').value = s.guard_allow_margin;
  $('cfgBanSeconds').value = s.guard_ban_seconds;
  $('cfgBanProb').value = s.guard_ban_probability ?? 0.5;

  $('statEnabled').textContent = s.enable_content_guard ? '已开启' : '已关闭';
  $('statScope').textContent = s.guard_scope === 'mirror_only' ? '仅对称类' : '全部单图指令';
  const probPct = Math.round((s.guard_ban_probability ?? 0.5) * 100);
  $('statBan').textContent = s.guard_ban_seconds > 0 ? `${s.guard_ban_seconds}s · ${probPct}%` : '仅文案';
  $('statQuota').textContent = s.guard_deduct_quota ? '扣除 1 次' : '不扣次';

  const m = state.model || {};
  const pill = $('modelPill');
  if (m.ready) {
    pill.textContent = `模型就绪 · ${m.name || m.engine} (${m.size_mb || 0} MB)`;
    pill.className = 'model-pill ok';
    $('modelDetail').textContent = `当前推理引擎：${m.engine} | 模型路径：${m.path || '-'} | 大小：${m.size_mb || 0} MB（纯 CPU 离线运行）`;
  } else {
    pill.textContent = '仅 dHash 模式（未加载 ONNX）';
    pill.className = 'model-pill warn';
    $('modelDetail').textContent = `当前仅启用 SHA-256 / dHash 匹配。说明：${m.error || '未找到模型文件'}`;
  }
}

function renderLogs() {
  const container = $('logsContainer');
  container.replaceChildren();
  const rows = state.recent || [];
  if (!rows.length) {
    const p = document.createElement('p');
    p.className = 'empty-hint';
    p.textContent = '暂无检测记录。';
    container.append(p);
    return;
  }
  const table = document.createElement('table');
  const thead = table.createTHead().insertRow();
  ['时间', '指令', '结果', '命中分类', '相似度', '阈值', '对照分', '方式', '禁言', '耗时'].forEach(t => {
    const th = document.createElement('th');
    th.textContent = t;
    thead.append(th);
  });
  const tbody = table.createTBody();
  rows.forEach(r => {
    const tr = tbody.insertRow();
    const banText = !r.blocked
      ? '—'
      : (r.banned ? '仅禁言' : (r.ban_reason === 'prob_text' ? '仅文案' : `降级文案(${r.ban_reason || '未禁言'})`));
    [
      r.time,
      r.cmd,
      r.blocked ? '已拦截' : '放行',
      r.rule_name || '—',
      Number(r.score).toFixed(3),
      Number(r.threshold).toFixed(2),
      Number(r.allow_score).toFixed(3),
      r.match_type,
      banText,
      `${r.elapsed_ms} ms`,
    ].forEach(val => {
      const td = tr.insertCell();
      td.textContent = String(val);
    });
  });
  container.append(table);
}

function renderAll() {
  renderSettings();
  renderRules();
  renderThumbGrid($('allowRefs'), 'allow', state.allow_refs || []);
  renderLogs();
}

async function refreshState() {
  const data = await apiGet('state');
  state = data.state || data;
  renderAll();
}

async function runTestFile(file) {
  if (!file || !file.type.startsWith('image/')) {
    toast('请选择图片文件进行测试', 'error');
    return;
  }
  toast(`正在本地 CPU 推理测试：${file.name}…`);
  const dataUrl = await fileToBase64(file);
  $('testPreview').src = dataUrl;
  const r = await apiPost('test', { filename: file.name, data_base64: dataUrl });

  const verdict = $('testVerdict');
  verdict.className = 'verdict-box ' + (r.blocked ? 'blocked' : 'passed');
  const title = document.createElement('strong');
  title.textContent = r.blocked ? `会被拦截：${r.rule_name}（${r.reply}）` : '放行（未命中拦截条件）';
  const desc = document.createElement('p');
  desc.textContent = `最高分 ${Number(r.score).toFixed(4)} / 阈值 ${Number(r.threshold).toFixed(2)} · 白名单对照分 ${Number(r.allow_score).toFixed(4)} · 方式 ${r.match_type} · 耗时 ${r.elapsed_ms} ms`;
  verdict.replaceChildren(title, desc);

  const scoresEl = $('testScores');
  scoresEl.replaceChildren();
  const entries = Object.entries(r.scores_by_rule || {});
  entries.forEach(([, info]) => {
    const row = document.createElement('div');
    row.className = 'score-row';
    const lbl = document.createElement('div');
    lbl.className = 'score-label';
    const nameSpan = document.createElement('span');
    nameSpan.textContent = `${info.name}（${info.count} 张参考图${info.enabled ? '' : ' · 已停用'}）`;
    const valSpan = document.createElement('strong');
    valSpan.textContent = `${Number(info.score).toFixed(4)} / ${Number(info.threshold).toFixed(2)}`;
    lbl.append(nameSpan, valSpan);
    const track = document.createElement('div');
    track.className = 'bar-track';
    const fill = document.createElement('div');
    fill.className = 'bar-fill' + (info.score >= info.threshold && info.enabled ? ' hit' : '');
    fill.style.width = `${Math.max(0, Math.min(100, info.score * 100)).toFixed(1)}%`;
    const tick = document.createElement('div');
    tick.className = 'bar-tick';
    tick.style.left = `${Math.max(0, Math.min(100, info.threshold * 100)).toFixed(1)}%`;
    track.append(fill, tick);
    row.append(lbl, track);
    scoresEl.append(row);
  });

  if (state.allow_refs?.length) {
    const row = document.createElement('div');
    row.className = 'score-row';
    const lbl = document.createElement('div');
    lbl.className = 'score-label';
    const ns = document.createElement('span');
    ns.textContent = `防误杀对照图（${state.allow_refs.length} 张）`;
    const vs = document.createElement('strong');
    vs.textContent = Number(r.allow_score).toFixed(4);
    lbl.append(ns, vs);
    const track = document.createElement('div');
    track.className = 'bar-track';
    const fill = document.createElement('div');
    fill.className = 'bar-fill allow';
    fill.style.width = `${Math.max(0, Math.min(100, r.allow_score * 100)).toFixed(1)}%`;
    track.append(fill);
    row.append(lbl, track);
    scoresEl.append(row);
  }

  if (r.blocked && r.rule_id && r.matched_ref) {
    $('testMatchedWrap').hidden = false;
    loadThumb(r.rule_id, r.matched_ref, $('testMatchedThumb'));
  } else {
    $('testMatchedWrap').hidden = true;
  }

  $('testResult').hidden = false;
  toast('实测完成（未发送消息、未扣次数）', 'ok');
}

// ── 事件绑定 ─────────────────────────────────────────
document.querySelectorAll('.tab').forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll('.tab, .panel').forEach(el => el.classList.remove('active'));
    btn.classList.add('active');
    $('tab-' + btn.dataset.tab).classList.add('active');
  };
});

$('toggleNewRule').onclick = () => {
  $('newRuleForm').hidden = !$('newRuleForm').hidden;
};
$('cancelNewRule').onclick = () => {
  $('newRuleForm').hidden = true;
};
$('newRuleForm').onsubmit = async e => {
  e.preventDefault();
  try {
    const data = await apiPost('rule_upsert', {
      name: $('newRuleName').value.trim(),
      reply: $('newRuleReply').value.trim(),
      ban_seconds: $('newRuleBan').value.trim() === '' ? null : Number($('newRuleBan').value),
      threshold: $('newRuleThreshold').value.trim() === '' ? null : Number($('newRuleThreshold').value),
      enabled: true,
    });
    state = data.state || data;
    $('newRuleForm').reset();
    $('newRuleForm').hidden = true;
    renderAll();
    toast(data.message || '分类已创建', 'ok');
  } catch (err) {
    toast(err.message, 'error');
  }
};

$('allowUploadInput').onchange = async e => {
  try {
    await uploadFiles('allow', e.target.files);
  } catch (err) {
    toast(err.message, 'error');
  } finally {
    e.target.value = '';
  }
};
bindDropzone(document.querySelector('.dropzone[data-scope="allow"]'), 'allow');

$('testerInput').onchange = async e => {
  try {
    await runTestFile(e.target.files?.[0]);
  } catch (err) {
    toast(err.message, 'error');
  } finally {
    e.target.value = '';
  }
};
$('testerDrop').addEventListener('dragover', e => {
  e.preventDefault();
  $('testerDrop').classList.add('dragover');
});
$('testerDrop').addEventListener('dragleave', () => $('testerDrop').classList.remove('dragover'));
$('testerDrop').addEventListener('drop', async e => {
  e.preventDefault();
  $('testerDrop').classList.remove('dragover');
  try {
    await runTestFile(e.dataTransfer?.files?.[0]);
  } catch (err) {
    toast(err.message, 'error');
  }
});

$('settingsForm').onsubmit = async e => {
  e.preventDefault();
  try {
    const data = await apiPost('settings', {
      enable_content_guard: $('cfgEnabled').checked,
      guard_deduct_quota: $('cfgDeductQuota').checked,
      guard_scope: $('cfgScope').value,
      guard_threshold: Number($('cfgThreshold').value),
      guard_allow_margin: Number($('cfgMargin').value),
      guard_ban_seconds: Number($('cfgBanSeconds').value),
      guard_ban_probability: Number($('cfgBanProb').value),
    });
    state = data.state || data;
    renderAll();
    toast(data.message || '设置已保存', 'ok');
  } catch (err) {
    toast(err.message, 'error');
  }
};

$('reloadBtn').onclick = () => refreshState().then(() => toast('已重新加载', 'ok')).catch(err => toast(err.message, 'error'));
$('refreshLogsBtn').onclick = () => refreshState().then(() => toast('记录已刷新', 'ok')).catch(err => toast(err.message, 'error'));

(async () => {
  try {
    if (!bridge) throw new Error('请从 AstrBot 插件详情的 Views 中打开此页面。');
    await bridge.ready();
    await refreshState();
    toast('已连接本地图片拦截库。', 'ok');
  } catch (err) {
    toast(err.message, 'error');
  }
})();
