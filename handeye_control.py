"""专门用于 Eye-in-Hand 手眼标定的本地 Web 控制面板（免重启 RDK 服务）。

连接现有 RDK Web 控制台（默认 http://127.0.0.1:8771），在本地 http://127.0.0.1:8772 提供：
1. 实时 9x6 内角点棋盘格检测叠加画面（绿框锁定提示，采样前一眼确认是否可识别）；
2. 手眼标定专用六轴遥控面板与键盘快捷键（方向键 / W S / Q E，空格一键采样，Esc 停止）；
3. 速度档位切换、J5 奇异位预警、10 组推荐姿态清单与样本角度覆盖追踪；
4. 一键采样 -> 求相机内参 -> 求手眼外参全流程状态反馈。
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

import cv2
import numpy as np

BOARD_SIZE = (9, 6)

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>手眼标定专用控制台 · Lumos Touch</title>
<style>
  :root {
    --bg: #0b1120;
    --panel: #111827;
    --card: #1e293b;
    --border: #334155;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --ok: #22c55e;
    --warn: #f59e0b;
    --err: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: system-ui, -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif;
    height: 100vh;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 16px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    gap: 12px;
  }
  header h1 {
    margin: 0;
    font-size: 16px;
    font-weight: 700;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .pill {
    font-size: 12px;
    padding: 3px 10px;
    border-radius: 999px;
    font-weight: 600;
    background: #1e293b;
    border: 1px solid var(--border);
  }
  .pill.ok { background: rgba(34,197,94,0.18); color: #86efac; border-color: rgba(34,197,94,0.5); }
  .pill.warn { background: rgba(245,158,11,0.18); color: #fcd34d; border-color: rgba(245,158,11,0.5); }
  .pill.err { background: rgba(239,68,68,0.2); color: #fca5a5; border-color: rgba(239,68,68,0.6); }

  .main {
    flex: 1;
    display: grid;
    grid-template-columns: 1.35fr 430px;
    gap: 12px;
    padding: 12px;
    min-height: 0;
  }
  .left {
    display: flex;
    flex-direction: column;
    gap: 10px;
    min-height: 0;
  }
  .video-card {
    flex: 1;
    background: #020617;
    border: 1px solid var(--border);
    border-radius: 10px;
    position: relative;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
    min-height: 0;
  }
  .video-card img {
    max-width: 100%;
    max-height: 100%;
    object-fit: contain;
    display: block;
  }
  .corner-badge {
    position: absolute;
    top: 10px;
    left: 10px;
    padding: 6px 12px;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 700;
    backdrop-filter: blur(6px);
  }
  .corner-badge.locked { background: rgba(22,163,74,0.88); color: #fff; }
  .corner-badge.missing { background: rgba(220,38,38,0.82); color: #fff; }
  .video-tools {
    position: absolute;
    top: 10px;
    right: 10px;
    display: flex;
    gap: 6px;
  }
  .video-tools button {
    background: rgba(15,23,42,0.8);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 10px;
    font-size: 12px;
    cursor: pointer;
  }
  .joints-bar {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 8px 12px;
    display: grid;
    grid-template-columns: repeat(6, 1fr);
    gap: 8px;
  }
  .joint-box {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 8px;
    text-align: center;
  }
  .joint-box.warn { border-color: var(--warn); background: rgba(245,158,11,0.16); }
  .joint-box .lbl { font-size: 11px; color: var(--muted); }
  .joint-box .val { font-size: 14px; font-weight: 700; font-family: ui-monospace, Consolas, monospace; }

  .right {
    display: flex;
    flex-direction: column;
    gap: 10px;
    overflow-y: auto;
    padding-right: 2px;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
  }
  .card h2 {
    margin: 0 0 8px 0;
    font-size: 13px;
    color: var(--accent);
    text-transform: uppercase;
    letter-spacing: 0.4px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .row {
    display: flex;
    gap: 8px;
    align-items: center;
    flex-wrap: wrap;
    margin-bottom: 8px;
  }
  .row:last-child { margin-bottom: 0; }
  input[type=number] {
    background: var(--card);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 8px;
    width: 78px;
    font-size: 14px;
    font-weight: 600;
  }
  button {
    border: 1px solid var(--border);
    background: var(--card);
    color: var(--text);
    border-radius: 7px;
    padding: 8px 10px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.12s, transform 0.05s, border-color 0.12s;
    user-select: none;
  }
  button:hover { background: #273549; }
  button:active, button.active { background: #0284c7; border-color: #38bdf8; color: #fff; }
  button.primary { background: #0284c7; border-color: #38bdf8; color: #fff; }
  button.primary:hover { background: #0369a1; }
  button.ready { background: #16a34a; border-color: #4ade80; color: #fff; }
  button.ready:hover { background: #15803d; }
  button.warn { background: #b45309; border-color: #f59e0b; color: #fff; }
  button.danger { background: #b91c1c; border-color: #ef4444; color: #fff; }
  button.danger:hover { background: #991b1b; }
  button.small { padding: 5px 9px; font-size: 12px; }
  button.speed-on { background: #0284c7; border-color: #38bdf8; color: #fff; }

  .pad {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 7px;
    margin-top: 6px;
  }
  .pad button {
    padding: 12px 6px;
    font-size: 13px;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 2px;
  }
  .pad button small { font-size: 10px; color: var(--muted); font-weight: 500; }
  .pad button.active small { color: #e0f2fe; }

  .msg-box {
    background: #020617;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 13px;
    color: #7dd3fc;
    min-height: 36px;
    display: flex;
    align-items: center;
  }
  .msg-box.ok { color: #86efac; border-color: rgba(34,197,94,0.5); }
  .msg-box.err { color: #fca5a5; border-color: rgba(239,68,68,0.5); }

  .checklist {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 5px;
    font-size: 12px;
  }
  .pose-item {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 8px;
    display: flex;
    align-items: center;
    gap: 6px;
    color: var(--muted);
  }
  .pose-item.done {
    border-color: rgba(34,197,94,0.5);
    background: rgba(34,197,94,0.12);
    color: #dcfce7;
  }
  .pose-item.next {
    border-color: var(--accent);
    color: #fff;
  }
  .hint { font-size: 12px; color: var(--muted); line-height: 1.45; }
  .log-list {
    max-height: 105px;
    overflow-y: auto;
    font-family: ui-monospace, Consolas, monospace;
    font-size: 11px;
    color: var(--muted);
    background: #020617;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 8px;
    line-height: 1.5;
  }
  .spread-bar {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
    font-size: 11px;
    color: var(--muted);
    margin-top: 6px;
  }
  .spread-bar span {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 2px 6px;
  }
</style>
</head>
<body>
<header>
  <h1>
    <span>🎯 手眼标定专用控制台</span>
    <span id="armPill" class="pill">连接中...</span>
    <span id="samplePill" class="pill">样本 0 / 10</span>
    <span id="j5Pill" class="pill ok" style="display:none">⚠️ J5 接近奇异区</span>
  </h1>
  <div style="display:flex;gap:8px;align-items:center">
    <a href="http://127.0.0.1:8771/" target="_blank" style="color:#7dd3fc;font-size:12px;text-decoration:none">打开原控制台 ↗</a>
    <button class="small danger" onclick="estop()">急停 E-STOP</button>
  </div>
</header>

<div class="main">
  <div class="left">
    <div class="video-card">
      <img id="stream" src="/stream_calib.mjpg" alt="腕部相机实时画面" onerror="reconnectStream()">
      <div id="cornerBadge" class="corner-badge missing">等待检测 9×6 棋盘格...</div>
      <div class="video-tools">
        <button onclick="toggleGrid()">切换九宫格</button>
      </div>
    </div>
    <div class="joints-bar" id="jointsBar">
      <div class="joint-box"><div class="lbl">J1 底座</div><div class="val" id="j0">-</div></div>
      <div class="joint-box"><div class="lbl">J2 肩部</div><div class="val" id="j1">-</div></div>
      <div class="joint-box"><div class="lbl">J3 肘部</div><div class="val" id="j2">-</div></div>
      <div class="joint-box"><div class="lbl">J4 腕转</div><div class="val" id="j3">-</div></div>
      <div class="joint-box" id="j4box"><div class="lbl">J5 腕俯仰</div><div class="val" id="j4">-</div></div>
      <div class="joint-box"><div class="lbl">J6 末端</div><div class="val" id="j5">-</div></div>
    </div>
  </div>

  <div class="right">
    <div id="msgBox" class="msg-box">就绪：请先调整机械臂使画面绿框锁定 9×6 棋盘格，停稳后按「采样」或空格键</div>

    <div class="card">
      <h2>
        <span>① 标定采集与求解</span>
        <span style="font-weight:500;color:var(--muted)">9×6 内角点 (10×7 方格)</span>
      </h2>
      <div class="row">
        <button id="dragBtn" class="warn" style="flex:1;padding:11px 12px;font-size:14px" onclick="toggleDrag()">✋ 开启手动掰动机械臂（重力补偿 · G）</button>
        <button id="autoBtn" class="small" style="padding:11px 10px" onclick="toggleAutoCapture()">🤖 静止自动抓拍：关</button>
      </div>
      <div class="row">
        <label for="squareSize" style="font-size:13px">单格边长 (mm)</label>
        <input id="squareSize" type="number" min="5" max="100" step="0.1" value="25">
        <button id="sampleBtn" class="primary" style="flex:1" onclick="sampleNow()">📸 采样当前棋盘格 (Space)</button>
      </div>
      <div class="row">
        <button class="primary" style="flex:1" onclick="solveCamera()">② 求相机内参</button>
        <button class="ready" style="flex:1" onclick="solveHandEye()">③ 求手眼外参</button>
        <button class="small" onclick="clearSamples()">清空</button>
      </div>
      <div id="graspStatusLine" class="hint">状态：加载中...</div>
    </div>

    <div class="card">
      <h2>
        <span>②-A 双轴环绕（终点/视线不动 · 手眼标定推荐）</span>
        <span style="font-weight:500;color:#4ade80">J1↔J5 / J2↔J4 反向</span>
      </h2>
      <div class="pad" style="grid-template-columns: repeat(4, 1fr)">
        <button data-cmd='{"orbit_yaw":1}'>⟲ 左绕看中<small>A (J1+ J5-)</small></button>
        <button data-cmd='{"orbit_yaw":-1}'>⟳ 右绕看中<small>D (J1- J5+)</small></button>
        <button data-cmd='{"orbit_pitch":1}'>⤴ 上绕俯视<small>R (J2- J4+)</small></button>
        <button data-cmd='{"orbit_pitch":-1}'>⤵ 下绕仰视<small>F (J2+ J4-)</small></button>
      </div>
      <div class="hint" style="margin-top:5px">
        双轴反向联动：大角度改变观测视角，同时尽量保持前方 ~34cm 棋盘格中心留在画面中间。
      </div>
    </div>

    <div class="card">
      <h2>
        <span>②-B 常规手动遥控（按住移动 · 松开即停）</span>
        <span id="phaseTxt" style="font-weight:500;color:var(--muted)">-</span>
      </h2>
      <div class="row" style="justify-content:space-between">
        <span style="font-size:12px;color:var(--muted)">速度档位：</span>
        <div style="display:flex;gap:6px">
          <button class="small" id="spd15" onclick="setSpeed(15)">精调 15°/s</button>
          <button class="small" id="spd30" onclick="setSpeed(30)">常规 30°/s</button>
          <button class="small" id="spd50" onclick="setSpeed(50)">快速 50°/s</button>
        </div>
      </div>
      <div class="pad">
        <button data-cmd='{"roll":-1}'>↺ 左滚<small>Q</small></button>
        <button data-cmd='{"pitch":-1}'>↑ 上仰<small>↑</small></button>
        <button data-cmd='{"roll":1}'>↻ 右滚<small>E</small></button>
        <button data-cmd='{"yaw":-1}'>← 左转<small>←</small></button>
        <button style="background:#334155" onclick="stopNow()">■ 停稳<small>Esc</small></button>
        <button data-cmd='{"yaw":1}'>→ 右转<small>→</small></button>
        <button data-cmd='{"reach":1}'>▲ 前伸<small>W</small></button>
        <button data-cmd='{"pitch":1}'>↓ 下俯<small>↓</small></button>
        <button data-cmd='{"reach":-1}'>▼ 后缩<small>S</small></button>
      </div>
      <div class="hint" style="margin-top:6px">
        键盘：<b>A/D</b> 水平环绕，<b>R/F</b> 垂直环绕，<b>Q/E</b> 滚转，<b>↑↓←→</b> 俯仰/左右，<b>W/S</b> 前后，<b>空格</b> 采样，<b>Esc</b> 停机
      </div>
    </div>

    <div class="card">
      <h2>
        <span>③ 推荐 10 组姿态清单（至少 8 组）</span>
        <span id="spreadTip" style="font-weight:500;color:var(--muted)">待采样</span>
      </h2>
      <div class="checklist" id="checklist"></div>
      <div class="spread-bar" id="spreadBar"></div>
      <div class="log-list" id="sampleLog" style="margin-top:6px">尚无采样记录</div>
    </div>
  </div>
</div>

<script>
const POSES = [
  '1. 居中 · 近距离',
  '2. 居中 · 远距离',
  '3. 偏左 · 略右倾',
  '4. 偏右 · 略左倾',
  '5. 上仰视角',
  '6. 下俯视角',
  '7. 腕部左滚 (Q)',
  '8. 腕部右滚 (E)',
  '9. 左上斜视 + 滚转',
  '10. 右下斜视 + 滚转'
];

let manualTimer = null, manualCmd = null, activeKey = null;
let lastStatus = null;
let boardLocked = false;
let recordedSamples = [];
let showGrid = true;
let autoCapture = false;
let autoBusy = false;
let autoCooldownUntil = 0;
let jointHistory = [];

function playBeep(ok = true) {
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.value = ok ? 880 : 320;
    gain.gain.value = 0.12;
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + (ok ? 0.14 : 0.22));
  } catch (e) {}
}

function toggleAutoCapture() {
  autoCapture = !autoCapture;
  jointHistory = [];
  const b = document.getElementById('autoBtn');
  b.textContent = autoCapture ? '🤖 静止自动抓拍：开' : '🤖 静止自动抓拍：关';
  b.className = autoCapture ? 'small ready' : 'small';
  setMsg(autoCapture
    ? '已开启静止自动抓拍：用手掰到新角度，等绿框出现并停稳约 0.8 秒即自动锁停采样并“叮”提示！'
    : '已关闭自动抓拍');
}

function setMsg(text, kind = '') {
  const el = document.getElementById('msgBox');
  el.textContent = text;
  el.className = 'msg-box' + (kind ? ' ' + kind : '');
}

async function apiAction(action, fields = {}) {
  const r = await fetch('/api/action', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({action, ...fields})
  });
  return await r.json();
}

async function sendManual(cmd) {
  try {
    await fetch('/api/manual', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(cmd)
    });
  } catch (e) {}
}

function startManual(cmd, btn) {
  stopManual();
  manualCmd = cmd;
  if (btn) btn.classList.add('active');
  sendManual(cmd);
  manualTimer = setInterval(() => sendManual(manualCmd), 110);
}

function stopManual() {
  if (manualTimer) { clearInterval(manualTimer); manualTimer = null; }
  if (manualCmd) { manualCmd = null; sendManual({yaw:0, pitch:0, reach:0, roll:0, orbit_yaw:0, orbit_pitch:0}); }
  document.querySelectorAll('.pad button.active').forEach(b => b.classList.remove('active'));
}

async function stopNow() {
  stopManual();
  const j = await apiAction('stop_motion');
  setMsg(j.message || '已停止');
  poll();
}

async function setSpeed(v) {
  const j = await apiAction('set_param', {key: 'max_joint_vel_deg_s', value: v});
  setMsg(`手动速度已设为 ${v}°/s`);
  poll();
}

async function toggleDrag() {
  stopManual();
  const j = await apiAction('toggle_drag');
  const txt = j.message || '已切换';
  setMsg(txt, txt.includes('急停') ? 'err' : 'ok');
  poll();
}

async function sampleNow() {
  stopManual();
  if (lastStatus && lastStatus.drag_mode) {
    await apiAction('set_drag', {enabled: false});
    await new Promise(r => setTimeout(r, 350));
  } else if (lastStatus && lastStatus.arm_phase !== 'paused') {
    await apiAction('stop_motion');
    await new Promise(r => setTimeout(r, 250));
  }
  const j = await apiAction('calibration_sample');
  const txt = j.message || '采样完成';
  const ok = txt.includes('已采样');
  setMsg(txt, ok ? 'ok' : 'err');
  if (ok && lastStatus && lastStatus.joints_deg) {
    recordedSamples.push([...lastStatus.joints_deg]);
    renderSamples();
  }
  poll();
}

async function solveCamera() {
  stopManual();
  const sq = Number(document.getElementById('squareSize').value);
  setMsg('正在求解相机内参...');
  const j = await apiAction('calibrate_camera', {square_mm: sq});
  const ok = !(j.message || '').includes('不足') && !(j.message || '').includes('请');
  setMsg(j.message || '完成', ok ? 'ok' : 'err');
  poll();
}

async function solveHandEye() {
  stopManual();
  const sq = Number(document.getElementById('squareSize').value);
  setMsg('正在求解手眼外参 T_end_camera...');
  const j = await apiAction('calibrate_hand_eye', {square_mm: sq});
  const ok = !(j.message || '').includes('不足') && !(j.message || '').includes('请');
  setMsg(j.message || '完成', ok ? 'ok' : 'err');
  poll();
}

async function clearSamples() {
  if (!confirm('确认清空当前已采的棋盘格样本？')) return;
  stopManual();
  const j = await apiAction('calibration_clear');
  recordedSamples = [];
  renderSamples();
  setMsg(j.message || '已清空');
  poll();
}

async function estop() {
  if (!confirm('确认触发急停并释放机械臂？')) return;
  stopManual();
  const j = await apiAction('estop');
  setMsg(j.message || '已急停', 'err');
  poll();
}

async function toggleGrid() {
  showGrid = !showGrid;
  await fetch('/api/local_opts', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({grid: showGrid})
  });
}

function renderChecklist(count) {
  const wrap = document.getElementById('checklist');
  wrap.innerHTML = POSES.map((label, idx) => {
    const cls = idx < count ? 'pose-item done' : (idx === count ? 'pose-item next' : 'pose-item');
    const icon = idx < count ? '✓' : (idx === count ? '▶' : '○');
    return `<div class="${cls}"><span>${icon}</span><span>${label}</span></div>`;
  }).join('');
}

function renderSamples() {
  const log = document.getElementById('sampleLog');
  const bar = document.getElementById('spreadBar');
  if (!recordedSamples.length) {
    log.textContent = '尚无采样记录';
    bar.innerHTML = '';
    document.getElementById('spreadTip').textContent = '待采样';
    return;
  }
  log.innerHTML = recordedSamples.map((j, i) =>
    `#${String(i + 1).padStart(2, '0')}  [${j.map(v => v.toFixed(1)).join(', ')}]`
  ).reverse().join('<br>');
  const mins = [0,1,2,3,4,5].map(k => Math.min(...recordedSamples.map(s => s[k])));
  const maxs = [0,1,2,3,4,5].map(k => Math.max(...recordedSamples.map(s => s[k])));
  const spans = [0,1,2,3,4,5].map(k => (maxs[k] - mins[k]).toFixed(0));
  bar.innerHTML = spans.map((sp, k) => `<span>J${k+1} 跨度 ${sp}°</span>`).join('');
  const maxRotSpan = Math.max(Number(spans[3]), Number(spans[4]), Number(spans[5]));
  document.getElementById('spreadTip').textContent =
    maxRotSpan >= 25 ? '姿态变化良好 ✓' : '建议加大腕部旋转角';
}

document.querySelectorAll('.pad button[data-cmd]').forEach(btn => {
  const cmd = JSON.parse(btn.dataset.cmd);
  btn.addEventListener('pointerdown', e => {
    e.preventDefault();
    btn.setPointerCapture(e.pointerId);
    startManual(cmd, btn);
  });
  btn.addEventListener('pointerup', () => stopManual());
  btn.addEventListener('pointercancel', () => stopManual());
});
window.addEventListener('blur', stopManual);

const keyMap = {
  ArrowUp: {pitch: -1}, ArrowDown: {pitch: 1},
  ArrowLeft: {yaw: -1}, ArrowRight: {yaw: 1},
  KeyW: {reach: 1}, KeyS: {reach: -1},
  KeyQ: {roll: -1}, KeyE: {roll: 1},
  KeyA: {orbit_yaw: 1}, KeyD: {orbit_yaw: -1},
  KeyR: {orbit_pitch: 1}, KeyF: {orbit_pitch: -1}
};
window.addEventListener('keydown', e => {
  if (e.target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) return;
  if (e.code === 'Space') { e.preventDefault(); sampleNow(); return; }
  if (e.code === 'KeyG') { e.preventDefault(); toggleDrag(); return; }
  if (e.code === 'Escape') { e.preventDefault(); stopNow(); return; }
  if (keyMap[e.code] && activeKey !== e.code) {
    e.preventDefault();
    activeKey = e.code;
    startManual(keyMap[e.code], null);
  }
});
window.addEventListener('keyup', e => {
  if (e.code === activeKey) { activeKey = null; stopManual(); }
});

async function poll() {
  try {
    const [rs, rc] = await Promise.all([fetch('/api/status'), fetch('/api/chessboard')]);
    const s = await rs.json();
    const c = await rc.json();
    lastStatus = s;

    const armPill = document.getElementById('armPill');
    armPill.textContent = s.real_arm ? `实机 CAN 在线 · ${s.camera_fps} FPS` : '仿真模式';
    armPill.className = 'pill ' + (s.real_arm ? 'ok' : 'warn');

    const cnt = s.calibration_samples || 0;
    const sp = document.getElementById('samplePill');
    sp.textContent = `样本 ${cnt} / 10`;
    sp.className = 'pill ' + (cnt >= 8 ? 'ok' : (cnt > 0 ? 'warn' : ''));
    renderChecklist(cnt);

    document.getElementById('phaseTxt').textContent = `状态: ${s.arm_phase} | ${s.max_joint_vel_deg_s}°/s`;
    document.getElementById('graspStatusLine').textContent = `系统提示：${s.grasp_status || '-'}`;

    const dragBtn = document.getElementById('dragBtn');
    if (s.drag_mode) {
      dragBtn.textContent = '🔒 重力补偿中：点此锁定当前姿态 (G)';
      dragBtn.className = 'danger';
    } else {
      dragBtn.textContent = '✋ 开启手动掰动机械臂（重力补偿 · G）';
      dragBtn.className = 'warn';
    }

    for (const v of [15, 30, 50]) {
      const b = document.getElementById('spd' + v);
      b.className = 'small' + (Math.round(s.max_joint_vel_deg_s) === v ? ' speed-on' : '');
    }

    if (s.joints_deg && s.joints_deg.length === 6) {
      s.joints_deg.forEach((deg, idx) => {
        document.getElementById('j' + idx).textContent = deg.toFixed(1) + '°';
      });
      const j5Warn = Math.abs(s.joints_deg[4]) >= 75;
      document.getElementById('j4box').className = 'joint-box' + (j5Warn ? ' warn' : '');
      document.getElementById('j5Pill').style.display = j5Warn ? 'inline-block' : 'none';
    }

    boardLocked = Boolean(c.found);
    const badge = document.getElementById('cornerBadge');
    const sBtn = document.getElementById('sampleBtn');
    if (boardLocked) {
      badge.textContent = `✓ 9×6 角点已锁定（画面占比 ${c.coverage_pct}%）可采样`;
      badge.className = 'corner-badge locked';
      sBtn.className = 'ready';
    } else {
      badge.textContent = '✕ 未检测到 9×6 内角点（请调整距离/角度或减少反光）';
      badge.className = 'corner-badge missing';
      sBtn.className = 'primary';
    }

    // 静止自动抓拍逻辑（免动手按键，带同步机械臂位姿）
    if (autoCapture && !autoBusy && Date.now() > autoCooldownUntil && s.joints_deg && s.joints_deg.length === 6) {
      jointHistory.push([...s.joints_deg]);
      if (jointHistory.length > 3) jointHistory.shift();
      if (boardLocked && jointHistory.length === 3) {
        const steady = [0,1,2,3,4,5].every(k =>
          Math.max(...jointHistory.map(h => h[k])) - Math.min(...jointHistory.map(h => h[k])) < 0.6
        );
        const lastRec = recordedSamples.length ? recordedSamples[recordedSamples.length - 1] : null;
        const movedEnough = !lastRec || [0,1,2,3,4,5].some(k => Math.abs(s.joints_deg[k] - lastRec[k]) >= 5.0);
        if (steady && movedEnough) {
          autoBusy = true;
          const wasDrag = Boolean(s.drag_mode);
          try {
            if (wasDrag) {
              await apiAction('set_drag', {enabled: false});
              await new Promise(r => setTimeout(r, 260));
            }
            const j = await apiAction('calibration_sample');
            const txt = j.message || '';
            if (txt.includes('已采样')) {
              playBeep(true);
              setMsg('🤖 自动抓拍成功：' + txt + (wasDrag ? '（已恢复重力补偿，请继续掰下一姿态）' : ''), 'ok');
              recordedSamples.push([...s.joints_deg]);
              renderSamples();
              autoCooldownUntil = Date.now() + 2000;
              if (recordedSamples.length >= 15) {
                toggleAutoCapture();
                setMsg('🤖 已自动抓拍满 15 组，可直接点击「求相机内参」→「求手眼外参」！', 'ok');
              }
            } else {
              autoCooldownUntil = Date.now() + 1000;
            }
            if (wasDrag && autoCapture) {
              await apiAction('set_drag', {enabled: true});
            }
          } finally {
            jointHistory = [];
            autoBusy = false;
          }
        }
      }
    }
  } catch (e) {
    document.getElementById('armPill').textContent = '连接 RDK 8771 失败';
    document.getElementById('armPill').className = 'pill err';
  }
}

function reconnectStream() {
  setTimeout(() => {
    const img = document.getElementById('stream');
    if (img) img.src = '/stream_calib.mjpg?t=' + Date.now();
  }, 800);
}

renderChecklist(0);
setInterval(poll, 300);
poll();
</script>
</body>
</html>
"""


class CalibrationStreamWorker:
    """后台拉取 RDK MJPEG 流（30fps 零阻塞转发），并在独立线程异步做 9x6 棋盘格角点检测。"""

    def __init__(self, upstream: str) -> None:
        self.upstream = upstream.rstrip("/")
        self._cond = threading.Condition()
        self._jpeg: Optional[bytes] = None
        self._seq = 0
        self._found = False
        self._coverage_pct = 0.0
        self._last_corners: Optional[np.ndarray] = None
        self._latest_color_lock = threading.Lock()
        self._latest_color: Optional[np.ndarray] = None
        self.show_grid = True
        self._stop = False
        threading.Thread(target=self._run_stream, name="calib_stream", daemon=True).start()
        threading.Thread(target=self._run_detect, name="calib_detect", daemon=True).start()

    def status(self) -> dict[str, Any]:
        with self._cond:
            return {"found": self._found, "coverage_pct": round(self._coverage_pct, 1)}

    def wait_next(self, last_seq: int, timeout: float = 1.5) -> tuple[int, Optional[bytes]]:
        with self._cond:
            self._cond.wait_for(lambda: self._jpeg is not None and self._seq != last_seq, timeout=timeout)
            if self._seq == last_seq:
                return last_seq, None
            return self._seq, self._jpeg

    def _run_detect(self) -> None:
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        while not self._stop:
            with self._latest_color_lock:
                frame = self._latest_color
                self._latest_color = None
            if frame is None:
                time.sleep(0.03)
                continue
            try:
                ch, cw = frame.shape[:2]
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                found, corners = cv2.findChessboardCorners(gray, BOARD_SIZE, flags)
                if found and corners is not None:
                    xs = corners[:, 0, 0]
                    ys = corners[:, 0, 1]
                    area = float((xs.max() - xs.min()) * (ys.max() - ys.min()))
                    cov = 100.0 * area / max(1.0, float(cw * ch))
                    with self._cond:
                        self._last_corners = corners
                        self._found = True
                        self._coverage_pct = cov
                else:
                    with self._cond:
                        self._last_corners = None
                        self._found = False
                        self._coverage_pct = 0.0
            except Exception:
                time.sleep(0.05)

    def _render_frame(self, jpg_bytes: bytes) -> bytes:
        arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return jpg_bytes
        h, w = frame.shape[:2]
        color = frame[:, : int(round(w * 2 / 3))].copy() if w > int(h * 1.6) else frame.copy()
        with self._latest_color_lock:
            self._latest_color = color.copy()

        ch, cw = color.shape[:2]
        if self.show_grid:
            for k in (1, 2):
                cv2.line(color, (cw * k // 3, 0), (cw * k // 3, ch), (80, 95, 115), 1)
                cv2.line(color, (0, ch * k // 3), (cw, ch * k // 3), (80, 95, 115), 1)

        with self._cond:
            corners = self._last_corners
        if corners is not None:
            cv2.drawChessboardCorners(color, BOARD_SIZE, corners, True)
            pts = corners.reshape(-1, 2).astype(np.int32)
            hull = cv2.convexHull(pts)
            cv2.polylines(color, [hull], True, (34, 197, 94), 2)

        ok, out = cv2.imencode(".jpg", color, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return out.tobytes() if ok else jpg_bytes

    def _run_stream(self) -> None:
        while not self._stop:
            try:
                req = urllib.request.Request(f"{self.upstream}/stream.mjpg")
                with urllib.request.urlopen(req, timeout=8.0) as resp:
                    buf = bytearray()
                    while not self._stop:
                        chunk = resp.read(16384)
                        if not chunk:
                            break
                        buf.extend(chunk)
                        # 只保留最新完整帧，避免积压延迟
                        last_start = -1
                        last_end = -1
                        pos = 0
                        while True:
                            s = buf.find(b"\xff\xd8", pos)
                            if s == -1:
                                break
                            e = buf.find(b"\xff\xd9", s + 2)
                            if e == -1:
                                break
                            last_start, last_end = s, e + 2
                            pos = last_end
                        if last_start != -1:
                            jpg = bytes(buf[last_start:last_end])
                            del buf[:last_end]
                            rendered = self._render_frame(jpg)
                            with self._cond:
                                self._jpeg = rendered
                                self._seq += 1
                                self._cond.notify_all()
                        elif len(buf) > 262144:
                            del buf[:-2]
            except Exception:
                with self._cond:
                    self._found = False
                    self._coverage_pct = 0.0
                time.sleep(0.4)


def run_server(upstream: str, port: int) -> None:
    worker = CalibrationStreamWorker(upstream)
    upstream_base = upstream.rstrip("/")

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, data: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _proxy(self, method: str, path: str, body: Optional[bytes] = None) -> None:
            url = f"{upstream_base}{path}"
            headers = {"Content-Type": "application/json"} if body is not None else {}
            req = urllib.request.Request(url, data=body, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=8.0) as resp:
                    data = resp.read()
                    ctype = resp.headers.get("Content-Type", "application/json; charset=utf-8")
                    self._send(resp.status, data, ctype)
            except urllib.error.HTTPError as e:
                self._send(e.code, e.read(), "application/json; charset=utf-8")
            except Exception as e:
                err = json.dumps({"message": f"上游连接失败: {e}"}, ensure_ascii=False).encode("utf-8")
                self._send(502, err, "application/json; charset=utf-8")

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self._send(200, HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif self.path == "/api/chessboard":
                data = json.dumps(worker.status(), ensure_ascii=False).encode("utf-8")
                self._send(200, data, "application/json; charset=utf-8")
            elif self.path == "/api/status":
                self._proxy("GET", "/api/status")
            elif self.path.startswith("/stream_calib.mjpg"):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                seq = -1
                try:
                    while True:
                        seq, jpg = worker.wait_next(seq, timeout=1.5)
                        if jpg is None:
                            continue
                        hdr = (
                            b"--frame\r\nContent-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                        )
                        self.wfile.write(hdr + jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            if self.path == "/api/local_opts":
                opts = json.loads(raw.decode("utf-8"))
                if "grid" in opts:
                    worker.show_grid = bool(opts["grid"])
                self._send(200, b'{"ok":true}', "application/json")
            elif self.path in ("/api/action", "/api/manual"):
                self._proxy("POST", self.path, raw)
            else:
                self.send_error(404)

        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"手眼标定专用控制台已启动: http://127.0.0.1:{port}/  (上游 RDK: {upstream_base})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="手眼标定专用本地 Web 控制台")
    parser.add_argument("--upstream", default="http://127.0.0.1:8771", help="RDK Web 控制台地址")
    parser.add_argument("--port", type=int, default=8772, help="本地监听端口")
    args = parser.parse_args()
    run_server(args.upstream, args.port)
