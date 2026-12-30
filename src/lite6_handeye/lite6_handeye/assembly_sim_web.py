"""Servidor web + interfaz 3D interactiva para simular ensambles USD en el Lite 6.

Permite simular el ensamble antes de pasarlo al robot real y ver en vivo qué objeto se está
trabajando, su fase (recogida, traslado, colocación, retiro), el estado de la ventosa y los
ángulos articulares J1..J6 del Lite 6.

    PYTHONPATH=src/lite6_handeye python3 -m lite6_handeye.assembly_sim_web --port 8085
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse


def _ensure_pxr():
    try:
        from pxr import Usd  # noqa: F401
    except ImportError as e:
        jemalloc = '/usr/lib/libjemalloc.so.2'
        if 'static TLS' in str(e) and os.path.exists(jemalloc) and jemalloc not in os.environ.get('LD_PRELOAD', ''):
            env = os.environ.copy()
            env['LD_PRELOAD'] = (jemalloc + ':' + env.get('LD_PRELOAD', '')).rstrip(':')
            os.execvpe(sys.executable, [sys.executable] + sys.argv, env)
        raise


def discover_usds(repo_root: str) -> list[dict]:
    patterns = [
        os.path.join(repo_root, 'cad', '**', '*.usd*'),
        os.path.join(repo_root, 'docker', 'data', 'ensambles', '*.usd*'),
        # dentro del contenedor lite6_gpu (docker/data montado aquí)
        '/home/ubuntu/.ros/lite6_handeye/ensambles/*.usd*',
    ]
    found = []
    seen = set()
    for pat in patterns:
        for p in sorted(glob.glob(pat, recursive=True)):
            if not os.path.isfile(p) or p in seen:
                continue
            if os.path.splitext(p)[1].lower() not in ('.usda', '.usd', '.usdc'):
                continue
            seen.add(p)
            rel = os.path.relpath(p, repo_root)
            found.append({'label': rel, 'path': os.path.abspath(p)})
    return found


SCAN_DIR = '/tmp/assembly_scan'   # fotos del barrido que escribe assembly_executor_node (mismo contenedor)

HTML = r"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Simulador de Ensamble — Lite 6</title>
<script type="importmap">
{ "imports": {
  "three": "https://unpkg.com/three@0.160.0/build/three.module.js",
  "three/": "https://unpkg.com/three@0.160.0/",
  "three/examples/jsm/": "https://unpkg.com/three@0.160.0/examples/jsm/",
  "urdf-loader": "https://unpkg.com/urdf-loader@0.12.3/src/URDFLoader.js"
} }
</script>
<style>
  :root {
    --bg: #0d1117; --panel: #161b22; --card: #1f2630; --border: #2d3748;
    --text: #e6edf3; --muted: #8b949e; --accent: #38bdf8; --ok: #22c55e;
    --warn: #f59e0b; --danger: #ef4444;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, sans-serif;
         background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column; overflow: hidden; }
  header { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; padding: 10px 14px;
           background: var(--panel); border-bottom: 1px solid var(--border); }
  header h1 { font-size: 15px; margin: 0 8px 0 0; font-weight: 600; color: var(--accent); letter-spacing: .2px; }
  label { font-size: 12px; color: var(--muted); display: flex; align-items: center; gap: 5px; }
  select, input[type=number] { background: var(--card); color: var(--text); border: 1px solid var(--border);
                               border-radius: 6px; padding: 5px 8px; font-size: 12px; }
  input[type=number] { width: 68px; }
  button { background: var(--card); color: var(--text); border: 1px solid var(--border);
           border-radius: 6px; padding: 6px 11px; font-size: 12px; font-weight: 500; cursor: pointer; }
  button:hover { border-color: var(--accent); }
  button.primary { background: #0284c7; border-color: #38bdf8; color: #fff; }
  button.primary:hover { background: #0369a1; }
  main { flex: 1; display: grid; grid-template-columns: 1fr 370px; min-height: 0; }
  .viewport { position: relative; display: flex; flex-direction: column; background: radial-gradient(circle at 50% 35%, #162032 0%, #0b0f17 80%); }
  canvas { flex: 1; width: 100%; height: 100%; display: block; cursor: grab; }
  canvas:active { cursor: grabbing; }
  .hud-top { position: absolute; top: 12px; left: 12px; display: flex; gap: 8px; align-items: center; pointer-events: none; }
  .pill { background: rgba(22,27,34,0.88); border: 1px solid var(--border); border-radius: 999px;
          padding: 5px 11px; font-size: 12px; backdrop-filter: blur(6px); display: flex; align-items: center; gap: 7px; }
  .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--muted); }
  .dot.on { background: var(--ok); box-shadow: 0 0 8px var(--ok); }
  .cam-btns { position: absolute; top: 12px; right: 12px; display: flex; gap: 6px; }
  .cam-btns button { padding: 4px 8px; font-size: 11px; background: rgba(22,27,34,0.85); }
  .timeline { display: flex; align-items: center; gap: 10px; padding: 8px 14px;
              background: var(--panel); border-top: 1px solid var(--border); }
  .timeline input[type=range] { flex: 1; accent-color: var(--accent); }
  .sidebar { background: var(--panel); border-left: 1px solid var(--border);
             padding: 12px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }
  .card h2 { margin: 0 0 8px; font-size: 12px; text-transform: uppercase; letter-spacing: .7px; color: var(--muted); }
  .active-box { border: 1.5px solid var(--accent); background: linear-gradient(145deg, rgba(56,189,248,0.12), rgba(31,38,48,0.95)); }
  .obj-header { display: flex; align-items: center; gap: 10px; margin-bottom: 8px; }
  .swatch { width: 22px; height: 22px; border-radius: 6px; border: 1px solid rgba(255,255,255,0.25); flex-shrink: 0; }
  .obj-name { font-size: 18px; font-weight: 700; }
  .phase { font-size: 13px; color: var(--accent); margin-bottom: 8px; font-weight: 500; }
  .kv { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; font-size: 12px; }
  .kv div { background: rgba(13,17,23,0.55); padding: 6px 8px; border-radius: 6px; }
  .kv span { display: block; color: var(--muted); font-size: 10px; text-transform: uppercase; }
  .kv strong { font-family: ui-monospace, SFMono-Regular, monospace; font-size: 12px; }
  .part-list { display: flex; flex-direction: column; gap: 6px; }
  .part-item { display: flex; align-items: center; gap: 9px; padding: 7px 9px; border-radius: 8px;
               background: rgba(13,17,23,0.5); border: 1px solid transparent; font-size: 13px; }
  .part-item.en_curso { border-color: var(--accent); background: rgba(56,189,248,0.12); }
  .part-item.colocado { opacity: .82; }
  .badge { margin-left: auto; font-size: 11px; padding: 2px 8px; border-radius: 999px; font-weight: 600; }
  .b-pendiente { background: #262f3d; color: var(--muted); }
  .b-en_curso { background: rgba(56,189,248,0.2); color: var(--accent); }
  .b-colocado { background: rgba(34,197,94,0.2); color: var(--ok); }
  .joints { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; font-family: ui-monospace, monospace; font-size: 12px; }
  .joints div { background: rgba(13,17,23,0.55); padding: 5px 7px; border-radius: 6px; text-align: center; }
  .joints span { color: var(--muted); font-size: 10px; display: block; }
  .warn { font-size: 12px; color: var(--warn); background: rgba(245,158,11,0.1);
          border: 1px solid rgba(245,158,11,0.3); padding: 7px 9px; border-radius: 6px; margin-top: 6px; }
  #btnLive.on { background: #dc2626; border-color: #dc2626; color: #fff; }
  .err { font-size: 12px; color: #fecaca; background: rgba(239,68,68,0.18);
         border: 1px solid var(--danger); padding: 8px 10px; border-radius: 6px; }
</style>
</head>
<body>
<header>
  <h1>Simulador Lite 6 · Ensamble USD</h1>
  <label>Ensamble
    <select id="usdSel"></select>
  </label>
  <label>Origen X (m) <input id="ox" type="number" step="0.01" value="0.30" /></label>
  <label>Y (m) <input id="oy" type="number" step="0.01" value="-0.10" /></label>
  <label>Yaw (°) <input id="oyaw" type="number" step="5" value="0" /></label>
  <button id="btnLoad" class="primary">Cargar</button>
  <button id="btnLive" style="display:none" title="Sincronizar con el robot real">● En vivo</button>
  <span id="liveInfo" style="font-size:12px;color:var(--muted)"></span>
  <label>Velocidad
    <select id="speedSel">
      <option value="0.5">0.5x</option>
      <option value="1" selected>1x</option>
      <option value="2">2x</option>
      <option value="4">4x</option>
    </select>
  </label>
</header>
<main>
  <section class="viewport">
    <canvas id="cv"></canvas>
    <div class="hud-top">
      <div class="pill"><span id="vacDot" class="dot"></span><span id="vacTxt">Vacío OFF</span></div>
      <div class="pill" id="progPill">0 / 0 piezas</div>
      <div class="pill" id="hudObj">En espera</div>
    </div>
    <div class="cam-btns">
      <span id="modelState" style="font-size:11px;color:#f59e0b;align-self:center"></span>
      <button id="btn3d">Vista 2D</button>
      <button onclick="camBtn(0.75, 0.55)">Iso</button>
      <button onclick="camBtn(0.0, 1.48)">Planta</button>
      <button onclick="camBtn(0.0, 0.20)">Frente</button>
    </div>
    <div class="timeline">
      <button id="btnPlay" class="primary">▶ Iniciar</button>
      <button id="btnStep">Paso +1</button>
      <button id="btnReset">↺ Reiniciar</button>
      <input id="scrub" type="range" min="0" max="0" value="0" />
      <span id="frameTxt" style="font-size:12px;color:var(--muted);min-width:68px;text-align:right">0 / 0</span>
    </div>
  </section>
  <aside class="sidebar">
    <div id="errBox" class="err" style="display:none"></div>
    <div class="card active-box">
      <h2>Objeto en trabajo</h2>
      <div class="obj-header">
        <div id="objSwatch" class="swatch" style="background:#475569"></div>
        <div id="objName" class="obj-name">Ninguno</div>
      </div>
      <div id="objPhase" class="phase">Cargando simulación...</div>
      <div class="kv">
        <div><span>Destino (mm)</span><strong id="objDest">—</strong></div>
        <div><span>Tamaño (mm)</span><strong id="objSize">—</strong></div>
        <div><span>Punta TCP (mm)</span><strong id="tcpPos">—</strong></div>
        <div><span>Ventosa</span><strong id="objVac">OFF</strong></div>
      </div>
    </div>
    <div class="card">
      <h2>Piezas del ensamble</h2>
      <div id="partList" class="part-list"></div>
      <div id="warnBox"></div>
    </div>
    <div class="card">
      <h2>Articulaciones Lite 6 (°)</h2>
      <div id="jointsGrid" class="joints"></div>
    </div>
    <div class="card" id="ctrlCard" style="display:none">
      <h2>Robot real · armado</h2>
      <label style="font-size:12px;display:block;margin-bottom:6px">Configuración
        <select id="runSel" style="width:100%"></select>
      </label>
      <div style="font-size:12px;margin-bottom:6px">Color del cubo para cada pieza
        <div id="pieceColors"></div>
      </div>
      <div style="font-size:12px;margin-bottom:6px">Zona de armado (centro y giro)
        <div style="display:flex;gap:4px;align-items:center;margin-top:3px">
          X <input id="zx" type="number" step="0.01" style="width:62px"> Y <input id="zy" type="number" step="0.01" style="width:62px">
          ° <input id="zyaw" type="number" step="5" style="width:48px">
        </div>
        <div style="display:flex;gap:4px;margin-top:4px">
          <button class="zn" data-dx="0.01" data-dy="0" title="+X 1 cm">X+</button>
          <button class="zn" data-dx="-0.01" data-dy="0" title="-X 1 cm">X−</button>
          <button class="zn" data-dx="0" data-dy="0.01" title="+Y 1 cm">Y+</button>
          <button class="zn" data-dx="0" data-dy="-0.01" title="-Y 1 cm">Y−</button>
          <button id="zReset" title="volver a la del ejecutor" style="flex:1">↺ actual</button>
        </div>
        <div id="zoneWarn" style="margin-top:4px"></div>
      </div>
      <label style="font-size:12px;display:block;margin-bottom:6px" title="Altura de la punta de la ventosa sobre la cara superior final del cubo al apagar el vacío. Negativo = presiona.">
        Soltar a <input id="relGap" type="number" step="0.5" min="-3" max="15" style="width:56px"> mm sobre el destino
        <span id="relInfo" style="color:var(--muted)"></span>
      </label>
      <div style="display:flex;gap:8px">
        <button id="btnRun" class="primary" style="flex:1">▶ Iniciar armado</button>
        <button id="btnStop" style="flex:1;background:#7f1d1d;border-color:#dc2626;color:#fff">■ Detener</button>
      </div>
      <div id="robotBox" class="err" style="display:none;margin-top:8px"></div>
      <button id="btnRecover" style="width:100%;margin-top:8px">⟳ Recuperar robot (borra el error y habilita los motores)</button>
      <button id="btnScan" style="width:100%;margin-top:8px">🔍 Detectar mesa (solo barrido, no agarra)</button>
      <div id="scanBox" style="display:none;margin-top:8px">
        <div id="scanInfo" style="font-size:12px;color:var(--muted);margin-bottom:4px"></div>
        <div id="scanImgs" style="display:grid;grid-template-columns:1fr 1fr;gap:4px"></div>
        <div id="cubeInfo" style="display:none;font-size:12px;color:var(--muted);margin:8px 0 4px">
          Centro interpretado de cada cubo: punto rojo = centro, cuadrícula = 5 mm, blanco = cubo calculado,
          celeste = borde visto. Si blanco y celeste no coinciden, el centro no es confiable.</div>
        <div id="cubeImgs" style="display:grid;grid-template-columns:1fr 1fr;gap:6px"></div>
      </div>
      <div id="runMsg" style="font-size:12px;margin-top:6px;color:var(--muted)">
        Elegí una configuración: se ve su plan en la vista. Antes de iniciar: zona de ensamble vacía,
        cubos de los colores pedidos sobre la mesa y nadie dentro del área del robot.</div>
    </div>
    <div class="card" id="liveCard" style="display:none">
      <h2>Robot real · registro</h2>
      <div id="errSummary" style="font-size:12px;margin-bottom:6px"></div>
      <div id="liveLog" style="font-family:ui-monospace,monospace;font-size:11px;max-height:260px;overflow:auto;
           white-space:pre-wrap;color:var(--muted)"></div>
    </div>
  </aside>
</main>
<script>
let sim = null, fIdx = 0, playing = false, lastTs = 0, acc = 0;
let camYaw = 0.72, camPitch = 0.55, camDist = 0.92;
const camTarget = [0.22, 0.05, 0.08];
let dragging = false, lx = 0, ly = 0;

const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');

function setCam(y, p) { camYaw = y; camPitch = p; draw(); }
function camBtn(y, p) { if (window.use3d && window.setCam3d) window.setCam3d(y, p); else setCam(y, p); }

function resize() {
  const r = cv.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  cv.width = Math.max(1, Math.floor(r.width * dpr));
  cv.height = Math.max(1, Math.floor(r.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw();
}
window.addEventListener('resize', resize);
// Pantalla -> punto de la mesa (z) en la vista 2D: inversa de project()
function unproject2d(sx, sy, z) {
  const r = cv.getBoundingClientRect();
  const f = Math.min(r.width, r.height) * 1.15;
  const u = (sx - r.left - r.width / 2) / f, v = -(sy - r.top - r.height / 2) / f;
  const cyw = Math.cos(camYaw), syw = Math.sin(camYaw), cp = Math.cos(camPitch), sp = Math.sin(camPitch);
  const R = [-syw, cyw, 0], U = [-cyw * sp, -syw * sp, cp], B = [cyw * cp, syw * cp, sp];
  const dir = [0, 1, 2].map(i => u * R[i] + v * U[i] - B[i]);
  if (Math.abs(dir[2]) < 1e-6) return null;
  const t = (z - camTarget[2] - camDist * B[2]) / dir[2];
  if (t <= 0) return null;
  return [camTarget[0] + camDist * B[0] + t * dir[0], camTarget[1] + camDist * B[1] + t * dir[1]];
}
cv.addEventListener('mousedown', e => {
  if (zoneDragStart(unproject2d(e.clientX, e.clientY, (sim && sim.table_z) || 0))) return;
  dragging = true; lx = e.clientX; ly = e.clientY;
});
cv.addEventListener('mousemove', e => {
  if (zoneDrag) return;
  const p = unproject2d(e.clientX, e.clientY, (sim && sim.table_z) || 0);
  cv.style.cursor = zoneHit(p) ? 'move' : '';
});
window.addEventListener('mouseup', () => { dragging = false; if (zoneDrag && !window.use3d) zoneDragEnd(); });
window.addEventListener('mousemove', e => {
  if (zoneDrag && !window.use3d) { zoneDragMove(unproject2d(e.clientX, e.clientY, (sim && sim.table_z) || 0)); return; }
  if (!dragging) return;
  camYaw -= (e.clientX - lx) * 0.008;
  camPitch = Math.max(0.08, Math.min(1.52, camPitch + (e.clientY - ly) * 0.008));
  lx = e.clientX; ly = e.clientY;
  draw();
});
cv.addEventListener('wheel', e => {
  e.preventDefault();
  camDist = Math.max(0.35, Math.min(2.2, camDist * (e.deltaY > 0 ? 1.08 : 0.92)));
  draw();
}, { passive: false });

function project(p) {
  const r = cv.getBoundingClientRect();
  const cx = r.width / 2, cy = r.height / 2;
  const f = Math.min(r.width, r.height) * 1.15;
  const dx = p[0] - camTarget[0], dy = p[1] - camTarget[1], dz = p[2] - camTarget[2];
  const cyw = Math.cos(camYaw), syw = Math.sin(camYaw);
  const cp = Math.cos(camPitch), sp = Math.sin(camPitch);
  // cámara mirando hacia camTarget desde distancia camDist
  const x1 = -syw * dx + cyw * dy;
  const y1 = -cyw * sp * dx - syw * sp * dy + cp * dz;
  const z1 = camDist - (cyw * cp * dx + syw * cp * dy + sp * dz);
  const z = Math.max(0.05, z1);
  return { x: cx + (x1 / z) * f, y: cy - (y1 / z) * f, z };
}

function rgbStr(c, a = 1) {
  return `rgba(${Math.round(c[0]*255)},${Math.round(c[1]*255)},${Math.round(c[2]*255)},${a})`;
}

function drawLine3D(a, b, stroke, width = 1.5, dash = []) {
  const pa = project(a), pb = project(b);
  ctx.save(); ctx.strokeStyle = stroke; ctx.lineWidth = width; ctx.setLineDash(dash);
  ctx.beginPath(); ctx.moveTo(pa.x, pa.y); ctx.lineTo(pb.x, pb.y); ctx.stroke(); ctx.restore();
}

// Área de trabajo (sector de anillo alrededor de la base) donde pueden estar los cubos
function sectorPts(pa, z) {
  const [r0, r1] = pa.r_m, [a0, a1] = pa.deg.map(d => d * Math.PI / 180), pts = [];
  for (let i = 0; i <= 48; i++) { const a = a0 + (a1 - a0) * i / 48; pts.push([r1 * Math.cos(a), r1 * Math.sin(a), z]); }
  for (let i = 48; i >= 0; i--) { const a = a0 + (a1 - a0) * i / 48; pts.push([r0 * Math.cos(a), r0 * Math.sin(a), z]); }
  return pts;
}

function drawCircleZ(cx, cy, z, rad, stroke, width = 1.2, dash = []) {
  ctx.save(); ctx.strokeStyle = stroke; ctx.lineWidth = width; ctx.setLineDash(dash);
  ctx.beginPath();
  for (let i = 0; i <= 64; i++) {
    const a = (i / 64) * Math.PI * 2;
    const p = project([cx + rad * Math.cos(a), cy + rad * Math.sin(a), z]);
    if (i === 0) ctx.moveTo(p.x, p.y); else ctx.lineTo(p.x, p.y);
  }
  ctx.stroke(); ctx.restore();
}

function boxFaces(center, size, color, alpha, outline) {
  const hx = size[0]/2, hy = size[1]/2, hz = size[2]/2;
  const [cx, cy, cz] = center;
  const V = [
    [cx-hx, cy-hy, cz-hz], [cx+hx, cy-hy, cz-hz], [cx+hx, cy+hy, cz-hz], [cx-hx, cy+hy, cz-hz],
    [cx-hx, cy-hy, cz+hz], [cx+hx, cy-hy, cz+hz], [cx+hx, cy+hy, cz+hz], [cx-hx, cy+hy, cz+hz],
  ];
  const F = [
    { idx:[4,5,6,7], shade:1.15 }, { idx:[0,3,2,1], shade:0.55 },
    { idx:[0,1,5,4], shade:0.85 }, { idx:[2,3,7,6], shade:0.80 },
    { idx:[1,2,6,5], shade:0.95 }, { idx:[3,0,4,7], shade:0.70 },
  ];
  return F.map(f => {
    const pts = f.idx.map(i => project(V[i]));
    const depth = pts.reduce((s, p) => s + p.z, 0) / 4;
    const col = color.map(v => Math.min(1, v * f.shade));
    return { pts, depth, fill: rgbStr(col, alpha), stroke: outline };
  });
}

function draw() {
  const r = cv.getBoundingClientRect();
  ctx.clearRect(0, 0, r.width, r.height);
  if (!sim) return;
  if (window.use3d && window.draw3d) { window.draw3d(sim, sim.frames[fIdx]); return; }
  const fr = sim.frames[fIdx];
  const tz = sim.table_z || 0;

  // Cuadrícula de la mesa
  for (let x = -0.1; x <= 0.501; x += 0.05)
    drawLine3D([x, -0.35, tz], [x, 0.35, tz], 'rgba(148,163,184,0.12)', 1);
  for (let y = -0.35; y <= 0.351; y += 0.05)
    drawLine3D([-0.1, y, tz], [0.5, y, tz], 'rgba(148,163,184,0.12)', 1);

  // Alcance útil 420 mm + zonas
  drawCircleZ(0, 0, tz, sim.reach_m, 'rgba(56,189,248,0.28)', 1.2, [6, 5]);
  let lblPickXY = [sim.pickup_xy[0], sim.pickup_xy[1] + 0.09], lblPickTxt = 'ZONA RECOGIDA';
  if (sim.pick_area) {
    const pts = sectorPts(sim.pick_area, tz).map(p => project(p));
    ctx.save(); ctx.strokeStyle = 'rgba(245,158,11,0.65)'; ctx.lineWidth = 1.5; ctx.beginPath();
    pts.forEach((p, i) => i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)); ctx.closePath(); ctx.stroke(); ctx.restore();
    const am = (sim.pick_area.deg[0] + sim.pick_area.deg[1]) / 2 * Math.PI / 180 + 0.5, rm = sim.pick_area.r_m[1] - 0.03;
    lblPickXY = [rm * Math.cos(am), rm * Math.sin(am)]; lblPickTxt = 'ÁREA DE RECOGIDA';
  } else drawCircleZ(sim.pickup_xy[0], sim.pickup_xy[1], tz, 0.075, 'rgba(245,158,11,0.65)', 1.5);
  drawCircleZ(sim.origin_xy[0], sim.origin_xy[1], tz, 0.065, 'rgba(56,189,248,0.75)', 1.5);

  const lblPick = project([lblPickXY[0], lblPickXY[1], tz]);
  const lblAsm = project([sim.origin_xy[0], sim.origin_xy[1] - 0.085, tz]);
  ctx.font = '11px system-ui'; ctx.textAlign = 'center';
  ctx.fillStyle = '#fbbf24'; ctx.fillText(lblPickTxt, lblPick.x, lblPick.y);
  ctx.fillStyle = '#38bdf8'; ctx.fillText('ZONA ENSAMBLE', lblAsm.x, lblAsm.y);

  // Ejes en la base del robot
  drawLine3D([0,0,tz], [0.09,0,tz], '#ef4444', 2);
  drawLine3D([0,0,tz], [0,0.09,tz], '#22c55e', 2);
  drawLine3D([0,0,tz], [0,0,tz+0.09], '#3b82f6', 2);

  // Caras 3D de fantasmas (destinos) + piezas reales ordenadas por profundidad
  let polys = [];
  sim.parts.forEach((pm, i) => {
    const ps = fr.parts[i];
    if (ps.status !== 'colocado') {
      polys = polys.concat(boxFaces(pm.target_center, pm.size, pm.color, 0.14, 'rgba(56,189,248,0.45)'));
    }
    const isActive = fr.active_idx === i;
    const outline = isActive ? '#ffffff' : 'rgba(15,23,42,0.85)';
    if (ps.center) polys = polys.concat(boxFaces(ps.center, pm.size, pm.color, isActive ? 0.98 : 0.90, outline));
  });
  // Gemelo: cubos vistos por la cámara en la mesa (inventario del último survey)
  (fr.inventory || []).forEach(c => {
    const s = 0.03, col = c.rgb || COLOR_RGB[c.color] || [0.6, 0.6, 0.6];
    const out = c.bad ? '#ef4444' : (c.confident ? 'rgba(226,232,240,0.7)' : 'rgba(250,204,21,0.9)');
    const fade = c.age_s != null && c.age_s > 20 ? 0.5 : 1;   // visto hace rato (fuera de la vista actual)
    polys = polys.concat(boxFaces([c.x, c.y, tz + s / 2], [s, s, s], col, (c.confident ? 0.75 : 0.35) * fade, out));
  });
  const gh = zoneGhost();
  if (gh) {
    drawCircleZ(gh.center[0], gh.center[1], tz, 0.065, '#f472b6', 2, [5, 4]);
    gh.targets.forEach((t, i) => polys = polys.concat(boxFaces(t, sim.parts[i].size, [0.96, 0.45, 0.71], 0.25, '#f472b6')));
  }
  // huella de la cámara en la mesa (lo que se está viendo ahora; NO es la zona de trabajo)
  if (fr.footprint) {
    const F = fr.footprint;
    const lb = project([F[0][0], F[0][1], tz]);
    ctx.font = '10px system-ui'; ctx.fillStyle = 'rgba(167,139,250,0.9)'; ctx.fillText('vista cámara', lb.x, lb.y - 4);
    for (let i = 0; i < F.length; i++)
      drawLine3D([F[i][0], F[i][1], tz], [F[(i + 1) % F.length][0], F[(i + 1) % F.length][1], tz], 'rgba(167,139,250,0.7)', 1.2, [3, 3]);
  }
  polys.sort((a, b) => b.depth - a.depth);
  for (const poly of polys) {
    ctx.beginPath();
    poly.pts.forEach((p, idx) => idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y));
    ctx.closePath();
    ctx.fillStyle = poly.fill; ctx.fill();
    ctx.strokeStyle = poly.stroke; ctx.lineWidth = poly.stroke === '#ffffff' ? 2 : 1; ctx.stroke();
  }

  // Línea guía y etiqueta flotante del objeto en trabajo
  if (fr.target) {
    drawCircleZ(fr.target[0], fr.target[1], tz, 0.022, '#f472b6', 2.2);
    drawLine3D([fr.target[0], fr.target[1], tz], [fr.target[0], fr.target[1], tz + 0.12], 'rgba(244,114,182,0.7)', 1.5, [4, 3]);
  }
  if (fr.active_idx !== null && fr.active_idx !== undefined && fr.parts[fr.active_idx].center) {
    const i = fr.active_idx;
    const pm = sim.parts[i], ps = fr.parts[i];
    drawLine3D(ps.center, pm.target_center, 'rgba(56,189,248,0.85)', 1.8, [5, 4]);
    const tag = project([ps.center[0], ps.center[1], ps.center[2] + pm.size[2] * 0.95]);
    ctx.save();
    ctx.font = 'bold 12px system-ui';
    const txt = `▶ ${pm.name}`;
    const tw = ctx.measureText(txt).width + 14;
    ctx.fillStyle = 'rgba(2,132,199,0.92)';
    ctx.strokeStyle = '#e0f2fe'; ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.roundRect(tag.x - tw/2, tag.y - 20, tw, 22, 6); ctx.fill(); ctx.stroke();
    ctx.fillStyle = '#fff'; ctx.textAlign = 'center'; ctx.fillText(txt, tag.x, tag.y - 5);
    ctx.restore();
  }

  // Brazo Lite 6 (eslabones + articulaciones + ventosa)
  const L = fr.links;
  for (let i = 0; i < L.length - 1; i++) {
    const isTool = i === L.length - 2;
    drawLine3D(L[i], L[i+1], isTool ? (fr.vacuum ? '#22c55e' : '#94a3b8') : '#e2e8f0', isTool ? 4.5 : (7 - i * 0.6));
  }
  L.forEach((pt, i) => {
    const p = project(pt);
    ctx.beginPath();
    const isTcp = i === L.length - 1;
    ctx.arc(p.x, p.y, isTcp ? 6 : 4.5, 0, Math.PI * 2);
    ctx.fillStyle = isTcp ? (fr.vacuum ? '#22c55e' : '#f43f5e') : '#38bdf8';
    ctx.fill();
    ctx.strokeStyle = '#0d1117'; ctx.lineWidth = 1.5; ctx.stroke();
  });
}

function updateUI() {
  if (!sim) return;
  const fr = sim.frames[fIdx];
  const n = sim.frames.length - 1;
  document.getElementById('scrub').value = fIdx;
  document.getElementById('frameTxt').textContent = `${fIdx} / ${n}`;

  const placed = fr.parts.filter(p => p.status === 'colocado').length;
  document.getElementById('progPill').textContent = `${placed} / ${sim.parts.length} piezas`;
  document.getElementById('vacDot').className = 'dot' + (fr.vacuum ? ' on' : '');
  document.getElementById('vacTxt').textContent = fr.vacuum ? 'Vacío ON' : 'Vacío OFF';
  document.getElementById('objVac').textContent = fr.vacuum ? 'ON (sujetando)' : 'OFF';
  document.getElementById('objVac').style.color = fr.vacuum ? '#22c55e' : '#8b949e';
  document.getElementById('tcpPos').textContent = fr.tcp.map(v => (v * 1000).toFixed(1)).join(', ');
  document.getElementById('objPhase').textContent = fr.phase;

  if (fr.active_idx !== null && fr.active_idx !== undefined) {
    const pm = sim.parts[fr.active_idx];
    document.getElementById('objName').textContent = pm.name;
    document.getElementById('hudObj').textContent = `Trabajando: ${pm.name}`;
    document.getElementById('objSwatch').style.background = rgbStr(pm.color);
    document.getElementById('objDest').textContent = pm.target_center.map(v => (v * 1000).toFixed(1)).join(', ');
    document.getElementById('objSize').textContent = pm.size.map(v => (v * 1000).toFixed(0)).join('×');
  } else {
    document.getElementById('objName').textContent = placed === sim.parts.length ? 'Completado' : 'En espera';
    document.getElementById('hudObj').textContent = fr.phase;
    document.getElementById('objSwatch').style.background = placed === sim.parts.length ? '#22c55e' : '#475569';
    document.getElementById('objDest').textContent = '—';
    document.getElementById('objSize').textContent = '—';
  }

  const list = document.getElementById('partList');
  const labelMap = { pendiente: 'Pendiente', en_curso: 'En trabajo', colocado: 'Colocado' };
  list.innerHTML = sim.parts.map((pm, i) => {
    const st = fr.parts[i].status;
    return `<div class="part-item ${st}">
      <div class="swatch" style="width:14px;height:14px;background:${rgbStr(pm.color)}"></div>
      <strong>${i+1}. ${pm.name}</strong>
      ${fr.parts[i].err ? `<span style="font-size:11px;color:${fr.parts[i].err.err_mm <= 3 ? '#22c55e' : '#f59e0b'}">${fr.parts[i].err.err_mm.toFixed(1)} mm</span>` : ''}
      <span class="badge b-${st}">${labelMap[st]}</span>
    </div>`;
  }).join('');

  document.getElementById('jointsGrid').innerHTML = fr.q_deg.map((d, i) =>
    `<div><span>J${i+1}</span>${d.toFixed(1)}°</div>`
  ).join('');
  draw();
}

async function loadSim() {
  playing = false; document.getElementById('btnPlay').textContent = '▶ Iniciar';
  const errBox = document.getElementById('errBox'); errBox.style.display = 'none';
  const usd = document.getElementById('usdSel').value;
  const ox = document.getElementById('ox').value, oy = document.getElementById('oy').value;
  const oyaw = document.getElementById('oyaw').value;
  const r = await fetch(`/api/simulate?usd=${encodeURIComponent(usd)}&ox=${ox}&oy=${oy}&oyaw=${oyaw}`);
  const data = await r.json();
  if (!r.ok) { errBox.textContent = data.error || 'Error cargando simulación'; errBox.style.display = 'block'; return; }
  sim = data; sim.usd_key = usd; fIdx = 0;
  const scrub = document.getElementById('scrub');
  scrub.max = sim.frames.length - 1; scrub.value = 0;
  document.getElementById('warnBox').innerHTML = (sim.warns || []).map(w => `<div class="warn">⚠ ${w}</div>`).join('');
  updateUI();
}

function tick(ts) {
  if (playing && sim) {
    const dt = lastTs ? (ts - lastTs) / 1000 : 0;
    const spd = parseFloat(document.getElementById('speedSel').value) || 1;
    acc += dt * 24 * spd;
    while (acc >= 1) {
      acc -= 1;
      if (fIdx < sim.frames.length - 1) fIdx++;
      else { playing = false; document.getElementById('btnPlay').textContent = '▶ Iniciar'; break; }
    }
    updateUI();
  }
  lastTs = ts;
  requestAnimationFrame(tick);
}

document.getElementById('btnPlay').onclick = () => {
  if (!sim) return;
  if (fIdx >= sim.frames.length - 1) fIdx = 0;
  playing = !playing;
  document.getElementById('btnPlay').textContent = playing ? '⏸ Pausar' : '▶ Iniciar';
};
document.getElementById('btnStep').onclick = () => {
  if (!sim) return;
  playing = false; document.getElementById('btnPlay').textContent = '▶ Iniciar';
  if (fIdx < sim.frames.length - 1) { fIdx++; updateUI(); }
};
document.getElementById('btnReset').onclick = () => {
  if (!sim) return;
  playing = false; document.getElementById('btnPlay').textContent = '▶ Iniciar';
  fIdx = 0; updateUI();
};
document.getElementById('scrub').oninput = e => {
  playing = false; document.getElementById('btnPlay').textContent = '▶ Iniciar';
  fIdx = parseInt(e.target.value, 10) || 0; updateUI();
};
document.getElementById('btnLoad').onclick = loadSim;

// ================= Gemelo digital (robot real) =================
const COLOR_RGB = window.COLOR_RGB = { rojo: [0.86, 0.15, 0.15], naranja: [0.96, 0.5, 0.1], amarillo: [0.95, 0.8, 0.1],
  verde: [0.13, 0.7, 0.3], celeste: [0.2, 0.7, 0.95], cian: [0.2, 0.7, 0.95], azul: [0.15, 0.3, 0.9],
  morado: [0.55, 0.25, 0.8], rosa: [0.95, 0.4, 0.65],
  blanco: [0.95, 0.95, 0.95], gris: [0.45, 0.45, 0.45], negro: [0.08, 0.08, 0.08] };
const ANY_RGB = [0.62, 0.66, 0.72];
// Color pedido para cada pieza: el elegido en la web; si no se tocó, el que muestra el diseño. Así se arma lo que se ve.
const pieceSel = {};
let lastInv = [], freeInv = [], selKey = '';
const pieceKey = pm => (sim.usd_key || '') + '|' + pm.name;
function nearestColor(rgb) {
  const d = n => COLOR_RGB[n].reduce((s, v, i) => s + (v - rgb[i]) ** 2, 0);
  return Object.keys(COLOR_RGB).filter(n => n !== 'cian').reduce((a, b) => d(b) < d(a) ? b : a);
}
function wanted(pm) {
  const k = pieceKey(pm);
  if (!(k in pieceSel)) pieceSel[k] = nearestColor(pm.design || pm.color);
  return pieceSel[k];
}
// Tal como lo vio la cámara, si hay uno de ese color en la mesa; si no, el color de catálogo
function seenRgb(name) {
  const c = lastInv.find(c => c.color === name && c.rgb);
  return c ? c.rgb : (COLOR_RGB[name] || ANY_RGB);
}
function showPieceColors(running) {
  const box = document.getElementById('pieceColors');
  const count = n => freeInv.filter(c => c.color === n).length;
  const names = Object.keys(COLOR_RGB).filter(n => n !== 'cian');
  const key = JSON.stringify([sim.parts.map(pm => [pieceKey(pm), wanted(pm)]), names.map(count), running]);
  if (key === selKey || box.contains(document.activeElement)) return;
  selKey = key;
  box.innerHTML = '';
  for (const pm of sim.parts) {
    const row = document.createElement('div');
    row.style.cssText = 'display:flex;gap:6px;align-items:center;margin-top:3px';
    const sw = document.createElement('span'), sel = document.createElement('select');
    sw.style.cssText = 'width:14px;height:14px;border-radius:4px;border:1px solid var(--border);background:' + rgbStr(seenRgb(wanted(pm)));
    sel.style.flex = '1'; sel.dataset.piece = pm.name; sel.disabled = running;
    sel.add(new Option('cualquiera', ''));
    for (const n of names) sel.add(new Option(n + (lastInv.length ? ` (${count(n)} en la mesa)` : ''), n));
    sel.value = wanted(pm);
    sel.onchange = () => { pieceSel[pieceKey(pm)] = sel.value; sel.blur(); selKey = ''; showPieceColors(false); };
    const lb = document.createElement('span'); lb.textContent = pm.name; lb.style.minWidth = '70px';
    row.append(sw, lb, sel); box.appendChild(row);
  }
  const need = {};
  sim.parts.forEach(pm => { const w = wanted(pm); if (w) need[w] = (need[w] || 0) + 1; });
  const miss = lastInv.length && !running ? Object.keys(need).filter(n => need[n] > count(n)) : [];
  if (miss.length) {
    const w = document.createElement('div'); w.className = 'warn';
    w.textContent = '⚠ Según el último barrido no alcanzan los cubos de color: ' + miss.join(', ');
    box.appendChild(w);
  }
}
let live = false, liveTimer = null, liveKey = '', liveBusy = false;

let runSelUsd = null;
// Zona de armado elegida en la web (null = la del ejecutor). Se manda al iniciar armado o detección.
let runOrigin = null;
function zoneInputs(o) {
  document.getElementById('zx').value = o.xy[0].toFixed(3);
  document.getElementById('zy').value = o.xy[1].toFixed(3);
  document.getElementById('zyaw').value = Math.round(o.yaw);
}
function zoneFromInputs() {
  runOrigin = { xy: [parseFloat(document.getElementById('zx').value), parseFloat(document.getElementById('zy').value)],
                yaw: parseFloat(document.getElementById('zyaw').value) || 0 };
  liveKey = '';
}
['zx', 'zy', 'zyaw'].forEach(id => document.getElementById(id).onchange = zoneFromInputs);
document.querySelectorAll('.zn').forEach(b => b.onclick = () => {
  zoneFromInputs();
  runOrigin.xy = [runOrigin.xy[0] + parseFloat(b.dataset.dx), runOrigin.xy[1] + parseFloat(b.dataset.dy)];
  zoneInputs(runOrigin);
});
document.getElementById('zReset').onclick = () => { runOrigin = null; liveKey = ''; };
// Arrastre de la zona de armado con el mouse (2D y 3D): se agarra cerca de su centro
let zoneDrag = null, twRunning = false;
function zoneCenter() { return runOrigin ? runOrigin.xy : (sim && sim.origin_xy); }
function zoneHit(p) {
  const c = zoneCenter();
  return !!(live && !twRunning && sim && p && c && Math.hypot(p[0] - c[0], p[1] - c[1]) < 0.07);
}
function zoneDragStart(p) {
  if (!zoneHit(p)) return false;
  const c = zoneCenter();
  zoneDrag = { off: [c[0] - p[0], c[1] - p[1]], xy: c.slice() };
  return true;
}
function zoneDragMove(p) {
  if (!zoneDrag || !p) return;
  const q = v => Math.round(v / 0.005) * 0.005;                  // pasos de 5 mm
  let xy = [q(p[0] + zoneDrag.off[0]), q(p[1] + zoneDrag.off[1])];
  const r = Math.hypot(...xy);
  if (r > 0.45) xy = xy.map(v => v * 0.45 / r);
  zoneDrag.xy = xy;
  zoneInputs({ xy, yaw: runOrigin ? runOrigin.yaw : parseFloat(document.getElementById('zyaw').value) || 0 });
  draw();
}
function zoneDragEnd() {
  if (!zoneDrag) return;
  runOrigin = { xy: zoneDrag.xy, yaw: parseFloat(document.getElementById('zyaw').value) || 0 };
  zoneDrag = null; liveKey = '';
}
// Destinos desplazados mientras se arrastra (vista previa antes de recargar el plan)
function zoneGhost() {
  if (!zoneDrag || !sim) return null;
  const d = [zoneDrag.xy[0] - sim.origin_xy[0], zoneDrag.xy[1] - sim.origin_xy[1]];
  return { center: zoneDrag.xy, targets: sim.parts.map(pm => [pm.target_center[0] + d[0], pm.target_center[1] + d[1], pm.target_center[2]]) };
}
// Cubos del mapa que caen en la zona de armado (destinos ± media arista + 4 cm, como el ejecutor)
function zoneConflicts(inventory) {
  if (!sim || !sim.parts.length) return [];
  const T = sim.parts.map(pm => pm.target_center), m = 0.015 + 0.04;
  const x0 = Math.min(...T.map(t => t[0])) - m, x1 = Math.max(...T.map(t => t[0])) + m;
  const y0 = Math.min(...T.map(t => t[1])) - m, y1 = Math.max(...T.map(t => t[1])) + m;
  return inventory.filter(c => c.x >= x0 && c.x <= x1 && c.y >= y0 && c.y <= y1);
}
let selSynced = false;
async function ensureLiveSim(tw) {
  const rs = document.getElementById('runSel');
  if (!selSynced && rs.options.length && tw.usd) {       // al abrir: la configuración que ya tiene el ejecutor
    selSynced = true;
    if ([...rs.options].some(o => o.value === tw.usd)) { rs.value = tw.usd; runSelUsd = tw.usd; }
  }
  // en curso: el ensamble del ejecutor; detenido: el elegido en "Robot real · armado"
  const usd = tw.running || !runSelUsd ? tw.usd : runSelUsd;
  tw = { ...tw, usd };
  if (!tw.running && runOrigin) tw = { ...tw, origin_xy: runOrigin.xy, origin_yaw_deg: runOrigin.yaw };
  if (!runOrigin && tw.origin_xy) zoneInputs({ xy: tw.origin_xy, yaw: tw.origin_yaw_deg || 0 });
  const key = `${tw.usd}|${tw.origin_xy}|${tw.origin_yaw_deg}`;
  if (!tw.usd || key === liveKey) return;
  liveKey = key;
  const sel = document.getElementById('usdSel');
  if (![...sel.options].some(o => o.value === tw.usd)) sel.add(new Option(tw.usd.split('/').pop(), tw.usd));
  sel.value = tw.usd;
  document.getElementById('ox').value = tw.origin_xy[0];
  document.getElementById('oy').value = tw.origin_xy[1];
  document.getElementById('oyaw').value = tw.origin_yaw_deg;
  await loadSim();
}

async function pollLive() {
  if (!live || liveBusy) return;
  liveBusy = true;
  try {
    const r = await fetch('/api/live');
    const d = await r.json();
    const tw = d.twin || {};
    await ensureLiveSim(tw);
    const info = document.getElementById('liveInfo');
    if (!d.links) { info.textContent = 'sin /ufactory/joint_states'; info.style.color = '#ef4444'; return; }
    info.style.color = d.js_age < 1 ? '#22c55e' : '#f59e0b';
    info.textContent = `joints ${d.js_age.toFixed(1)} s · ejecutor ${tw.running ? 'EN CURSO' : (d.twin_age == null ? 'sin datos' : 'detenido')}`
      + (d.cam ? ` · cámara: ${d.cam.status}${d.cam.age_s != null ? ` (mapa hace ${d.cam.age_s} s)` : ''}` : '');
    if (!sim) return;
    sim.pick_area = tw.pick_area || { r_m: [0.15, 0.42], deg: [-90, 90] };
    const tz = sim.table_z || 0, P = tw.parts || {};
    lastInv = (tw.inventory || []).filter(c => !c.bad);
    const parts = sim.parts.map((pm, i) => {
      const t = P[pm.name] || {};
      if (!pm.design) pm.design = pm.color;
      const want = tw.running ? t.color : wanted(pm);
      pm.color = t.rgb || (t.seen && COLOR_RGB[t.seen]) || (want ? seenRgb(want) : ANY_RGB);
      let center = null;
      if (t.status === 'colocado') center = pm.target_center;
      else if (tw.carried === pm.name) center = [d.tcp[0], d.tcp[1], d.tcp[2] - pm.size[2] / 2];
      else if (t.pick_xy) center = [t.pick_xy[0], t.pick_xy[1], tz + pm.size[2] / 2];
      return { center, status: t.status || 'pendiente', err: t.error };
    });
    // el inventario no se refresca al tomar un cubo: ocultar los que ya se tomaron
    const taken = Object.values(P).filter(t => t.pick_xy && t.status !== 'pendiente').map(t => t.pick_xy);
    // cubos en la mesa: mapa en vivo de la cámara si existe; si no, el inventario del último survey
    const placedXY = parts.filter(p => p.center && p.status === 'colocado').map(p => p.center);
    const camCubes = (d.cam && d.cam.cubes) || [];
    const src = camCubes.length || (d.cam && d.cam.age_s != null)
      ? camCubes.map(c => ({ ...c, confident: !!c.color, bad: false, live: true }))
      : (tw.inventory || []);
    const inventory = src.filter(c => !taken.some(p => Math.hypot(p[0] - c.x, p[1] - c.y) < 0.02) &&
                                      !placedXY.some(p => Math.hypot(p[0] - c.x, p[1] - c.y) < 0.02) &&
                                      !(tw.carried && d.tcp && Math.hypot(d.tcp[0] - c.x, d.tcp[1] - c.y) < 0.03));
    freeInv = inventory.filter(c => !c.bad);                 // sin los que ya se usaron
    const ai = sim.parts.findIndex(pm => pm.name === tw.active);
    twRunning = !!tw.running;
    const clash = tw.running ? [] : zoneConflicts(inventory);
    document.getElementById('zoneWarn').innerHTML = clash.length
      ? `<div class="warn">⚠ ${clash.length} cubo(s) dentro de la zona de armado: ` +
        clash.map(c => `(${(1000 * c.x).toFixed(0)}, ${(1000 * c.y).toFixed(0)})`).join(', ') + ' mm. Desplazala.</div>'
      : '';
    ['zx', 'zy', 'zyaw', 'zReset'].forEach(id => document.getElementById(id).disabled = !!tw.running);
    document.querySelectorAll('.zn').forEach(b => b.disabled = !!tw.running);
    document.getElementById('btnRun').disabled = !!tw.running;
    document.getElementById('btnStop').disabled = !tw.running;
    document.getElementById('btnScan').disabled = !!tw.running;
    document.getElementById('btnRecover').disabled = !!tw.running;
    const rb = document.getElementById('robotBox');
    rb.style.display = tw.robot ? '' : 'none';
    rb.textContent = tw.robot ? `⚠ ${tw.robot}. No se moverá hasta recuperarlo.` : '';
    showScan(tw.scan);
    showPieceColors(!!tw.running);
    document.getElementById('runSel').disabled = !!tw.running;
    if (!tw.running) Object.keys(P).forEach(k => { if (!sim.parts.some(pm => pm.name === k)) delete P[k]; });
    sim.frames = [{ q_deg: d.q_deg, links: d.links, tcp: d.tcp, vacuum: !!tw.vacuum,
      active_idx: ai >= 0 ? ai : null, active_name: tw.active, phase: tw.phase || '—',
      parts, inventory, target: tw.target, footprint: d.cam && d.cam.footprint }];
    fIdx = 0;
    updateUI();
    document.getElementById('liveLog').textContent = (tw.log || []).slice().reverse().join('\n');
    const E = tw.errors || [];
    document.getElementById('errSummary').innerHTML = E.length
      ? `Error de colocación: medio <b>${(E.reduce((s, e) => s + e.err_mm, 0) / E.length).toFixed(1)} mm</b>, máx <b>${Math.max(...E.map(e => e.err_mm)).toFixed(1)} mm</b> (meta 3 mm)<br>`
        + E.map(e => `${e.pieza}: ${e.err_mm.toFixed(1)} mm (dx ${e.dx_mm.toFixed(1)}, dy ${e.dy_mm.toFixed(1)}), giro ${e.giro_deg.toFixed(1)}°`
                     + (e.suelta_mm != null ? `, soltó a ${e.suelta_mm.toFixed(1)} mm` : '')).join('<br>')
      : '';
    const rgEl = document.getElementById('relGap');
    if (tw.release_gap_mm != null && document.activeElement !== rgEl && !rgEl.dataset.edited) rgEl.value = tw.release_gap_mm.toFixed(1);
    rgEl.oninput = () => { rgEl.dataset.edited = '1'; };
    rgEl.disabled = !!tw.running;
    const rels = Object.values(P).filter(t => t.release).map(t => t.release.medido_mm);
    document.getElementById('relInfo').textContent = rels.length ? `(última: ${rels[rels.length - 1].toFixed(1)} mm)` : '';
  } catch (e) {
    document.getElementById('liveInfo').textContent = 'sin conexión con el servidor';
  } finally { liveBusy = false; }
}

function setLive(on) {
  live = on;
  const b = document.getElementById('btnLive');
  b.classList.toggle('on', on);
  b.textContent = on ? '■ Detener vivo' : '● En vivo';
  document.querySelector('.timeline').style.display = on ? 'none' : '';
  document.getElementById('liveCard').style.display = on ? '' : 'none';
  document.getElementById('ctrlCard').style.display = on ? '' : 'none';
  playing = false;
  clearInterval(liveTimer);
  if (on) { liveKey = ''; liveTimer = setInterval(pollLive, 120); pollLive(); }
  else { document.getElementById('liveInfo').textContent = ''; loadSim(); }
}
document.getElementById('btnLive').onclick = () => setLive(!live);

async function fillRunSel() {
  const items = await (await fetch('/api/list')).json();
  const demos = items.filter(it => /demo\d/.test(it.label));
  const rest = items.filter(it => !/demo\d/.test(it.label) && /ensambles/.test(it.path));
  const sel = document.getElementById('runSel');
  const name = it => it.label.split('/').pop().replace('.usda', '');
  sel.innerHTML = demos.map(it => `<option value="${it.path}">★ ${name(it)}</option>`).join('')
    + rest.map(it => `<option value="${it.path}">${name(it)}</option>`).join('');
  runSelUsd = sel.value || null;
  sel.onchange = () => { runSelUsd = sel.value; liveKey = ''; };
}
async function post(url, body) {
  const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
  const d = await r.json();
  if (!d.ok) throw new Error(d.error || 'error');
  return d.message;
}
document.getElementById('btnRun').onclick = async () => {
  const sel = document.getElementById('runSel');
  const name = sel.options[sel.selectedIndex].text;
  if (!confirm(`Iniciar el armado "${name}" en el robot REAL.\n\n` +
               '¿Zona de ensamble vacía, cubos sobre la mesa y nadie dentro del área del robot?')) return;
  const m = document.getElementById('runMsg');
  const body = { usd: sel.value, piece_colors: sim.parts.filter(wanted).map(pm => `${pm.name}:${wanted(pm)}`).join(',') };
  if (runOrigin) { body.origin_xy = runOrigin.xy; body.origin_yaw_deg = runOrigin.yaw; }
  const rg = parseFloat(document.getElementById('relGap').value);
  if (Number.isFinite(rg)) body.release_gap_mm = rg;
  try { m.style.color = '#22c55e'; m.textContent = await post('/api/run', body); }
  catch (e) { m.style.color = '#ef4444'; m.textContent = e.message; }
};
document.getElementById('btnScan').onclick = async () => {
  const sel = document.getElementById('runSel');
  if (!confirm('Detección de la mesa: el robot REAL recorre las vistas del barrido (no agarra nada).\n\n' +
               '¿Nadie dentro del área del robot?')) return;
  const m = document.getElementById('runMsg');
  const body = { usd: sel.value };
  if (runOrigin) { body.origin_xy = runOrigin.xy; body.origin_yaw_deg = runOrigin.yaw; }
  try { m.style.color = '#22c55e'; m.textContent = await post('/api/survey', body); }
  catch (e) { m.style.color = '#ef4444'; m.textContent = e.message; }
};
document.getElementById('btnRecover').onclick = async () => {
  if (!confirm('Recuperar el robot REAL: borra el error y habilita los motores. El brazo puede moverse un poco al soltar los frenos.\n\n' +
               '¿Parada de emergencia liberada, causa del error revisada y nadie dentro del área del robot?')) return;
  const m = document.getElementById('runMsg');
  try { m.style.color = '#22c55e'; m.textContent = await post('/api/recover'); }
  catch (e) { m.style.color = '#ef4444'; m.textContent = e.message; }
};
let scanShown = '';
function stackText(c) {                                  // qué hay debajo de un cubo apilado (estimado)
  if (!c.debajo) return c.nivel > 1 ? `<br>nivel ${c.nivel}` : '';
  let t = `<br><b>nivel ${c.nivel}, encima de:</b>`;
  for (let l = c.nivel - 1; l >= 1; l--) {
    const s = c.debajo.filter(d => d.layers === l);
    t += `<br>nivel ${l}: ` + (s.length ? s.map(d => `${d.color} (${(1000 * d.x).toFixed(0)}, ${(1000 * d.y).toFixed(0)}) mm`).join(', ') : 'no se ve');
  }
  return t;
}
function showScan(sc) {
  if (!sc) return;
  document.getElementById('scanBox').style.display = '';
  document.getElementById('scanInfo').textContent =
    `Barrido ${sc.stamp}: vista ${sc.n}/${sc.total} · contorno naranja = parte que cuenta; clic para ampliar`;
  const key = sc.stamp + '/' + sc.n + (sc.pilas ? '/pilas' : '');
  if (key === scanShown) return;
  scanShown = key;
  const box = document.getElementById('scanImgs');
  box.innerHTML = '';
  for (let i = 1; i <= sc.n; i++) {
    const url = `/api/scan/vista_${i}.jpg?t=${encodeURIComponent(key)}`;
    const a = document.createElement('a'); a.href = url; a.target = '_blank';
    a.innerHTML = `<img src="${url}" style="width:100%;border-radius:4px;display:block" title="vista ${i}">`;
    box.appendChild(a);
  }
  const cubes = sc.cubes || [], cb = document.getElementById('cubeImgs');
  document.getElementById('cubeInfo').style.display = cubes.length ? '' : 'none';
  cb.innerHTML = '';
  for (const c of cubes) {
    const url = `/api/scan/${c.img}?t=${encodeURIComponent(sc.stamp)}`, d = document.createElement('div');
    d.innerHTML = `<a href="${url}" target="_blank"><img src="${url}" style="width:100%;border-radius:4px;display:block"></a>
      <div style="font-size:11px;font-variant-numeric:tabular-nums"><span style="display:inline-block;width:10px;height:10px;border-radius:2px;border:1px solid var(--border);background:${rgbStr(c.rgb || ANY_RGB)}"></span> <b>${c.color || 'sin color'}</b>
      x ${(1000 * c.x).toFixed(1)} · y ${(1000 * c.y).toFixed(1)} mm · giro ${(c.yaw * 180 / Math.PI).toFixed(0)}°<br>
      <span style="color:${c.ok ? '#22c55e' : '#f59e0b'}">ajuste ${c.residual_px.toFixed(1)} px</span>
      · alto calculado ${(1000 * c.height).toFixed(0)} mm${stackText(c)}</div>`;
    cb.appendChild(d);
  }
}
document.getElementById('btnStop').onclick = async () => {
  const m = document.getElementById('runMsg');
  try { m.style.color = '#f59e0b'; m.textContent = await post('/api/stop'); }
  catch (e) { m.style.color = '#ef4444'; m.textContent = e.message; }
};
document.getElementById('usdSel').onchange = loadSim;

(async () => {
  resize();
  const r = await fetch('/api/list');
  const items = await r.json();
  const sel = document.getElementById('usdSel');
  sel.innerHTML = items.map(it => `<option value="${it.path}">${it.label}</option>`).join('');
  const pref = items.find(it => it.label.includes('h1.5mm'));
  if (pref) sel.value = pref.path;
  if (items.length) await loadSim();
  requestAnimationFrame(tick);
  try {
    const r2 = await fetch('/api/live');
    if (r2.ok) { document.getElementById('btnLive').style.display = ''; await fillRunSel(); setLive(true); }
  } catch (e) {}
})();
</script>
<script type="module">
// ================= Vista 3D (three.js + URDF real: Lite 6 + soporte + Orbbec + ventosa) =================
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import URDFLoader from 'urdf-loader';

const cv2d = document.getElementById('cv');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(window.devicePixelRatio);
renderer.domElement.id = 'cv3';
cv2d.after(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0d1117);
const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 20);
const controls = new OrbitControls(camera, renderer.domElement);
const TGT = [0.20, 0.05, 0.16];
const R2T = (p) => new THREE.Vector3(p[0], p[2], -p[1]);       // ROS z-arriba -> three y-arriba
controls.target.copy(R2T(TGT));
controls.enableDamping = true;

scene.add(new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 1.1));
const sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.position.set(1.2, 2.0, 1.0); scene.add(sun);
const fill = new THREE.DirectionalLight(0xffffff, 0.5); fill.position.set(-1, 0.8, -1.2); scene.add(fill);

const world = new THREE.Group(); world.rotation.x = -Math.PI / 2; scene.add(world);   // marco link_base
// Mouse -> punto de la mesa (ROS x, y) en la vista 3D
const ray = new THREE.Raycaster(), ndc = new THREE.Vector2(), hit = new THREE.Vector3();
function pick3d(e) {
  const r = renderer.domElement.getBoundingClientRect();
  ndc.set((e.clientX - r.left) / r.width * 2 - 1, -(e.clientY - r.top) / r.height * 2 + 1);
  ray.setFromCamera(ndc, camera);
  const tz = (window.sim3dTz || 0);
  return ray.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 1, 0), -tz), hit) ? [hit.x, -hit.z] : null;
}
// en captura sobre el contenedor: decide antes que OrbitControls si el arrastre mueve la zona
renderer.domElement.parentElement.addEventListener('pointerdown', e => {
  if (e.target !== renderer.domElement) return;
  if (zoneDragStart(pick3d(e))) { controls.enabled = false; e.stopPropagation(); }
}, true);
renderer.domElement.addEventListener('pointermove', e => {
  if (zoneDrag) { zoneDragMove(pick3d(e)); return; }
  renderer.domElement.style.cursor = zoneHit(pick3d(e)) ? 'move' : '';
});
window.addEventListener('pointerup', () => { if (zoneDrag && window.use3d) { zoneDragEnd(); controls.enabled = true; } });
const table = new THREE.Mesh(new THREE.PlaneGeometry(1.0, 1.0),
  new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.95 }));
table.position.set(0.2, 0, -0.0005); world.add(table);
const grid = new THREE.GridHelper(1.0, 20, 0x475569, 0x3b4656); grid.rotation.x = Math.PI / 2;
grid.position.set(0.2, 0, 0.0002); world.add(grid);
world.add(new THREE.AxesHelper(0.09));

let robot = null, robotState = 'cargando modelo...';
(async () => {
  try {
    const r = await fetch('/api/urdf');
    if (!r.ok) throw new Error((await r.json()).error || r.status);
    const loader = new URDFLoader();
    const baseMeshCb = loader.loadMeshCb.bind(loader);
    loader.loadMeshCb = (path, manager, done) => baseMeshCb(path, manager, (obj, err) => {
      // ColladaLoader gira la malla Z-arriba a Y-arriba; el URDF ya está en Z-arriba
      if (obj && /\.dae$/i.test(path)) obj.rotation.set(0, 0, 0);
      done(obj, err);
    });
    robot = loader.parse(await r.text(), '');
    robot.traverse(o => { if (o.isMesh) { o.castShadow = false; } });
    world.add(robot);
    robotState = 'ok';
    window.draw && window.draw();
  } catch (e) { robotState = 'sin modelo URDF (' + e.message + '): brazo simplificado'; console.warn(e); }
})();

const dyn = new THREE.Group(); world.add(dyn);
const BOX = new THREE.BoxGeometry(1, 1, 1);
const EDGES = new THREE.EdgesGeometry(BOX);
const matCache = new Map();
function mat(rgb, opacity) {
  const k = rgb.join(',') + '|' + opacity;
  if (!matCache.has(k)) matCache.set(k, new THREE.MeshStandardMaterial({
    color: new THREE.Color(rgb[0], rgb[1], rgb[2]), roughness: 0.6, transparent: opacity < 1, opacity,
    depthWrite: opacity >= 1 }));
  return matCache.get(k);
}
const lineMats = new Map();
function lmat(color, dashed) {
  const k = color + dashed;
  if (!lineMats.has(k)) lineMats.set(k, dashed
    ? new THREE.LineDashedMaterial({ color, dashSize: 0.008, gapSize: 0.006, transparent: true, opacity: 0.8 })
    : new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.85 }));
  return lineMats.get(k);
}
function box(center, size, rgb, opacity, edge, yaw = 0) {
  const m = new THREE.Mesh(BOX, mat(rgb, opacity));
  m.position.set(...center); m.scale.set(...size); m.rotation.z = yaw; dyn.add(m);
  if (edge) { const e = new THREE.LineSegments(EDGES, lmat(edge, false)); e.position.copy(m.position);
    e.scale.copy(m.scale); e.rotation.z = yaw; dyn.add(e); }
}
function polyline(pts, color, dashed = false, closed = false) {
  const g = new THREE.BufferGeometry().setFromPoints(pts.map(p => new THREE.Vector3(...p)));
  const l = closed ? new THREE.LineLoop(g, lmat(color, dashed)) : new THREE.Line(g, lmat(color, dashed));
  if (dashed) l.computeLineDistances();
  dyn.add(l);
}
function circle(cx, cy, z, r, color, dashed = false) {
  const pts = []; for (let i = 0; i < 64; i++) { const a = i / 64 * 2 * Math.PI; pts.push([cx + r * Math.cos(a), cy + r * Math.sin(a), z]); }
  polyline(pts, color, dashed, true);
}
function clearDyn() {
  for (const o of [...dyn.children]) { if (o.geometry && o.geometry !== BOX && o.geometry !== EDGES) o.geometry.dispose(); dyn.remove(o); }
}

window.draw3d = function (sim, fr) {
  const tz = sim.table_z || 0;
  window.sim3dTz = tz;
  clearDyn();
  circle(0, 0, tz + 0.001, sim.reach_m, 0x38bdf8, true);
  if (sim.pick_area) polyline(sectorPts(sim.pick_area, tz + 0.001), 0xf59e0b, false, true);
  else circle(sim.pickup_xy[0], sim.pickup_xy[1], tz + 0.001, 0.075, 0xf59e0b);
  circle(sim.origin_xy[0], sim.origin_xy[1], tz + 0.001, 0.065, 0x38bdf8);
  sim.parts.forEach((pm, i) => {
    const ps = fr.parts[i];
    if (ps.status !== 'colocado') box(pm.target_center, pm.size, [0.22, 0.74, 0.97], 0.15, 0x38bdf8);
    if (ps.center) box(ps.center, pm.size, pm.color, 1, fr.active_idx === i ? 0xffffff : 0x0f172a);
  });
  (fr.inventory || []).forEach(c => {
    const s = 0.03, col = c.rgb || (window.COLOR_RGB || {})[c.color] || [0.6, 0.6, 0.6];
    const fade = c.age_s != null && c.age_s > 20 ? 0.5 : 1;
    const edge = c.bad ? 0xef4444 : (c.confident ? 0xe2e8f0 : 0xfacc15);
    box([c.x, c.y, tz + s / 2], [s, s, s], col, (c.confident ? 0.8 : 0.4) * fade, edge, c.yaw || 0);
  });
  if (fr.target) {
    circle(fr.target[0], fr.target[1], tz + 0.002, 0.022, 0xf472b6);
    polyline([[fr.target[0], fr.target[1], tz], [fr.target[0], fr.target[1], tz + 0.12]], 0xf472b6, true);
  }
  if (fr.footprint) polyline(fr.footprint.map(p => [p[0], p[1], tz + 0.002]), 0xa78bfa, true, true);
  if (fr.active_idx != null && fr.parts[fr.active_idx].center) {
    const pm = sim.parts[fr.active_idx];
    polyline([fr.parts[fr.active_idx].center, pm.target_center], 0x38bdf8, true);
  }
  if (robot) {
    fr.q_deg.forEach((d, i) => robot.setJointValue('joint' + (i + 1), d * Math.PI / 180));
  } else {
    polyline(fr.links, 0xe2e8f0);
  }
  const gh = zoneGhost();
  if (gh) {
    circle(gh.center[0], gh.center[1], tz + 0.003, 0.065, 0xf472b6, true);
    gh.targets.forEach((t, i) => box(t, sim.parts[i].size, [0.96, 0.45, 0.71], 0.35, 0xf472b6));
  }
  // punta de la ventosa: verde con vacío
  const tcp = new THREE.Mesh(new THREE.SphereGeometry(0.006, 16, 12),
    new THREE.MeshBasicMaterial({ color: fr.vacuum ? 0x22c55e : 0xf43f5e }));
  tcp.position.set(...fr.tcp); dyn.add(tcp);
  const st = document.getElementById('modelState');
  if (st) st.textContent = robotState === 'ok' ? '' : robotState;
};

window.setCam3d = function (yaw, pitch) {
  // yaw 0 = desde +x (frente al robot, mirando hacia la base); la mesa de trabajo queda delante
  const d = 1.55, t = TGT;
  const p = [t[0] + d * Math.cos(pitch) * Math.cos(yaw), t[1] + d * Math.cos(pitch) * Math.sin(yaw), t[2] + d * Math.sin(pitch)];
  camera.position.copy(R2T(p)); controls.target.copy(R2T(t)); controls.update();
};
window.setCam3d(0.75, 0.55);

window.use3d = true;
function applyMode() {
  cv2d.style.display = window.use3d ? 'none' : '';
  renderer.domElement.style.display = window.use3d ? '' : 'none';
  document.getElementById('btn3d').textContent = window.use3d ? 'Vista 2D' : 'Vista 3D';
  window.draw && window.draw();
}
document.getElementById('btn3d').onclick = () => { window.use3d = !window.use3d; applyMode(); };
applyMode();

function loop() {
  const el = renderer.domElement;
  if (window.use3d && el.clientWidth > 0) {
    const w = el.clientWidth, h = el.clientHeight;
    if (el.width !== Math.round(w * renderer.getPixelRatio()) || el.height !== Math.round(h * renderer.getPixelRatio())) {
      renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
    }
    controls.update();
    renderer.render(scene, camera);
  }
  requestAnimationFrame(loop);
}
loop();
</script>
</body>
</html>
"""


class LiveBridge:
    """Puente ROS 2 para el gemelo digital: estados articulares reales + estado del ejecutor de ensamble."""

    JOINTS = [f'joint{i}' for i in range(1, 7)]

    def __init__(self, js_topic: str, twin_topic: str, data_dir: str | None = None,
                 image_topic: str = '/camera/color/image_raw', info_topic: str = '/camera/color/camera_info'):
        import threading
        import time

        import rclpy
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from sensor_msgs.msg import CameraInfo, Image, JointState
        from std_msgs.msg import String

        self._time = time.time
        self.lock = threading.Lock()
        self.q = None
        self.t_js = None
        self.twin = {}
        self.t_twin = None
        rclpy.init()
        self.node = rclpy.create_node('assembly_twin_web')
        self.node.create_subscription(JointState, js_topic, self._on_js, 20)
        self.node.create_subscription(String, twin_topic, self._on_twin,
                                      QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        # modelo del robot (para la vista 3D): del robot_state_publisher; se guarda copia para
        # poder dibujarlo aunque el bringup no esté corriendo
        self._desc_cache = os.path.join(data_dir or '/tmp', 'twin_robot_description.urdf')
        self._desc = open(self._desc_cache).read() if os.path.exists(self._desc_cache) else None
        self.node.create_subscription(String, '/robot_description', self._on_desc,
                                      QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        # Cámara -> mapa de cubos en vivo (si hay calibración mano-ojo)
        self.watch = None
        calib = os.path.join(data_dir or '', 'lite6_zed_calib.yaml')
        if data_dir and os.path.exists(calib):
            from lite6_handeye import calib_io
            from lite6_handeye.cube_watch import CubeWatcher
            X = calib_io.tf_dict_to_T(calib_io.load_result(calib)['eef_to_optical'])
            self.watch = CubeWatcher(X)
            from rclpy.qos import qos_profile_sensor_data   # RELIABLE con imágenes de 2.7 MB no llega nada
            self.node.create_subscription(Image, image_topic, lambda m: setattr(self.watch, 'img', m),
                                          qos_profile_sensor_data)
            self.node.create_subscription(CameraInfo, info_topic, lambda m: setattr(self.watch, 'info', m), 1)
            threading.Thread(target=self._watch_loop, daemon=True).start()
        else:
            print(f'gemelo: sin {calib}, no se actualizan los cubos con la cámara')
        threading.Thread(target=rclpy.spin, args=(self.node,), daemon=True).start()

    def _watch_loop(self):
        import time
        while True:
            try:
                with self.lock:
                    tw, q = self.twin, self.q
                carry = None
                if tw.get('vacuum') and q is not None:
                    from lite6_handeye.assembly_sim import lite6_link_points
                    carry = lite6_link_points(q)[-1][:2]
                self.watch.step(self._time(), carrying_xy=carry)
            except Exception as e:  # noqa: BLE001
                self.watch.status = f'error: {e!r}'[:200]
            time.sleep(0.6)

    def _on_js(self, m):
        pos = dict(zip(m.name, m.position))
        if all(j in pos for j in self.JOINTS):
            with self.lock:
                self.q = [pos[j] for j in self.JOINTS]
                self.t_js = self._time()
            if self.watch is not None:
                self.watch.on_q(self.t_js, self.q)

    def _on_desc(self, m):
        if m.data and m.data != self._desc:
            self._desc = m.data
            try:
                with open(self._desc_cache, 'w') as f:
                    f.write(m.data)
            except OSError:
                pass

    def _call(self, client, req, timeout=8.0):
        import time
        if not client.wait_for_service(timeout_sec=3.0):
            raise RuntimeError(f'servicio {client.srv_name} no disponible (¿ejecutor corriendo?)')
        fut = client.call_async(req)
        t = time.time()
        while not fut.done():
            if time.time() - t > timeout:
                raise RuntimeError(f'timeout en {client.srv_name}')
            time.sleep(0.02)
        return fut.result()

    @staticmethod
    def _origin_params(origin_xy, origin_yaw_deg):
        """Parámetros de la zona de armado (vacío = no se cambian)."""
        from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
        out = []
        if origin_xy is not None:
            xy = [float(v) for v in origin_xy]
            if len(xy) != 2 or not all(math.isfinite(v) for v in xy) or math.hypot(*xy) > 0.45:
                raise RuntimeError(f'zona de armado inválida: {origin_xy}')
            out.append(Parameter(name='assembly_origin_xy', value=ParameterValue(
                type=ParameterType.PARAMETER_DOUBLE_ARRAY, double_array_value=xy)))
        if origin_yaw_deg is not None:
            out.append(Parameter(name='assembly_origin_yaw_deg', value=ParameterValue(
                type=ParameterType.PARAMETER_DOUBLE, double_value=float(origin_yaw_deg))))
        return out

    @staticmethod
    def _release_params(release_gap_mm):
        from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
        if release_gap_mm is None:
            return []
        g = float(release_gap_mm)
        if not (math.isfinite(g) and -3.0 <= g <= 15.0):
            raise RuntimeError(f'altura de suelta fuera de rango (-3 a 15 mm): {release_gap_mm}')
        return [Parameter(name='release_gap_m', value=ParameterValue(
            type=ParameterType.PARAMETER_DOUBLE, double_value=g / 1000.0))]

    def start_assembly(self, usd: str, piece_colors: str = '', start_step: int = 1,
                       origin_xy=None, origin_yaw_deg=None, release_gap_mm=None) -> str:
        from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
        from rcl_interfaces.srv import SetParameters
        from std_srvs.srv import Trigger
        if not os.path.isfile(usd):
            raise RuntimeError(f'no existe {usd}')
        if self.twin.get('running'):
            raise RuntimeError('ya hay un ensamble en curso')
        # cada cliente por separado: start_survey/stop_assembly pueden haber creado otros antes
        if not hasattr(self, '_cli_set'):
            self._cli_set = self.node.create_client(SetParameters, '/assembly_executor/set_parameters')
        if not hasattr(self, '_cli_run'):
            self._cli_run = self.node.create_client(Trigger, '/assembly_executor/assemble')
        S, I = ParameterType.PARAMETER_STRING, ParameterType.PARAMETER_INTEGER
        req = SetParameters.Request(parameters=[
            Parameter(name='usd_path', value=ParameterValue(type=S, string_value=usd)),
            Parameter(name='piece_colors', value=ParameterValue(type=S, string_value=piece_colors)),
            Parameter(name='start_step', value=ParameterValue(type=I, integer_value=int(start_step))),
        ] + self._origin_params(origin_xy, origin_yaw_deg) + self._release_params(release_gap_mm))
        bad = [r.reason for r in self._call(self._cli_set, req).results if not r.successful]
        if bad:
            raise RuntimeError('parámetros rechazados: ' + '; '.join(bad))
        r = self._call(self._cli_run, Trigger.Request())
        if not r.success:
            raise RuntimeError(r.message)
        return r.message

    def start_survey(self, usd: str, origin_xy=None, origin_yaw_deg=None) -> str:
        """Detección de la mesa: fija usd_path (zona de ensamble y colores pedidos) y llama ~/survey."""
        from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
        from rcl_interfaces.srv import SetParameters
        from std_srvs.srv import Trigger
        if self.twin.get('running'):
            raise RuntimeError('ya hay un ensamble en curso')
        if not hasattr(self, '_cli_survey'):
            self._cli_survey = self.node.create_client(Trigger, '/assembly_executor/survey')
        if usd:
            if not os.path.isfile(usd):
                raise RuntimeError(f'no existe {usd}')
            if not hasattr(self, '_cli_set'):
                self._cli_set = self.node.create_client(SetParameters, '/assembly_executor/set_parameters')
            req = SetParameters.Request(parameters=[Parameter(name='usd_path', value=ParameterValue(
                type=ParameterType.PARAMETER_STRING, string_value=usd))] + self._origin_params(origin_xy, origin_yaw_deg))
            bad = [r.reason for r in self._call(self._cli_set, req).results if not r.successful]
            if bad:
                raise RuntimeError('parámetros rechazados: ' + '; '.join(bad))
        r = self._call(self._cli_survey, Trigger.Request())
        if not r.success:
            raise RuntimeError(r.message)
        return r.message

    def stop_assembly(self) -> str:
        from std_srvs.srv import Trigger
        if not hasattr(self, '_cli_stop'):
            self._cli_stop = self.node.create_client(Trigger, '/assembly_executor/stop')
        r = self._call(self._cli_stop, Trigger.Request())
        return r.message

    def recover_robot(self) -> str:
        from std_srvs.srv import Trigger
        if not hasattr(self, '_cli_recover'):
            self._cli_recover = self.node.create_client(Trigger, '/assembly_executor/recover')
        r = self._call(self._cli_recover, Trigger.Request())
        if not r.success:
            raise RuntimeError(r.message)
        return r.message

    def robot_description(self):
        return self._desc

    def _on_twin(self, m):
        try:
            tw = json.loads(m.data)
        except ValueError:
            return
        with self.lock:
            self.twin, self.t_twin = tw, self._time()
        # Cada vista nueva del barrido del ejecutor recarga el mapa de cubos con el inventario de toda
        # el área; la cámara en vivo después solo corrige lo que cae dentro de su vista.
        sc = tw.get('scan')
        key = sc and (sc.get('stamp'), sc.get('n'))
        if self.watch is not None and key and key != getattr(self, '_seeded', None):
            self._seeded = key
            self.watch.seed(tw.get('inventory') or [], self._time())

    def snapshot(self, tcp_offset: float = 0.071) -> dict:
        import math

        from lite6_handeye.assembly_sim import lite6_link_points
        with self.lock:
            q, t_js, twin, t_tw = self.q, self.t_js, self.twin, self.t_twin
        now = self._time()
        out = {'twin': twin, 'twin_age': None if t_tw is None else now - t_tw,
               'cam': self.watch.snapshot(now) if self.watch is not None else None}
        if q is not None:
            pts = lite6_link_points(q, tcp_offset=tcp_offset)
            out.update(q_deg=[round(math.degrees(a), 1) for a in q], links=pts, tcp=pts[-1], js_age=now - t_js)
        return out


def make_handler(repo_root: str, default_usd: str | None = None, live: LiveBridge | None = None, sim: bool = False):
    page = HTML
    if sim:                                    # que nadie confunda la simulación con el robot real
        page = (HTML.replace('Robot real ·', 'Robot simulado (Genesis) ·').replace('el robot REAL', 'el robot SIMULADO (Genesis)')
                .replace('con el robot real', 'con el robot simulado'))
    from lite6_handeye import assembly_sim

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            u = urlparse(self.path)
            if live is None:
                return self._send(404, b'{"error": "servidor sin --live"}', 'application/json')
            try:
                n = int(self.headers.get('Content-Length') or 0)
                body = json.loads(self.rfile.read(n) or b'{}')
                if u.path == '/api/run':
                    msg = live.start_assembly(str(body.get('usd', '')), str(body.get('piece_colors', '')),
                                              int(body.get('start_step', 1)), body.get('origin_xy'),
                                              body.get('origin_yaw_deg'), body.get('release_gap_mm'))
                elif u.path == '/api/survey':
                    msg = live.start_survey(str(body.get('usd', '')), body.get('origin_xy'),
                                            body.get('origin_yaw_deg'))
                elif u.path == '/api/recover':
                    msg = live.recover_robot()
                elif u.path == '/api/stop':
                    msg = live.stop_assembly()
                else:
                    return self._send(404, b'{"error": "no existe"}', 'application/json')
                print(f'POST {u.path} {body} -> {msg}', flush=True)
                return self._send(200, json.dumps({'ok': True, 'message': msg}).encode('utf-8'), 'application/json')
            except Exception as e:  # noqa: BLE001
                print(f'POST {u.path} -> ERROR {e}', flush=True)
                return self._send(400, json.dumps({'ok': False, 'error': str(e)}).encode('utf-8'),
                                  'application/json')

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == '/':
                return self._send(200, page.encode('utf-8'), 'text/html; charset=utf-8')
            if u.path == '/api/list':
                items = discover_usds(repo_root)
                if default_usd and not any(it['path'] == os.path.abspath(default_usd) for it in items):
                    items.insert(0, {'label': os.path.basename(default_usd), 'path': os.path.abspath(default_usd)})
                return self._send(200, json.dumps(items).encode('utf-8'), 'application/json')
            if u.path == '/api/urdf':
                desc = live.robot_description() if live is not None else None
                if not desc:
                    return self._send(404, b'{"error": "sin robot_description"}', 'application/json')
                from lite6_handeye import twin_model
                return self._send(200, twin_model.build_urdf(desc).encode('utf-8'), 'application/xml')
            if u.path.startswith('/pkg/'):
                from lite6_handeye import twin_model
                try:
                    full = twin_model.resolve_pkg_path(u.path)
                    with open(full, 'rb') as f:
                        body = f.read()
                except (ValueError, OSError, LookupError) as e:
                    return self._send(404, str(e).encode('utf-8'), 'text/plain')
                ext = os.path.splitext(full)[1].lower()
                return self._send(200, body, twin_model.CONTENT_TYPES.get(ext, 'application/octet-stream'))
            if u.path.startswith('/api/scan/'):
                name = os.path.basename(u.path)
                fp = os.path.join(SCAN_DIR, name)
                if not (name.startswith(('vista_', 'cubo_')) and name.endswith('.jpg') and os.path.isfile(fp)):
                    return self._send(404, b'no existe', 'text/plain')
                with open(fp, 'rb') as f:
                    return self._send(200, f.read(), 'image/jpeg')
            if u.path == '/api/live':
                if live is None:
                    return self._send(404, b'{"error": "servidor sin --live"}', 'application/json')
                return self._send(200, json.dumps(live.snapshot()).encode('utf-8'), 'application/json')
            if u.path == '/api/simulate':
                q = parse_qs(u.query)
                usd = (q.get('usd') or [default_usd or ''])[0]
                try:
                    ox = float((q.get('ox') or ['0.30'])[0])
                    oy = float((q.get('oy') or ['-0.10'])[0])
                    oyaw = float((q.get('oyaw') or ['0.0'])[0])
                    res = assembly_sim.simulate_assembly(usd, origin_xy=(ox, oy), origin_yaw_deg=oyaw)
                    return self._send(200, json.dumps(res).encode('utf-8'), 'application/json')
                except Exception as e:  # noqa: BLE001
                    return self._send(400, json.dumps({'error': str(e)}).encode('utf-8'), 'application/json')
            return self._send(404, b'not found', 'text/plain')

    return Handler


def main():
    _ensure_pxr()
    ap = argparse.ArgumentParser(description='Interfaz web 3D de simulación de ensambles USD en el Lite 6.')
    ap.add_argument('--usd', default=None, help='Archivo .usda inicial (opcional)')
    ap.add_argument('--host', default='127.0.0.1', help='Host HTTP (defecto 127.0.0.1)')
    ap.add_argument('--port', type=int, default=8085, help='Puerto HTTP (defecto 8085)')
    ap.add_argument('--live', action='store_true',
                    help='Gemelo digital: sincroniza con el robot real vía ROS 2 (joint_states + ejecutor)')
    ap.add_argument('--sim', action='store_true', help='El robot de --live es una simulación: lo dice en la página')
    ap.add_argument('--js-topic', default='/ufactory/joint_states')
    ap.add_argument('--twin-topic', default='/assembly_executor/twin')
    ap.add_argument('--data-dir', default='/home/ubuntu/.ros/lite6_handeye/',
                    help='Carpeta con lite6_zed_calib.yaml (cubos en vivo desde la cámara)')
    ap.add_argument('--image-topic', default='/camera/color/image_raw')
    ap.add_argument('--info-topic', default='/camera/color/camera_info')
    args = ap.parse_args()
    ap_data = args.data_dir
    live = LiveBridge(args.js_topic, args.twin_topic, ap_data, args.image_topic, args.info_topic) if args.live else None

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(repo_root, args.usd, live, args.sim))
    print(f'Simulador 3D de ensamble listo en: http://{args.host}:{args.port}' + (' (gemelo digital EN VIVO)' if live else ''))
    import signal
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        os._exit(0)   # los hilos de rclpy no deben dejar el proceso vivo con el puerto tomado


if __name__ == '__main__':
    main()
