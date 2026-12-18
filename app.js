import { ear, mar, pitchFromMatrix, fraction, fuse, clamp, LEFT_EYE, RIGHT_EYE } from "./metrics.js";

const CDN = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
const MODEL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const WEIGHTS = { eye: 0.40, yawn: 0.35, head: 0.25 }; // same split as src/config.py
const EAR_CLOSED = 0.2, PERCLOS_WIN = 10, EVENT_WIN = 60, NOD_DEG = 15;

const $ = (id) => document.getElementById(id);
const video = $("video"), overlay = $("overlay"), octx = overlay.getContext("2d");
const chart = $("chart"), cctx = chart.getContext("2d");
let landmarker, stream, running = false, lastVideoTime = -1, objUrl = null;

const S = reset();
function reset() {
  return { earBuf: [], yawns: [], nods: [], yawning: false, yawnStart: 0, dropped: false, dropStart: 0,
    baseline: null, baseSamples: [], score: 0, alert: false, overSince: 0, hist: [], frames: 0, fpsT: performance.now() };
}
let state = S;

/* ---------- model loading ---------- */
async function loadModel() {
  if (landmarker) return;
  $("loadmsg").textContent = "Loading face model (~4 MB)…";
  const { FilesetResolver, FaceLandmarker } = await import(`${CDN}/vision_bundle.mjs`);
  const fileset = await FilesetResolver.forVisionTasks(`${CDN}/wasm`);
  const make = (delegate) => FaceLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: MODEL, delegate },
    runningMode: "VIDEO", numFaces: 1, outputFacialTransformationMatrixes: true,
  });
  try { landmarker = await make("GPU"); } catch { landmarker = await make("CPU"); }
  $("loadmsg").textContent = "";
}

/* ---------- sources ---------- */
async function startCamera() {
  try {
    await loadModel();
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 960, height: 720, facingMode: "user" }, audio: false });
    video.srcObject = stream; video.loop = false;
    setMirror(true); await begin();
  } catch (e) {
    $("loadmsg").textContent = e.name === "NotAllowedError" ? "Camera permission was denied." : "Could not start: " + e.message;
  }
}
async function startFile(file) {
  try {
    await loadModel();
    if (objUrl) URL.revokeObjectURL(objUrl);
    objUrl = URL.createObjectURL(file);
    video.srcObject = null; video.src = objUrl; video.loop = true;
    setMirror(false); await begin();
  } catch (e) { $("loadmsg").textContent = "Could not start: " + e.message; }
}
const setMirror = (m) => { video.classList.toggle("mirror", m); overlay.classList.toggle("mirror", m); };

async function begin() {
  state = reset(); lastVideoTime = -1;
  await video.play();
  overlay.width = video.videoWidth || 640; overlay.height = video.videoHeight || 480;
  $("placeholder").hidden = true; $("stop").disabled = false; $("calib").disabled = false;
  running = true; requestAnimationFrame(loop);
}
function stop() {
  running = false;
  stream?.getTracks().forEach((t) => t.stop()); stream = null;
  video.pause(); video.srcObject = null; video.removeAttribute("src");
  octx.clearRect(0, 0, overlay.width, overlay.height);
  $("placeholder").hidden = false; $("stop").disabled = true; $("calib").disabled = true;
  setStatus("idle", "● Idle"); setAlert(false); beep(false);
}

/* ---------- main loop ---------- */
function loop() {
  if (!running) return;
  if (video.currentTime !== lastVideoTime && video.readyState >= 2) {
    lastVideoTime = video.currentTime;
    const t = performance.now() / 1000;
    const res = landmarker.detectForVideo(video, performance.now());
    const lm = res.faceLandmarks?.[0];
    if (lm) analyse(lm, res.facialTransformationMatrixes?.[0]?.data, t);
    else { octx.clearRect(0, 0, overlay.width, overlay.height); setStatus("warn", "● No face detected"); }
    if (++state.frames % 15 === 0) {
      const now = performance.now(); $("fps").textContent = (15000 / (now - state.fpsT)).toFixed(0) + " fps"; state.fpsT = now;
    }
  }
  requestAnimationFrame(loop);
}

function analyse(lm, matrix, t) {
  const s = state, sunglasses = $("sun").checked;
  const marT = +$("marT").value, th = +$("th").value;

  // --- raw metrics
  const e = (ear(lm, LEFT_EYE) + ear(lm, RIGHT_EYE)) / 2;
  const m = mar(lm);
  const pitch = matrix ? pitchFromMatrix(matrix) : 0;
  if (s.baseline == null) {            // auto-baseline from the first ~2 s
    s.baseSamples.push(pitch);
    if (s.baseSamples.length >= 40) s.baseline = s.baseSamples.reduce((a, b) => a + b) / s.baseSamples.length;
  }
  const dev = Math.abs(pitch - (s.baseline ?? pitch));

  // --- eye channel (PERCLOS)
  s.earBuf.push({ t, v: e }); while (s.earBuf.length && t - s.earBuf[0].t > PERCLOS_WIN) s.earBuf.shift();
  const perclos = fraction(s.earBuf, t, PERCLOS_WIN, (v) => v < EAR_CLOSED);

  // --- yawn events: MAR above threshold for >= 0.7 s
  if (m > marT) { if (!s.yawning) { s.yawning = true; s.yawnStart = t; } }
  else if (s.yawning) { if (t - s.yawnStart >= 0.7) s.yawns.push(t); s.yawning = false; }
  s.yawns = s.yawns.filter((x) => t - x <= EVENT_WIN);
  const yawnNow = s.yawning && t - s.yawnStart >= 0.7;

  // --- nod events: pitch deviation held >= 0.5 s
  if (dev > NOD_DEG) { if (!s.dropped) { s.dropped = true; s.dropStart = t; } }
  else if (s.dropped) { if (t - s.dropStart >= 0.5) s.nods.push(t); s.dropped = false; }
  s.nods = s.nods.filter((x) => t - x <= EVENT_WIN);
  const nodNow = s.dropped && t - s.dropStart >= 0.5;

  // --- per-channel scores (0..1) and fusion
  const scores = {
    eye: sunglasses ? null : clamp(perclos / 0.4),
    yawn: clamp(s.yawns.length / 3 + (yawnNow ? 0.5 : 0)),
    head: clamp(s.nods.length / 3 + (nodNow ? 0.5 : 0)),
  };
  const raw = fuse(scores, WEIGHTS);
  s.score += (raw - s.score) * 0.15; // smooth

  // --- alert with 1 s persistence + hysteresis
  if (s.score >= th) { s.overSince ||= t; if (t - s.overSince >= 1) s.alert = true; }
  else { s.overSince = 0; if (s.score < th * 0.8) s.alert = false; }

  render({ e, m, dev, perclos, scores, sunglasses, th, marT, lm, yawnNow, nodNow, closed: e < EAR_CLOSED });
}

/* ---------- rendering ---------- */
function render(r) {
  const s = state, pct = Math.round(s.score * 100);
  $("scoreV").textContent = pct;
  const arc = $("arc"); arc.style.strokeDashoffset = 100 - pct;
  const col = s.alert || s.score >= r.th ? "var(--bad)" : s.score >= r.th * 0.7 ? "var(--warn)" : "var(--ok)";
  arc.style.stroke = col;

  setChan("eye", r.scores.eye, r.sunglasses ? "Disabled (sunglasses)" : `${Math.round(r.perclos * 100)}% closed`, `EAR ${r.e.toFixed(2)}`, r.sunglasses);
  setChan("yawn", r.scores.yawn, `${s.yawns.length} in 60 s`, `MAR ${r.m.toFixed(2)}${r.yawnNow ? " · yawning" : ""}`);
  setChan("head", r.scores.head, `${s.nods.length} in 60 s`, s.baseline == null ? "Calibrating…" : `Pitch Δ ${r.dev.toFixed(0)}°${r.nodNow ? " · nodding" : ""}`);

  if (s.alert) setStatus("bad", "● DROWSY"); else if (s.score >= r.th * 0.7) setStatus("warn", "● Getting tired"); else setStatus("ok", "● Alert");
  setAlert(s.alert); beep(s.alert && $("sound").checked);

  s.hist.push(s.score); if (s.hist.length > 150) s.hist.shift();
  drawChart(r.th); drawOverlay(r, col);
}
function setChan(k, score, val, sub, off = false) {
  const el = $("ch-" + k); el.classList.toggle("off", off);
  el.querySelector(".meter i").style.width = Math.round((score ?? 0) * 100) + "%";
  $("v-" + k).textContent = val; $("s-" + k).textContent = sub;
}
function setStatus(cls, text) { const el = $("status"); el.className = "status " + cls; el.textContent = text; }
function setAlert(on) { $("alert").hidden = !on; document.querySelector(".video-wrap").classList.toggle("danger", on); }

function drawOverlay(r, col) {
  const w = overlay.width, h = overlay.height; octx.clearRect(0, 0, w, h);
  const dot = (idx, color, rad = 2.4) => { octx.fillStyle = color; for (const i of idx) { octx.beginPath(); octx.arc(r.lm[i].x * w, r.lm[i].y * h, rad, 0, 7); octx.fill(); } };
  const eyeCol = r.sunglasses ? "#ffffff55" : r.closed ? "#f43f5e" : "#22d3ee";
  dot([...LEFT_EYE, ...RIGHT_EYE], eyeCol);
  dot([78, 308, 13, 14, 81, 178, 311, 402, 61, 291], r.yawnNow || r.m > r.marT ? "#fbbf24" : "#7c5cff", 2.6);
  // face box
  let x0 = 1, y0 = 1, x1 = 0, y1 = 0; for (const p of r.lm) { x0 = Math.min(x0, p.x); y0 = Math.min(y0, p.y); x1 = Math.max(x1, p.x); y1 = Math.max(y1, p.y); }
  octx.strokeStyle = col.startsWith("var") ? getComputedStyle(document.documentElement).getPropertyValue(col.slice(4, -1)) : col;
  octx.lineWidth = 2.5; const c = 22, X = x0 * w, Y = y0 * h, W = (x1 - x0) * w, H = (y1 - y0) * h;
  octx.beginPath();
  [[X, Y, 1, 1], [X + W, Y, -1, 1], [X, Y + H, 1, -1], [X + W, Y + H, -1, -1]].forEach(([px, py, dx, dy]) => { octx.moveTo(px + dx * c, py); octx.lineTo(px, py); octx.lineTo(px, py + dy * c); });
  octx.stroke();
}
function drawChart(th) {
  const W = chart.width, H = chart.height, h = state.hist; cctx.clearRect(0, 0, W, H);
  cctx.strokeStyle = "#ffffff1a"; cctx.lineWidth = 1; cctx.beginPath(); const ty = H - th * H; cctx.setLineDash([5, 5]); cctx.moveTo(0, ty); cctx.lineTo(W, ty); cctx.stroke(); cctx.setLineDash([]);
  if (h.length < 2) return;
  const g = cctx.createLinearGradient(0, 0, W, 0); g.addColorStop(0, "#7c5cff"); g.addColorStop(1, "#22d3ee");
  cctx.beginPath(); h.forEach((v, i) => { const x = (i / 149) * W, y = H - v * (H - 6) - 3; i ? cctx.lineTo(x, y) : cctx.moveTo(x, y); });
  cctx.strokeStyle = g; cctx.lineWidth = 2.5; cctx.stroke();
  cctx.lineTo((h.length - 1) / 149 * W, H); cctx.lineTo(0, H); cctx.fillStyle = "#7c5cff22"; cctx.fill();
}

/* ---------- alarm ---------- */
let audio, osc, gain;
function beep(on) {
  if (on && !audio) {
    audio = new (window.AudioContext || window.webkitAudioContext)();
    osc = audio.createOscillator(); gain = audio.createGain(); osc.type = "square"; osc.frequency.value = 880; gain.gain.value = 0;
    osc.connect(gain).connect(audio.destination); osc.start();
  }
  if (!audio) return;
  gain.gain.setTargetAtTime(on ? (Math.floor(performance.now() / 350) % 2 ? 0.08 : 0) : 0, audio.currentTime, 0.01);
}

/* ---------- wiring ---------- */
$("start").onclick = startCamera;
$("file").onchange = (e) => e.target.files[0] && startFile(e.target.files[0]);
$("stop").onclick = stop;
$("calib").onclick = () => { state.baseline = null; state.baseSamples = []; };
$("th").oninput = (e) => ($("thV").textContent = (+e.target.value).toFixed(2));
$("marT").oninput = (e) => ($("marV").textContent = (+e.target.value).toFixed(2));
document.addEventListener("visibilitychange", () => document.hidden && beep(false));
