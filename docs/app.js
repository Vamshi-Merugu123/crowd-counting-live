/* The page: video sources, drawing, history and the warning. The models are in worker.js. */
const $ = id => document.getElementById(id);
const video = $("video"), overlay = $("overlay"), stage = $("stage");
const RANGE = 0.351;            // 80% of validation photos were within this share of the estimate
const TRAINED = [33, 3139];     // smallest and largest crowds used in training
const TOTAL_MB = 34, MAX_SIDE = 1280, KEEP = 5;

const SWITCH_AT = 20;           // below this, people are detected one by one (chosen on Part B training photos)
const CROWD_GAP = 3000;         // in a small group, the slower crowd model only looks every 3 seconds

let running = false, session = 0, stream = null, photo = null, objectUrl = null;
let recent = [], history = [], last = null, mode = null;

const say = text => { $("status").textContent = text; };
const models = { crowd: start("crowd"), people: start("people") };
const isReady = () => models.crowd.ready && models.people.ready;

function start(role) {
  const worker = new Worker("worker.js"), model = { worker, ready: false, busy: false, bytes: 0, finished: 0 };
  worker.onerror = () => say("The models could not start. Please use a recent version of Chrome, Edge, Firefox or Safari.");
  worker.onmessage = ({ data }) => {
    if (data.type === "progress") {
      model.bytes = data.bytes;
      say(`Loading the models: ${((models.crowd.bytes + models.people.bytes) / 1e6).toFixed(0)} of ${TOTAL_MB} MB (only slow the first time)`);
    }
    if (data.type === "ready") { model.ready = true; if (isReady()) { say(running ? "Counting…" : "Ready. Choose a camera, a file or the sample."); next(); } }
    if (data.type === "error") { model.busy = false; stop(); say(`Something went wrong: ${data.message}`); }
    if (data.type === "result") {
      model.busy = false; model.finished = performance.now();
      if (data.id === session && running) receive(role, data);
      next();
    }
  };
  worker.postMessage({ type: "load", role });
  return model;
}

/* The crowd model decides which of the two counts is shown. */
function receive(role, data) {
  if (role === "crowd") {
    mode = data.count >= SWITCH_AT ? "crowd" : "people";
    if (mode === "crowd") show({ mode, ...data });
  } else if (mode === "people") show({ mode, ...data });
}

/* ---- counting loop: each model takes a new frame only when it has finished the last one ---- */
function next() {
  if (!running || !isReady()) return;
  const source = photo || video, w = photo ? photo.width : video.videoWidth;
  if (!w || (!photo && video.readyState < 2)) { setTimeout(next, 100); return; }
  if (!photo && (video.paused || video.ended) && last) return;     // resumes on the "play" event
  const wait = mode === "people" ? CROWD_GAP - (performance.now() - models.crowd.finished) : 0;
  if (photo ? mode === null : wait <= 0) send("crowd", source);
  if (mode === "people") send("people", source);
}
async function send(role, source) {
  const model = models[role];
  if (model.busy) return;
  model.busy = true;
  const id = session, w = photo ? photo.width : video.videoWidth, h = photo ? photo.height : video.videoHeight, scale = Math.min(1, MAX_SIDE / Math.max(w, h));
  try {
    const bitmap = await createImageBitmap(source, { resizeWidth: Math.round(w * scale), resizeHeight: Math.round(h * scale), resizeQuality: "high" });
    model.worker.postMessage({ type: "frame", id, bitmap }, [bitmap]);
  } catch { model.busy = false; setTimeout(next, 200); }
}

function show(result) {
  if (last && result.mode !== last.mode) recent = [];
  recent.push(result.count);
  if (recent.length > KEEP) recent.shift();
  const sorted = [...recent].sort((a, b) => a - b), count = Math.round(sorted[sorted.length >> 1]);   // median: one odd frame cannot move it
  const crowd = result.mode === "crowd";
  const low = crowd ? Math.round(count * (1 - RANGE)) : count, high = crowd ? Math.round(count * (1 + RANGE)) : count;
  if (last && last.bitmap) last.bitmap.close();
  last = result;
  $("count").textContent = count.toLocaleString();
  $("range").textContent = crowd ? `Likely between ${low.toLocaleString()} and ${high.toLocaleString()}` : count === 1 ? "1 person found" : `${count} people found`;
  let method = crowd ? "Large group: estimated from crowd density" : "Small group: each person is detected";
  if (crowd && (count < TRAINED[0] || count > TRAINED[1])) method += ". Outside the crowd sizes used in training, so less reliable";
  $("method").textContent = method;
  if (photo || !video.paused) say(photo ? "Done." : `Counting. Last reading took ${(result.ms / 1000).toFixed(1)} s.`);
  warn(high, crowd);
  draw();
  if (photo) { running = false; return; }
  history.push({ at: Date.now(), count, low, high, mode: crowd ? "crowd" : "people" });
  if (history.length > 20000) history.shift();
  $("history").hidden = false;
  $("peak").textContent = `Highest: ${history.reduce((m, r) => Math.max(m, r.count), 0).toLocaleString()}`;
  chart();
}

function warn(high, crowd) {
  const limit = Number($("limit").value), over = limit > 0 && high >= limit;
  $("alert").hidden = !over;
  if (over) $("alert").textContent = crowd
    ? `Limit of ${limit.toLocaleString()} may be reached: there could be up to ${high.toLocaleString()} people. Check the area.`
    : `Limit of ${limit.toLocaleString()} reached: ${high} people found. Check the area.`;
}

/* ---- drawing ---- */
const STOPS = [[40, 11, 84], [159, 42, 99], [229, 92, 48], [251, 180, 26], [252, 255, 164]];
function draw() {
  const w = photo ? photo.width : video.videoWidth, h = photo ? photo.height : video.videoHeight;
  if (!w) return;
  const scale = Math.min(1, MAX_SIDE / Math.max(w, h));
  const W = overlay.width = Math.round(w * scale), H = overlay.height = Math.round(h * scale), c = overlay.getContext("2d");
  if (photo) c.drawImage(photo, 0, 0, W, H);
  if (!last || !$("marks").checked) return;
  if (last.mode === "people") {
    if (!photo) c.drawImage(last.bitmap, 0, 0, W, H);      // people move, so show the frame that was counted
    c.lineWidth = Math.max(2, W / 300);
    for (const b of last.boxes) { c.strokeStyle = "#280b54"; c.strokeRect(b.x * W - 1, b.y * H - 1, b.w * W + 2, b.h * H + 2); c.strokeStyle = "#fbb41a"; c.strokeRect(b.x * W, b.y * H, b.w * W, b.h * H); }
    return;
  }
  const n = 64, small = new OffscreenCanvas(n, n), pixels = new ImageData(n, n), peak = last.map.reduce((a, b) => Math.max(a, b), 0);
  last.map.forEach((v, i) => {
    const level = v / peak, pos = level * 4, k = Math.min(3, Math.floor(pos)), f = pos - k;
    for (let j = 0; j < 3; j++) pixels.data[i * 4 + j] = STOPS[k][j] * (1 - f) + STOPS[k + 1][j] * f;
    pixels.data[i * 4 + 3] = Math.min(0.75, level * 2.5) * 255;
  });
  small.getContext("2d").putImageData(pixels, 0, 0);
  c.drawImage(small, 0, 0, W, H);
}

function chart() {
  const el = $("chart"), ratio = devicePixelRatio || 1, W = el.clientWidth, H = el.clientHeight, c = el.getContext("2d");
  el.width = W * ratio; el.height = H * ratio; c.scale(ratio, ratio);
  const now = history[history.length - 1].at, from = Math.max(history[0].at, now - 300000), span = Math.max(now - from, 10000);
  const points = history.filter(r => r.at >= from), limit = Number($("limit").value) || 0;
  const top = niceTop(Math.max(...points.map(r => r.count), limit, 4)), left = 44, base = H - 24;
  const x = t => left + (t - from) / span * (W - left - 8), y = v => base - v / top * (base - 10);
  c.font = "13px system-ui, sans-serif"; c.fillStyle = "#4d5366"; c.lineWidth = 1; c.textAlign = "right"; c.textBaseline = "middle";
  for (const v of [0, top / 2, top]) { c.strokeStyle = "#e2e4ea"; c.beginPath(); c.moveTo(left, y(v)); c.lineTo(W - 8, y(v)); c.stroke(); c.fillText(v.toLocaleString(), left - 8, y(v)); }
  c.textBaseline = "alphabetic"; c.fillText("now", W - 8, H - 6); c.textAlign = "left"; c.fillText(`${Math.round((now - from) / 1000)} s ago`, left, H - 6);
  if (limit) { c.strokeStyle = "#b3261e"; c.setLineDash([5, 4]); c.beginPath(); c.moveTo(left, y(limit)); c.lineTo(W - 8, y(limit)); c.stroke(); c.setLineDash([]); c.fillStyle = "#7a1a14"; c.fillText("limit", left + 4, y(limit) - 5); }
  c.strokeStyle = "#9f2a63"; c.lineWidth = 2; c.lineJoin = "round"; c.beginPath();
  points.forEach((r, i) => i ? c.lineTo(x(r.at), y(r.count)) : c.moveTo(x(r.at), y(r.count))); c.stroke();
}
function niceTop(v) { const p = 10 ** Math.floor(Math.log10(v)); return [1, 2, 4, 6, 8, 10].map(k => k * p).find(t => t >= v); }

/* ---- sources ---- */
function stop() {
  running = false; session++;
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = null; photo = null; last = null;
  video.pause(); video.srcObject = null; video.removeAttribute("src"); video.load();
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = null;
  overlay.width = overlay.width;
  $("stop").hidden = true; $("pause").hidden = true; $("pick").hidden = true; $("alert").hidden = true; $("empty").hidden = false; stage.classList.remove("on");
}
function begin() {
  running = true; recent = []; history = []; last = null; mode = null;
  $("history").hidden = true; $("count").textContent = "–"; $("range").textContent = "Counting…"; $("method").textContent = "";
  $("stop").hidden = false; $("empty").hidden = true; stage.classList.add("on"); stage.classList.toggle("photo", !!photo);
  if (isReady()) say("Counting…");
  next();
}
async function startCamera(deviceId) {
  if (!navigator.mediaDevices) { say("The camera only works on a secure (https) page or on localhost."); return; }
  stop();
  const mine = session;
  say("Waiting for permission to use the camera…");
  try {
    const got = await navigator.mediaDevices.getUserMedia({ audio: false, video: { width: { ideal: 1280 }, height: { ideal: 720 }, ...(deviceId ? { deviceId: { exact: deviceId } } : { facingMode: "environment" }) } });
    if (mine !== session) { got.getTracks().forEach(t => t.stop()); return; }
    stream = got;
  } catch (error) {
    say({ NotAllowedError: "Camera permission was refused. Allow the camera in your browser's address bar, then try again.", NotFoundError: "No camera was found on this device.", NotReadableError: "The camera is being used by another app. Close that app, then try again." }[error.name] || `The camera could not start: ${error.message}`);
    return;
  }
  video.srcObject = stream;
  await video.play();
  begin();
  const cameras = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === "videoinput"), using = stream.getVideoTracks()[0].getSettings().deviceId;
  $("devices").replaceChildren(...cameras.map((d, i) => new Option(d.label || `Camera ${i + 1}`, d.deviceId, false, d.deviceId === using)));
  $("pick").hidden = cameras.length < 2;
}
async function startVideo(url) {
  video.src = url; video.loop = true; $("pause").hidden = false;
  try { await video.play(); begin(); } catch (error) {
    if (error.name === "AbortError") return;
    stop(); say("This video cannot be played in the browser. MP4 (H.264) and WebM work best.");
  }
}
$("camera").onclick = () => startCamera();
$("devices").onchange = e => startCamera(e.target.value);
$("sample").onclick = () => { stop(); startVideo("sample/campus.mp4"); };
$("stop").onclick = () => { stop(); say("Stopped."); };
$("file").onchange = async e => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  stop();
  if (file.type.startsWith("image/")) {
    try { photo = await createImageBitmap(file); begin(); } catch { say("This file is not a readable photo. Please choose a JPEG or PNG."); }
  } else { objectUrl = URL.createObjectURL(file); startVideo(objectUrl); }
};
$("pause").onclick = () => { if (video.paused) video.play(); else { video.pause(); say("Paused."); } };
video.onplay = () => { $("pause").textContent = "Pause"; next(); };
video.onpause = () => { $("pause").textContent = "Play"; };
$("marks").onchange = draw;
$("limit").oninput = () => { if (history.length) { const r = history[history.length - 1]; warn(r.high, r.mode === "crowd"); chart(); } };
window.onresize = () => { if (history.length) chart(); };
$("save").onclick = () => {
  const rows = history.map(r => [new Date(r.at).toISOString(), r.count, r.low, r.high, r.mode].join(","));
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob(["time,people,low,high,method\n" + rows.join("\n")], { type: "text/csv" }));
  link.download = "crowd_readings.csv"; link.click(); URL.revokeObjectURL(link.href);
};
