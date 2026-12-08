// 3D map tab: the live map of a phone over /ws/map (snapshot, then new voxels), a saved MLflow run, or a local .ply.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { PLYLoader } from "three/addons/loaders/PLYLoader.js";

const $ = (id) => document.getElementById(id);
const box = $("map"), hud = $("hud");
const params = new URLSearchParams(location.search);
const store = (k, v) => { try { v === undefined ? (v = localStorage.getItem(k)) : localStorage.setItem(k, v); } catch (e) {} return v; };

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(devicePixelRatio);
box.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0c0e10);
const camera = new THREE.PerspectiveCamera(55, 1, 0.01, 200);
camera.position.set(3, 3, 3);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.minDistance = 0.05;  // never let the orbit radius reach 0: the view would collapse and the map vanish
controls.maxDistance = 60;
controls.zoomToCursor = true;  // the wheel zooms towards the point under the mouse, not the phone
const grid = new THREE.GridHelper(10, 50, 0x2e3237, 0x1d2024);
scene.add(grid);
const world = new THREE.Group();  // map data in its own frame; rotated so its up axis is three.js +Y
scene.add(world);

// Points: preallocated buffers, grown by doubling; `count` drawn. Each point is a soft round disc about one and a
// half voxels wide (square sprites alias into noise at a distance).
let capacity = 0, count = 0, positions, colours, rgb;
let voxel = 0.02, serverUp = null;  // from the live map's meta: voxel size and the world's up axis
const geometry = new THREE.BufferGeometry();
function discTexture() {
  const c = document.createElement("canvas"); c.width = c.height = 64;
  const g = c.getContext("2d"), grad = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  grad.addColorStop(0, "rgba(255,255,255,1)"); grad.addColorStop(0.7, "rgba(255,255,255,1)"); grad.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = grad; g.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
}
const points = new THREE.Points(geometry, new THREE.PointsMaterial({ size: 0.03, vertexColors: true, map: discTexture(), alphaTest: 0.35 }));
points.frustumCulled = false;  // the bounding sphere is only computed when framing the view
world.add(points);
// three.js works in linear colour: the sRGB bytes from the camera are converted once through this table
const SRGB = Float32Array.from({ length: 256 }, (_, i) => { const c = i / 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; });
const trailGeometry = new THREE.BufferGeometry();
const trail = new THREE.Line(trailGeometry, new THREE.LineBasicMaterial({ color: 0xff4d4d }));
world.add(trail);
const cameraMarker = new THREE.Mesh(new THREE.ConeGeometry(0.05, 0.12, 4), new THREE.MeshBasicMaterial({ color: 0xffd23f, wireframe: true }));
cameraMarker.visible = false;
world.add(cameraMarker);
let trailPoints = [];

// Found objects (Ask answers): a sphere, a label drawn on a canvas, and a line from the phone. Fade after 5 min.
const MARKER_TTL_MS = 5 * 60 * 1000;
const markers = new THREE.Group();
world.add(markers);
function labelSprite(text) {
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  ctx.font = "bold 28px system-ui, sans-serif";
  canvas.width = Math.ceil(ctx.measureText(text).width) + 24; canvas.height = 44;
  ctx.font = "bold 28px system-ui, sans-serif";
  ctx.fillStyle = "rgba(12, 14, 16, 0.75)"; ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#ffb03b"; ctx.fillText(text, 12, 31);  // text is drawn as pixels: no HTML involved
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(canvas), depthTest: false }));
  sprite.scale.set(canvas.width / canvas.height * 0.12, 0.12, 1);
  return sprite;
}
function addMarker(m) {
  const at = new THREE.Vector3(...m.xyz);
  const item = new THREE.Group();
  item.userData.expires = (m.at ? m.at * 1000 : Date.now()) + MARKER_TTL_MS;
  const sphere = new THREE.Mesh(new THREE.SphereGeometry(0.06, 20, 14), new THREE.MeshBasicMaterial({ color: 0xffb03b }));
  sphere.position.copy(at);
  const label = labelSprite(`${m.label} · ${m.seen}`);
  label.position.copy(at); label.center.set(0.5, -0.6);  // just above the sphere
  item.add(sphere, label);
  if (cameraMarker.visible) {
    const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints([cameraMarker.position.clone(), at]),
      new THREE.LineDashedMaterial({ color: 0xffb03b, dashSize: 0.05, gapSize: 0.04 }));
    line.computeLineDistances(); item.add(line);
  }
  markers.add(item);
}
function clearMarkers() { while (markers.children.length) markers.remove(markers.children[0]); }
setInterval(() => { for (const item of [...markers.children]) if (Date.now() > item.userData.expires) markers.remove(item); }, 10000);

function reserve(n) {
  if (n <= capacity) return;
  const size = Math.max(n, capacity * 2, 1 << 18);
  const p = new Float32Array(size * 3), c = new Float32Array(size * 3), r = new Uint8Array(size * 3);
  if (positions) { p.set(positions.subarray(0, count * 3)); c.set(colours.subarray(0, count * 3)); r.set(rgb.subarray(0, count * 3)); }
  positions = p; colours = c; rgb = r; capacity = size;
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute("color", new THREE.BufferAttribute(colours, 3));
}

function clearCloud() { count = 0; geometry.setDrawRange(0, 0); }
function clearPoints() {
  clearMarkers();
  count = 0; trailPoints = []; geometry.setDrawRange(0, 0);
  trailGeometry.setFromPoints([]); cameraMarker.visible = false; updateStats();
}

// The map's up axis in its own coordinates: the server's (auto), or forced z / y for saved clouds.
function upAxis() {
  const v = $("up").value;
  if (v === "auto" && serverUp) return new THREE.Vector3(...serverUp).normalize();
  return v === "y" ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(0, 0, 1);
}
const hsl = new THREE.Color();
function writeColour(i, up, rgbMode) {  // called per point: everything it needs is passed in, nothing read from the page
  const o = i * 3;
  if (rgbMode) {
    colours[o] = SRGB[rgb[o]]; colours[o + 1] = SRGB[rgb[o + 1]]; colours[o + 2] = SRGB[rgb[o + 2]];
    return;
  }
  const h = positions[o] * up.x + positions[o + 1] * up.y + positions[o + 2] * up.z;
  hsl.setHSL(0.7 - 0.7 * THREE.MathUtils.clamp((h + 0.2) / 2.4, 0, 1), 0.9, 0.55);
  colours[o] = hsl.r; colours[o + 1] = hsl.g; colours[o + 2] = hsl.b;
}

function append(xyz, cols) {
  const n = xyz.length / 3;
  const grown = count + n > capacity;
  reserve(count + n);
  positions.set(xyz, count * 3);
  rgb.set(cols, count * 3);
  const up = upAxis(), rgbMode = $("cmode").value === "rgb";
  for (let i = count; i < count + n; i++) writeColour(i, up, rgbMode);
  const first = count === 0;
  for (const name of ["position", "color"]) {  // upload only the new points (all after the buffers grew)
    const attr = geometry.attributes[name];
    if (!grown && attr.addUpdateRange) { attr.clearUpdateRanges(); attr.addUpdateRange(count * 3, n * 3); }
    attr.needsUpdate = true;
  }
  count += n;
  geometry.setDrawRange(0, count);
  if (first) frame();
  updateStats();
}

function recolour() {
  const up = upAxis(), rgbMode = $("cmode").value === "rgb";
  for (let i = 0; i < count; i++) writeColour(i, up, rgbMode);
  const attr = geometry.attributes.color;
  if (attr) { attr.clearUpdateRanges?.(); attr.needsUpdate = true; }
}
function setPointSize() { points.material.size = voxel * 0.4 * +$("psize").value; }  // slider 4: 1.6 voxels

function unpack(buffer) {  // "P" | u32 n | float32 xyz * n | uint8 rgb * n
  const view = new DataView(buffer);
  const n = view.getUint32(1, true);
  const xyz = new Float32Array(buffer.slice(5, 5 + n * 12));
  return [xyz, new Uint8Array(buffer, 5 + n * 12, n * 3)];
}

function frame() {
  geometry.computeBoundingSphere();
  const sphere = geometry.boundingSphere;
  if (!sphere) return;
  const centre = sphere.center.clone().applyMatrix4(world.matrixWorld);
  controls.target.copy(centre);
  camera.position.copy(centre).add(new THREE.Vector3(1, 0.9, 1).multiplyScalar(Math.max(sphere.radius, 0.5) * 1.6));
}

function setTrail(list) {
  trailPoints = list.map(([x, y, z]) => new THREE.Vector3(x, y, z));
  trailGeometry.setFromPoints(trailPoints);
  const last = trailPoints[trailPoints.length - 1];
  cameraMarker.visible = !!last;
  if (last) cameraMarker.position.copy(last);
}

function updateStats(s = {}) {
  $("s-points").textContent = count.toLocaleString();
  if (s.keyframes !== undefined) $("s-keyframes").textContent = s.keyframes;
  if (s.fuse_ms !== undefined) $("s-fuse").textContent = `${s.fuse_ms} ms`;
}

// Put the grid on the floor: the 2nd percentile of the points' heights (sampled), so it no longer cuts the furniture.
function placeFloor() {
  if (count < 200) { grid.position.y = 0; return; }
  const up = upAxis(), step = Math.max(1, Math.floor(count / 4000)), h = [];
  for (let i = 0; i < count; i += step) h.push(positions[i * 3] * up.x + positions[i * 3 + 1] * up.y + positions[i * 3 + 2] * up.z);
  h.sort((a, b) => a - b);
  grid.position.y = h[Math.floor(h.length * 0.02)];
}
setInterval(placeFloor, 2000);

// Stand the map upright: turn the world so its up axis is three.js +Y (the grid is the floor plane).
function applyUp() {
  world.quaternion.setFromUnitVectors(upAxis(), new THREE.Vector3(0, 1, 0));
  world.updateMatrixWorld();
  placeFloor();
  store("basir-map-up-2", $("up").value);
}

// ---- sources -------------------------------------------------------------
let source = "live", socket = null, device = params.get("device") || "";

function closeSocket() { if (socket) { const s = socket; socket = null; s.close(); } }

// Messages are queued and handled in animation frames, a few milliseconds' worth at a time, so a burst of points
// never stalls the socket (a stalled viewer used to fall behind, get "resync" and start over, again and again).
let inbox = [], draining = false, replaceOnSnapshot = false;
function heightMode() { return $("cmode").value !== "rgb"; }
function handle(data) {
  if (typeof data !== "string") {
    if (replaceOnSnapshot) { replaceOnSnapshot = false; clearCloud(); }  // a resync: swap only once new points arrive
    return append(...unpack(data));
  }
  const m = JSON.parse(data);
  if (m.type === "meta") {
    if (m.voxel_m) { voxel = m.voxel_m; setPointSize(); }
    if (m.up) { serverUp = m.up; applyUp(); if (heightMode()) recolour(); }
    if (replaceOnSnapshot && !m.voxels_shown) { replaceOnSnapshot = false; clearCloud(); }
    setTrail(m.trail); updateStats(m); clearMarkers(); (m.markers || []).forEach(addMarker);
  }
  if (m.type === "up") { serverUp = m.up; applyUp(); if (heightMode()) recolour(); }
  if (m.type === "marker") addMarker(m);
  if (m.type === "stats") {
    trailPoints.push(new THREE.Vector3(...m.camera)); setTrail(trailPoints.map((v) => [v.x, v.y, v.z]));
    if ($("follow").checked) followTarget.copy(cameraMarker.getWorldPosition(new THREE.Vector3()));
    updateStats(m);
  }
  if (m.type === "reset") clearPoints();
  if (m.type === "resync") openLive(true);
}
function drain() {
  draining = false;
  const until = performance.now() + 8;
  while (inbox.length && performance.now() < until) handle(inbox.shift());
  hud.textContent = `● live · ${device} · ${count.toLocaleString()} points`;
  if (inbox.length) { draining = true; requestAnimationFrame(drain); }
}

function openLive(keep = false) {
  closeSocket(); inbox = [];
  if (keep) replaceOnSnapshot = true; else { replaceOnSnapshot = false; clearPoints(); }
  if (!device) { hud.textContent = "Waiting for a phone with depth and pose…"; return; }
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/map/${encodeURIComponent(device)}`);
  ws.binaryType = "arraybuffer";
  ws.onmessage = (e) => {
    if (socket !== ws) return;
    inbox.push(e.data);
    if (!draining) { draining = true; requestAnimationFrame(drain); }
  };
  ws.onopen = () => { hud.textContent = `● live · ${device} · waiting for keyframes`; };
  ws.onclose = () => { if (socket === ws) setTimeout(() => source === "live" && socket === ws && openLive(), 2000); };
  socket = ws;
}

async function openRun(runId) {
  closeSocket(); clearPoints(); serverUp = null; applyUp();  // saved clouds: auto falls back to z
  if (!runId) return;
  hud.textContent = "Loading saved run…";
  const response = await fetch(`/api/map/runs/${encodeURIComponent(runId)}/cloud`);
  if (!response.ok) { hud.textContent = `Could not load the run (${response.status})`; return; }
  append(...unpack(await response.arrayBuffer()));
  hud.textContent = `saved run · ${$("run").selectedOptions[0].textContent} · ${count.toLocaleString()} points`;
}

function openFile(file) {
  closeSocket(); clearPoints(); serverUp = null; applyUp();
  const reader = new FileReader();
  reader.onload = () => {
    const g = new PLYLoader().parse(reader.result);
    const xyz = g.attributes.position.array;
    const n = xyz.length / 3, cols = new Uint8Array(n * 3);
    if (g.attributes.color) for (let i = 0; i < n * 3; i++) cols[i] = g.attributes.color.array[i] * 255;
    else cols.fill(200);
    append(new Float32Array(xyz), cols);
    hud.textContent = `file · ${file.name} · ${count.toLocaleString()} points`;
  };
  reader.readAsArrayBuffer(file);
}

// Fill a <select> from server data without HTML parsing (device and run names are untrusted).
function fillSelect(select, items, empty) {
  const list = items.length ? items : [{ value: "", label: empty }];
  select.replaceChildren(...list.map((it) => {
    const o = document.createElement("option");
    o.value = it.value; o.textContent = it.label; o.selected = !!it.selected;
    return o;
  }));
}

async function refreshDevices() {
  try {
    const live = await (await fetch("/api/live")).json();
    const names = [...new Set([...live.devices.map((d) => d.device), ...(await (await fetch("/api/map/sessions")).json()).map((s) => s.device)])];
    if (!device && names.length) { device = names[0]; if (source === "live") openLive(); }
    const options = names.includes(device) || !device ? names : [device, ...names];
    fillSelect($("device"), options.map((n) => ({ value: n, label: n, selected: n === device })), "–");
  } catch (e) { /* server restarting */ }
}

async function refreshRuns() {
  const runs = await (await fetch("/api/map/runs")).json();
  fillSelect($("run"), [{ value: "", label: "–" }, ...runs.map((r) =>
    ({ value: String(r.run_id), label: `${r.name}${r.points ? ` · ${Math.round(r.points).toLocaleString()} pts` : ""}` }))], "–");
}

function setSource(next) {
  source = next;
  document.querySelectorAll("#source button").forEach((b) => b.classList.toggle("on", b.dataset.source === next));
  $("reset").disabled = $("save").disabled = next !== "live";
  if (next === "live") openLive();
  if (next === "run") { closeSocket(); clearPoints(); hud.textContent = "Pick a saved run on the right."; refreshRuns(); }
  if (next === "file") $("file").click();
}

document.querySelectorAll("#source button").forEach((b) => b.addEventListener("click", () => setSource(b.dataset.source)));
$("file").addEventListener("change", (e) => e.target.files[0] && openFile(e.target.files[0]));
$("device").addEventListener("change", () => { device = $("device").value; setSource("live"); });
$("run").addEventListener("change", () => { source = "run"; document.querySelectorAll("#source button").forEach((b) => b.classList.toggle("on", b.dataset.source === "run")); openRun($("run").value); });
$("reset").addEventListener("click", () => device && fetch(`/api/map/${encodeURIComponent(device)}/reset`, { method: "POST" }));
$("save").addEventListener("click", async () => {
  if (!device) return;
  $("save").disabled = true; $("saved").textContent = "Saving…";
  const r = await fetch(`/api/map/${encodeURIComponent(device)}/save`, { method: "POST" });
  const body = await r.json();
  $("saved").textContent = r.ok ? `Saved ${body.voxels.toLocaleString()} points to ${body.ply}${body.run_id ? ` (MLflow run ${body.run_id.slice(0, 8)})` : ""}` : body.detail;
  $("save").disabled = false;
});
$("psize").addEventListener("input", setPointSize);
$("cmode").addEventListener("change", recolour);
$("up").addEventListener("change", () => { applyUp(); recolour(); });
$("trail").addEventListener("change", () => { trail.visible = cameraMarker.visible = $("trail").checked; });

function resize() { const w = box.clientWidth, h = box.clientHeight; renderer.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix(); }
new ResizeObserver(resize).observe(box);
$("up").value = store("basir-map-up-2") || "auto";
applyUp();
setPointSize();
// Follow camera: ease the view's target towards the phone; any orbit, pan or zoom by the user turns it off.
const followTarget = new THREE.Vector3();
controls.addEventListener("start", () => { if ($("follow").checked) $("follow").checked = false; });
$("follow").addEventListener("change", () => { if ($("follow").checked && cameraMarker.visible) followTarget.copy(cameraMarker.getWorldPosition(new THREE.Vector3())); });
$("frame-all").addEventListener("click", frame);
renderer.setAnimationLoop(() => {
  if ($("follow").checked && cameraMarker.visible) controls.target.lerp(followTarget, 0.05);
  controls.update(); renderer.render(scene, camera);
});
refreshDevices();
setInterval(refreshDevices, 4000);
setSource("live");
