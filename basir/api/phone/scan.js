// The room scan (docs/57): walk the room once; the laptop rebuilds it into a clean 3D room and finds the things in it.
//
// Settings → Scan the room → Start scanning: the camera starts if it is not running yet, the laptop records the walk
// ({"type": "scan", "on": true}) and Settings closes, leaving the camera and a Done button. Done, or Stop
// ({"type": "scan", "on": false}), ends the recording; the laptop answers {"type": "scan", "state": "building",
// "minutes"} and takes the GPU for the build, so the stream ends and the page shows the build's progress
// (phone.js building(): GET /build). A scan too short to build says so ({"state": "too_short"}).

const $ = (id) => document.getElementById(id);
const t = (key) => (window.BasirI18n ? window.BasirI18n.t(key) : key);
const stream = () => window.BasirStream;
const vibrate = (pattern) => { try { navigator.vibrate?.(pattern); } catch (e) { /* not supported */ } };
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const CAMERA_WAIT_MS = 15000, REPLY_WAIT_MS = 5000;

let scanning = false, starting = false, replyTimer = null;

// ---- where to point next (docs/57): {"type": "scan_hint", key, turn_deg (+ right), covered, ready, sectors, yaw,
// floor} from the laptop once a second when it changes; shown on a card, the arrow turned by turn_deg, said aloud
// when the advice changes (at most every SAY_EVERY_MS) ----
const SAY_EVERY_MS = 4000, SVG = "http://www.w3.org/2000/svg";
let lastSaid = "", saidAt = 0;
const SLICE = (() => {  // a 30-degree slice of a ring centred on "up", turned into place per sector
  const a0 = -15 * Math.PI / 180, a1 = 15 * Math.PI / 180, r0 = 26, r1 = 46;
  const p = (r, a) => `${(r * Math.sin(a)).toFixed(2)},${(-r * Math.cos(a)).toFixed(2)}`;
  return `M${p(r0, a0)} L${p(r1, a0)} A${r1},${r1} 0 0 1 ${p(r1, a1)} L${p(r0, a1)} A${r0},${r0} 0 0 0 ${p(r0, a0)} Z`;
})();
function drawRing(m) {
  const g = $("scan-sectors");
  if (!g.childElementCount) for (let i = 0; i < 12; i++) { const s = document.createElementNS(SVG, "path"); s.setAttribute("d", SLICE); g.appendChild(s); }
  // sector i spans 30i..30i+30 degrees counter-clockwise from the first heading; the ring is drawn with the way the
  // camera looks now at the top, so a slice to the left of the top is to the user's left
  const yaw = Number(m.yaw) || 0;
  [...g.children].forEach((s, i) => {
    s.classList.toggle("seen", !!(m.sectors || [])[i]);
    s.setAttribute("transform", `rotate(${(yaw - (i * 30 + 15)).toFixed(1)})`);
  });
  $("scan-floor").classList.toggle("seen", !!m.floor);
  const arrow = $("scan-arrow");
  arrow.classList.toggle("none", m.turn_deg == null);
  if (m.turn_deg != null) arrow.style.transform = `rotate(${Math.max(-180, Math.min(180, m.turn_deg))}deg)`;
}
function hintText(m) {
  if (m.key === "turn") return t(m.turn_deg > 0 ? "scan-hint-turn-right" : "scan-hint-turn-left");
  const key = `scan-hint-${m.key}`, text = t(key);
  return text === key ? m.say : text;
}
function onHint(m) {
  if (!scanning) return;
  $("scan-hint").hidden = false;
  drawRing(m);
  const text = hintText(m);
  $("scan-hint-text").textContent = text;
  $("scan-covered").textContent = `${Math.round((m.covered || 0) * 100)} % ${t("scan-covered")}`;
  $("scan-done").classList.toggle("ready", !!m.ready);
  if (text !== lastSaid && Date.now() - saidAt >= SAY_EVERY_MS && window.BasirWarn?.say) {
    lastSaid = text; saidAt = Date.now();
    window.BasirWarn.say(text);
    if (m.key === "slow" || m.key === "lost") vibrate([120, 60, 120]);
  }
}
function hideHint() { $("scan-hint").hidden = true; $("scan-done").classList.remove("ready"); lastSaid = ""; }

function status(text) { $("scan-status").textContent = text || ""; }
function show() {
  $("scan-start").disabled = scanning || starting;
  $("scan-done").hidden = !scanning;
  if (!scanning) hideHint();
}

async function streamReady() {  // the camera streaming and the laptop's socket open
  for (let waited = 0; waited < CAMERA_WAIT_MS; waited += 250) {
    if (stream().streaming() && stream().connected()) return true;
    await sleep(250);
  }
  return false;
}

$("scan-start").addEventListener("click", async () => {
  if (!stream() || starting || scanning) return;
  if (stream().recording()) { status(t("scan-recording")); return; }
  starting = true; show();
  try {
    if (!stream().streaming()) {
      status(t("scan-camera"));
      stream().start();  // the colour camera, as Start camera does
    }
    if (!(await streamReady())) { status(t("scan-no-camera")); return; }
    status(t("scan-starting"));
    stream().send({ type: "scan", on: true });
    clearTimeout(replyTimer);
    replyTimer = setTimeout(() => { if (!scanning) status(t("scan-no-reply")); }, REPLY_WAIT_MS);
    vibrate(40);
  } finally { starting = false; show(); }
});
$("scan-done").addEventListener("click", () => {
  if (stream()?.send({ type: "scan", on: false })) { status(t("scan-saving")); vibrate([40, 40, 40]); }
});

window.addEventListener("basir-stream-message", (ev) => {
  const m = ev.detail;
  if (m.type === "scan_hint") return onHint(m);
  if (m.type !== "scan") return;
  clearTimeout(replyTimer);
  if (m.state === "scanning") {
    scanning = true; status(t("scan-walk"));
    $("close-settings").click();  // the camera and Done, not the Settings panel
  } else if (m.state === "building") {
    scanning = false;
    const text = `${t("scan-building")} ${m.minutes || 10} ${t("minutes")}.`;
    status(text);
    stream()?.building(text);
  } else {
    scanning = false;
    status(m.state === "too_short" ? t("scan-too-short") : (m.error || t("scan-too-short")));
    if (m.calibrate && window.BasirCalibration) { $("close-settings").click(); window.BasirCalibration.require(); }  // docs/57
  }
  show();
});
window.addEventListener("basir-stream", (ev) => { if (!ev.detail.on) { scanning = false; show(); } });
show();
