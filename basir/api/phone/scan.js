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

// ---- no guidance while scanning (docs/57): nothing is said, no arrows. The laptop sends {"type": "scan_progress",
// covered, ready} when it changes; the phone shows how much is covered, silently, and lights Done near full cover.
// (The laptop still works out where to point next for a robot: GET /api/scan/{device}/hint.) ----
function onProgress(m) {
  if (!scanning) return;
  const pill = $("scan-covered");
  pill.hidden = false;
  pill.textContent = `${Math.round((m.covered || 0) * 100)} % ${t("scan-covered")}`;
  $("scan-done").classList.toggle("ready", !!m.ready);
}
function hideProgress() { $("scan-covered").hidden = true; $("scan-done").classList.remove("ready"); }
window.BasirScanning = () => scanning;  // phone.js holds its spoken warnings while a scan runs

function status(text) { $("scan-status").textContent = text || ""; }
function show() {
  $("scan-start").disabled = scanning || starting;
  $("scan-done").hidden = !scanning;
  if (!scanning) hideProgress();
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
  if (m.type === "scan_progress") return onProgress(m);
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
