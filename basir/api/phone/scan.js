// The room scan (docs/57): walk the room once; the laptop rebuilds it into a clean 3D room and finds the things in it.
//
// Settings → Scan the room → Start scanning: the laptop records the walk ({"type": "scan", "on": true}); a Done
// button sits over the camera. Done ({"type": "scan", "on": false}) ends the recording; the laptop answers
// {"type": "scan", "state": "building", "minutes"} and takes the GPU for the rebuild, so the stream ends here and the
// page says when to come back. A scan too short to build says so ({"state": "too_short"}) and nothing is built.

const $ = (id) => document.getElementById(id);
const t = (key) => (window.BasirI18n ? window.BasirI18n.t(key) : key);
const stream = () => window.BasirStream;
const vibrate = (pattern) => { try { navigator.vibrate?.(pattern); } catch (e) { /* not supported */ } };

let scanning = false;

function status(text) { $("scan-status").textContent = text || ""; }
function show() {
  $("scan-start").disabled = scanning || !(stream() && stream().streaming());
  $("scan-done").hidden = !scanning;
}

$("scan-start").addEventListener("click", () => {
  if (!stream() || !stream().streaming()) { status(t("scan-stream-first")); return; }
  if (stream().recording()) { status(t("scan-recording")); return; }
  if (stream().send({ type: "scan", on: true })) { status(t("scan-starting")); vibrate(40); }
});
$("scan-done").addEventListener("click", () => {
  if (stream()?.send({ type: "scan", on: false })) { status(t("scan-saving")); vibrate([40, 40, 40]); }
});

window.addEventListener("basir-stream-message", (ev) => {
  const m = ev.detail;
  if (m.type !== "scan") return;
  if (m.state === "scanning") { scanning = true; status(t("scan-walk")); }
  else if (m.state === "building") {
    scanning = false;
    status(`${t("scan-building")} ${m.minutes || 10} ${t("minutes")}.`);
    stream()?.end(`${t("scan-building")} ${m.minutes || 10} ${t("minutes")}. ${t("scan-come-back")}`);
  } else { scanning = false; status(m.error || t("scan-too-short")); }
  show();
});
window.addEventListener("basir-ask-state", show);
setInterval(show, 1000);  // the stream starting or stopping enables the button
show();
