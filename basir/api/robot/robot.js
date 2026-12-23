// The robot's 10" screen (docs/59): Scan, Find and Camera, shown full screen in Chromium on the robot's Pi.
//
// The page comes from the laptop (the phone listener, /robot). What only the robot knows comes from the robot
// program on the Pi (robot/basir_robot), on the Pi's localhost (the "helper", ?helper=… to change it):
//   GET  helper/status     camera, link to the laptop, pose source, scan replies (polled every second)
//   GET  helper/feed.mjpg  the raw camera, so the Camera tab works while the laptop is away
//   GET  helper/link       the robot's device id and token, for the voice socket below
//   POST helper/control    scan start/stop (forwarded on the robot's stream socket) and pantilt (kept on the robot)
// Voice and typed questions go straight to the laptop: /ws/ask/<device>, the phone's Ask socket, through the shared
// /static/ask/voice.js. The answer plays on the screen's own speaker (HDMI audio).

import { createAsk } from "/static/ask/voice.js";

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const HELPER = (params.get("helper") || "http://127.0.0.1:8090").replace(/\/$/, "");
const POLL_MS = 1000;

// ---- tabs ----
const TABS = ["scan", "find", "camera"];
function show(name) {
  for (const t of TABS) {
    $(`b-${t}`).setAttribute("aria-selected", String(t === name));
    $(`tab-${t}`).classList.toggle("on", t === name);
  }
  // the MJPEG feed costs the Pi a JPEG stream: only while the Camera tab is open
  const feed = $("feed");
  if (name === "camera") feed.src = `${HELPER}/feed.mjpg?t=${Date.now()}`;
  else feed.removeAttribute("src");
  try { localStorage.setItem("basir-robot-tab", name); } catch (e) { /* private mode */ }
}
for (const t of TABS) $(`b-${t}`).addEventListener("click", () => show(t));
$("feed").addEventListener("error", () => { $("feed-none").hidden = false; });
$("feed").addEventListener("load", () => { $("feed-none").hidden = true; });

// ---- the robot program's status ----
let status = null;
let scanning = false;

function dot(id, ok) {
  const d = $(id);
  d.classList.toggle("ok", ok === true);
  d.classList.toggle("bad", ok === false);
}
const set = (id, text) => { $(id).textContent = text; };
const num = (v, unit = "") => (v === null || v === undefined ? "–" : `${v}${unit}`);

function render() {
  const s = status;
  dot("dot-robot", s ? true : false);
  dot("dot-laptop", s ? !!s.link.connected : null);
  const pose = s?.pose || {};
  const posed = pose.source && pose.source !== "none";
  dot("dot-pose", s ? (posed ? (s.link.posed > 0 && !pose.last_error ? true : false) : null) : null);
  set("pose-pill", posed ? "Position" : "No map");
  if (!s) {
    set("c-err", `The robot program is not answering on ${HELPER}.`);
    return;
  }
  set("c-fps", num(s.camera.fps, " fps"));
  set("c-size", s.camera.size ? `${s.camera.size[0]}×${s.camera.size[1]}` : "–");
  set("c-cal", s.camera.calibrated ? "yes" : "no (field-of-view guess)");
  set("l-fps", num(s.link.send_fps, " fps"));
  set("l-sent", `${s.link.sent} / ${s.link.results}`);
  set("l-lat", num(s.link.latency_ms, " ms"));
  set("l-rtt", num(s.link.rtt_ms, " ms"));
  set("l-drop", num(s.link.dropped));
  set("p-src", pose.source || "–");
  set("p-count", `${s.link.posed} / ${s.link.unposed}`);
  set("scan-sent", num(s.link.sent));
  const pt = pose.pantilt;
  const deg = (r) => `${Math.round((r * 180) / Math.PI)}°`;
  set("c-aim", pt ? (pt.now ? `${deg(pt.now[0])} / ${deg(pt.now[1])}` : `${deg(pt.target[0])} / ${deg(pt.target[1])} (asked)`) : "–");
  set("c-err", [s.camera.error, s.link.last_error, s.link.closed_reason, pose.last_error].filter(Boolean).join(" · "));
  for (const reply of s.link.replies || []) onReply(reply);
}

let seenReplies = 0;
function onReply(reply) {
  if (!reply.at || reply.at <= seenReplies) return;
  seenReplies = reply.at;
  if (reply.type === "located" && !reply.found) {
    set("state", reply.message || "I don't know where that is on the robot's map.");
  } else if (reply.type === "robot_scan" && reply.goto !== undefined && GOTO_TEXT[reply.state]) {
    set("state", GOTO_TEXT[reply.state](reply));
    $("go-stop").hidden = reply.state !== "going";
    if (reply.state !== "going") $("search-stop").hidden = true; // a search that found it ends with the go-to
  } else if (reply.type === "robot_scan" && reply.search !== undefined && SEARCH_TEXT[reply.state]) {
    set("state", SEARCH_TEXT[reply.state](reply));
    $("search-stop").hidden = !["searching", "looking", "looked", "found", "checking"].includes(reply.state);
  } else if (reply.type === "scan_progress") {
    set("scan-covered", `${Math.round((reply.covered || 0) * 100)} %`);
  } else if (reply.type === "scan") {
    if (reply.state === "building") { scanning = false; set("scan-text", `Building the room: about ${Math.round(reply.minutes || 0)} minutes.`); }
    else if (reply.state === "too_short") { scanning = false; set("scan-text", "That scan was too short to build. Start it again."); }
    else if (reply.state === "error") { scanning = false; set("scan-text", reply.error || "The laptop refused the scan."); }
    else if (reply.on) { scanning = true; set("scan-text", "Scanning. The robot drives and looks around at each stop."); }
    scanButtons();
  }
}

async function poll() {
  try {
    const r = await fetch(`${HELPER}/status`, { cache: "no-store" });
    status = r.ok ? await r.json() : null;
  } catch (e) {
    status = null;
  }
  render();
  setTimeout(poll, POLL_MS);
}

// ---- Scan ----
let controlError = "";  // the robot's reason when it refused the last control message (409)
async function control(message) {
  controlError = "";
  try {
    const r = await fetch(`${HELPER}/control`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(message),
    });
    if (r.status === 409) controlError = (await r.json()).error || "";
    return r.ok;
  } catch (e) {
    return false;
  }
}
function scanButtons() {
  $("scan-start").disabled = scanning;
  $("scan-stop").disabled = !scanning;
}
$("scan-start").addEventListener("click", async () => {
  set("scan-text", "Starting…");
  if (!(await control({ type: "scan", on: true }))) {
    set("scan-text", controlError || "The robot is not connected to the laptop.");
  }
});
$("scan-stop").addEventListener("click", async () => {
  await control({ type: "scan", on: false });
});

// ---- Camera: pan/tilt for debugging (the robot clamps to its calibrated limits) ----
for (const b of document.querySelectorAll(".aim button")) {
  b.addEventListener("click", async () => {
    const message = b.dataset.centre ? { type: "pantilt", centre: true }
      : { type: "pantilt", pan_by: Number(b.dataset.pan || 0), tilt_by: Number(b.dataset.tilt || 0) };
    if (!(await control(message))) set("c-err", "The robot did not move the camera: is ROS running?");
  });
}

async function pollBuild() {  // the laptop's room build (the phone's waiting page reads the same)
  try {
    const r = await fetch("/build", { cache: "no-store" });
    const b = r.ok ? await r.json() : null;
    if (b && b.state && b.state !== "none") {
      $("scan-bar").hidden = false;
      $("scan-bar").value = (b.percent || 0) / 100;
      set("scan-build", `${Math.round(b.percent || 0)} %`);
      if (b.line) set("scan-text", b.line);
    } else {
      $("scan-bar").hidden = true;
      set("scan-build", "–");
    }
  } catch (e) { /* the laptop is away: the status dots say so */ }
  setTimeout(pollBuild, 3000);
}

// ---- the map: the robot's LiDAR map from the robot program, when it has one ----
const mapImage = new Image();
let mapAt = 0;
function drawMap() {
  const canvas = $("map");
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  if (status?.map?.available && mapImage.complete && mapImage.naturalWidth) {
    const scale = Math.min(w / mapImage.naturalWidth, h / mapImage.naturalHeight);
    const dw = mapImage.naturalWidth * scale, dh = mapImage.naturalHeight * scale;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(mapImage, (w - dw) / 2, (h - dh) / 2, dw, dh);
  } else {
    ctx.fillStyle = getComputedStyle(document.body).getPropertyValue("--muted") || "#888";
    ctx.font = "16px system-ui";
    ctx.textAlign = "center";
    ctx.fillText("The map appears here once the robot's LiDAR is running.", w / 2, h / 2);
  }
  if (status?.map?.available && Date.now() - mapAt > 2000) {
    mapAt = Date.now();
    mapImage.src = `${HELPER}/map.png?t=${mapAt}`;
  }
  requestAnimationFrame(() => setTimeout(drawMap, 500));
}

// ---- Find: voice and typed questions to the laptop ----
let ask = null;
let device = null;
let micOn = false;

async function connectAsk() {
  if (ask) return ask;
  const r = await fetch(`${HELPER}/link`, { cache: "no-store" });
  if (!r.ok) throw new Error("The robot program has no link to the laptop yet (pair it first).");
  const link = await r.json();
  device = link.device;
  const next = createAsk({
    url: `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/ask/${encodeURIComponent(device)}`,
    auth: link.token,
    workletUrl: "/static/ask/worklet.js",
    onEvent,
  });
  await next.connect();
  ask = next;
  return ask;
}

let answer = "";
function onEvent(e) {
  switch (e.type) {
    case "ready": set("state", "Ready"); break;
    case "speech_start": set("state", "Hearing…"); break;
    case "partial": set("heard", e.text || ""); break;
    case "discarded": set("state", "Didn't catch that"); break;
    case "user": answer = ""; set("heard", `You: ${e.text}`); set("answer", "…"); $("sighting").hidden = true; set("state", "Thinking…"); break;
    case "searching": if (!answer && e.phrase) set("answer", `Looking for ${e.phrase}…`); break;
    case "delta": answer += e.text || ""; set("answer", answer); break;
    case "done": if (!answer) set("answer", e.text || ""); break;
    case "sighting": showSighting(e); break;
    case "playback": set("state", e.playing ? "Speaking" : "Ready"); break;
    case "turn_end": if (!micOn) set("state", "Ready"); break;
    case "error": case "speech_error": set("answer", e.detail || "Something went wrong."); set("state", "Ready"); break;
    case "closed":
      ask = null; micOn = false; $("talk").classList.remove("live");
      set("state", e.code === 1008 ? "The laptop no longer knows this robot: pair it again." : "Disconnected");
      break;
    default: break;
  }
}

let lastPhrase = "";
function showSighting(e) {
  lastPhrase = e.phrase_en || e.phrase || "";
  const where = e.directions ? ` · ${e.directions}` : "";
  set("sighting-text", `${e.phrase || ""} · seen ${e.seen || ""}${where}`);
  if (e.image) $("sighting-img").src = e.image;
  $("sighting-img").hidden = !e.image;
  $("sighting").hidden = false;
}

// "Take me there" (docs/61): the robot asks the laptop where it is on the robot's map and drives in front of it
$("go").addEventListener("click", async () => {
  if (!lastPhrase) return;
  set("state", `Asking where the ${lastPhrase} is…`);
  if (!(await control({ type: "goto", q: lastPhrase }))) set("state", "The robot is not connected to the laptop.");
});
$("go-stop").addEventListener("click", () => control({ type: "goto_stop" }));

// Search (docs/61): something Basir has not seen. The robot goes to it if the laptop remembers it, else drives from
// place to place looking, towards the views that looked most like it, until the laptop sees it.
async function search(q) {
  q = (q || "").trim();
  if (!q) return;
  set("state", `Looking for the ${q}…`);
  if (!(await control({ type: "search", q }))) set("state", controlError || "The robot is not connected to the laptop.");
}
$("search-form").addEventListener("submit", (ev) => {
  ev.preventDefault();
  search($("search-text").value);
});
$("go-search").addEventListener("click", () => search(lastPhrase));
$("search-stop").addEventListener("click", () => control({ type: "goto_stop" }));
const SEARCH_TEXT = {
  searching: (r) => `Looking for the ${r.search}… ${r.stops || 0} places so far.`,
  looking: (r) => `Looking around for the ${r.search}…`,
  looked: (r) => `Checking what I saw for the ${r.search}…`,
  found: (r) => `I can see the ${r.label || r.search}. Going there.`,
  checking: (r) => `Taking a closer look at the ${r.search}…`,
  not_found: (r) => `I didn't find the ${r.search}: ${r.why || "I looked everywhere I could reach"}.`,
  stopped: () => "Stopped.",
  busy: () => "The robot is busy.",
};
const GOTO_TEXT = {
  going: (r) => `Driving to the ${r.goto}…`,
  arrived: (r) => `Here is the ${r.goto}.`,
  unreachable: (r) => `I can't get to the ${r.goto}: ${r.why || "no way there"}.`,
  stopped: () => "Stopped.",
  busy: () => "The robot is busy scanning.",
};

async function startTalk(ev) {
  ev.preventDefault();
  if (micOn) return;
  try {
    const c = await connectAsk();
    await c.startMic();
    micOn = true;
    $("talk").classList.add("live");
    set("state", "Listening… let go when done");
  } catch (e) {
    set("answer", e.message || String(e));
  }
}
function endTalk(ev) {
  ev.preventDefault();
  if (!micOn) return;
  micOn = false;
  $("talk").classList.remove("live");
  ask?.stopMic(true);
  set("state", "Thinking…");
}
$("talk").addEventListener("pointerdown", startTalk);
$("talk").addEventListener("pointerup", endTalk);
$("talk").addEventListener("pointercancel", endTalk);
$("talk").addEventListener("pointerleave", endTalk);

$("ask-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const text = $("ask-text").value.trim();
  if (!text) return;
  try {
    const c = await connectAsk();
    ask?.interrupt();
    c.question(text);
    $("ask-text").value = "";
  } catch (e) {
    set("answer", e.message || String(e));
  }
});

let saved = params.get("tab") || "";  // ?tab=camera opens a tab directly (debugging, screenshots)
try { saved = saved || localStorage.getItem("basir-robot-tab") || "scan"; } catch (e) { /* private mode */ }
show(TABS.includes(saved) ? saved : "scan");
scanButtons();
poll();
pollBuild();
drawMap();
