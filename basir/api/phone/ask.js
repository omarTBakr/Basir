// The phone's Ask: Basir's mic bubble at the bottom of the stream, and the Ask card when not streaming.
// Both share one connection and one state.
//
// While streaming (the "basir-stream" event from phone.js), the bubble listens all the time: just
// talk. The speech service's voice activity detection ends each question by itself. The microphone
// stays open while Basir answers, so talking over an answer interrupts it: the answer's volume drops
// at once, and the laptop stops it when Whisper hears real words that are not the answer coming back
// out of the phone's speaker (that echo is ignored). Tap the bubble to stop an answer, or, when
// nothing is playing, to mute and unmute the microphone.
//
// The Ask card (not streaming): hold the button and talk, or turn on hands-free (in Settings), which
// listens all the time like the bubble. The interface strings come from phone.js (window.BasirI18n).
//
// The connection is /ws/ask/<device> on the phone listener, with the device token as the first
// message. It opens on first use and reconnects by itself while listening all the time.

import { createAsk } from "/static/ask/voice.js";
import { createOrb } from "/phone/orb.js";

const $ = (id) => document.getElementById(id);
const store = {
  get: (k) => { try { return localStorage.getItem(k); } catch (e) { return null; } },
  set: (k, v) => { try { localStorage.setItem(k, v); } catch (e) { /* private mode */ } },
};
const vibrate = (pattern) => { try { navigator.vibrate?.(pattern); } catch (e) { /* not supported */ } };
const wake = window.BasirWake || { hold() {}, release() {} };
const LANGS = ["auto", "en", "ar"];
const t = (key) => (window.BasirI18n ? window.BasirI18n.t(key) : key);

const settings = {
  free: store.get("basir-ask-free") === "1",
  muted: store.get("basir-ask-muted") === "1",
  lang: LANGS.includes(store.get("basir-ask-lang")) ? store.get("basir-ask-lang") : "auto",
};

let client = null; // the open connection
let connecting = null;
let speech = true; // the laptop's speech service is up
let state = "idle"; // idle | listening | hearing | thinking | speaking | offline | error
let held = false; // hold mode: the button is down
let listening = false; // the microphone is on (bubble or hands-free)
let streaming = false; // the stream view (and its bubble) is showing
let micMuted = false; // the bubble was tapped to mute the microphone
let inTurn = false; // between the question and the end of its answer
let talking = false; // the user is speaking (speech_start until the utterance ends)
let answer = "";
let retry = 0;
let retryTimer = null;

const alwaysOn = () => streaming || settings.free;

// --- what the user sees ----------------------------------------------------------------------

const STATUS = {
  idle: () => t(speech ? (alwaysOn() ? "st-tap" : "st-ready") : "st-novoice"),
  listening: () => t(micMuted ? "st-muted" : alwaysOn() ? "st-listen" : "st-listen-hold"),
  hearing: () => t("st-hearing"),
  thinking: () => t("st-thinking"),
  speaking: () => t(alwaysOn() ? "st-speaking" : "st-speaking-hold"),
  offline: () => t("st-offline"),
  error: () => t("st-error"),
};
const ORB_ICON = { offline: "⚠", error: "⚠" }; // the orb itself shows the other states

function buttonLabel() {
  if (state === "speaking" || state === "thinking") return t("stop-answer");
  if (settings.free) return t(listening ? "stop-listening" : "start-listening");
  return t(held ? "release" : "hold");
}

function render() {
  const text = STATUS[state]();
  for (const id of ["ask-state", "overlay-state"]) {
    $(id).textContent = text;
    $(id).className = `ask-state ${state}`;
  }
  const b = $("talk");
  b.textContent = buttonLabel();
  b.classList.toggle("on", held || state === "speaking" || state === "thinking");
  b.classList.toggle("free", settings.free && listening && !inTurn);
  b.disabled = !speech && state !== "speaking" && state !== "thinking";
  $("bubble").className = orbState();
  $("orb-icon").textContent = micMuted && (state === "listening" || state === "idle") ? "🔇" : ORB_ICON[state] || "";
  $("free").textContent = `${t("free")}: ${t(settings.free ? "on" : "off")}`;
  $("free").classList.toggle("on", settings.free);
  $("free").setAttribute("aria-pressed", String(settings.free));
  $("mute").textContent = `${t("voice")}: ${t(settings.muted ? "off" : "on")}`;
  $("mute").classList.toggle("on", !settings.muted);
  $("mute").setAttribute("aria-pressed", String(!settings.muted));
  for (const l of document.querySelectorAll("#ask-lang button")) {
    l.classList.toggle("on", l.dataset.lang === settings.lang);
    l.setAttribute("aria-pressed", String(l.dataset.lang === settings.lang));
  }
}

function setState(next) { state = next; render(); }

function showAnswer(text) { $("ask-answer").textContent = text; $("overlay-answer").textContent = text; }
// Where the object was seen: the keyframe (mask + box drawn by the laptop) and how long ago.
function showSighting(e) {
  for (const prefix of ["overlay", "ask"]) {
    const card = $(`${prefix}-sighting`);
    if (!e) { card.hidden = true; card.classList.remove("big"); continue; }
    const where = e.directions ? ` · ${e.directions}` : "";
    $(`${prefix}-sighting-text`).textContent = `${e.phrase} · ${t("seen")} ${e.seen}${where}${e.device ? ` · ${e.device}` : ""}`;
    if (e.image) $(`${prefix}-sighting-img`).src = e.image;
    $(`${prefix}-sighting-img`).hidden = !e.image;
    card.hidden = false;
  }
}
for (const prefix of ["overlay", "ask"]) $(`${prefix}-sighting`).addEventListener("click", (ev) => ev.currentTarget.classList.toggle("big"));

// Guidance (docs/32): the small guide card on the stream, and the full-screen guidance view while being led:
// a big arrow toward the next waypoint, the instruction, the distance, a top-down mini-map of the path, and
// Re-plan / I'm lost / Stop. Between server updates (2-4 a second) the arrow turns with the phone's compass.
let heading = { bearing: 0, compassAt: null };  // the last server bearing, and the compass reading then
let compass = null;
let lastTurn = null;
window.addEventListener("deviceorientationabsolute", onCompass);
window.addEventListener("deviceorientation", onCompass);
function onCompass(ev) {
  if (ev.alpha == null) return;
  compass = ev.alpha;  // degrees, counter-clockwise from north as the phone turns left
  turnArrow();
}
function turnArrow() {
  // turning the phone right lowers alpha: the target moves left on screen by the same angle
  const turned = compass != null && heading.compassAt != null ? ((heading.compassAt - compass + 540) % 360) - 180 : 0;
  const angle = heading.bearing - turned;
  for (const id of ["guide-card-arrow", "guide-arrow"]) $(id).style.transform = `rotate(${angle}deg)`;
}
function guideLine(text, bearing, distance) {
  $("guide-card-text").textContent = text;
  $("guide-text").textContent = text;
  if (bearing !== undefined) { heading = { bearing, compassAt: compass }; turnArrow(); }
  if (distance !== undefined) $("guide-distance").textContent = `${Number(distance).toFixed(1)} m`;
}
function guide(e) {
  window.BasirGuide = { ...(window.BasirGuide || {}), target: e.position, phrase: e.phrase };
  const tracking = e.state === "tracking";
  $("guide-card").hidden = false;
  $("guide-card").classList.toggle("found", tracking);
  // on a path the arrow points at the next waypoint, not straight at the object
  const step = e.step;
  guideLine(tracking ? `${e.phrase}: ${t("found")}` : e.text, step ? step.heading_error_deg : e.bearing_deg,
    step ? step.remaining_m : e.distance_m);
  if (step && step.turn !== lastTurn && (step.turn === "left" || step.turn === "right")) vibrate([60, 40, 60]);
  lastTurn = step ? step.turn : null;
  $("guide-view").hidden = tracking || !streaming;
  drawMinimap(e);
}
// Top-down: floor axes from "up" (as basir/spatial/navigation.py), the phone centred, the path and the object.
function drawMinimap(e) {
  const canvas = $("guide-minimap");
  if (!canvas || canvas.hidden || !e.camera || !e.up) return;
  const size = canvas.clientWidth || 240;
  if (canvas.width !== size) { canvas.width = size; canvas.height = size; }
  const ctx = canvas.getContext("2d");
  const n = Math.hypot(...e.up), u = e.up.map((v) => v / n);
  const h = Math.abs(u[0]) < 0.9 ? [1, 0, 0] : [0, 0, 1];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  let e1 = cross(h, u); const m = Math.hypot(...e1); e1 = e1.map((v) => v / m);
  const e2 = cross(u, e1), dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const pts = [e.position, ...(e.path || [])];
  const reach = Math.max(1.5, ...pts.map((p) => Math.hypot(dot(p, e1) - dot(e.camera, e1), dot(p, e2) - dot(e.camera, e2))));
  const s = (size / 2 - 14) / reach;
  const px = (p) => [size / 2 + (dot(p, e1) - dot(e.camera, e1)) * s, size / 2 - (dot(p, e2) - dot(e.camera, e2)) * s];
  ctx.clearRect(0, 0, size, size);
  if (e.path && e.path.length > 1) {
    ctx.strokeStyle = "#ffb300"; ctx.lineWidth = 6; ctx.lineJoin = "round"; ctx.beginPath();
    e.path.forEach((p, i) => { const [x, y] = px(p); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); });
    ctx.stroke();
  }
  const [tx, ty] = px(e.position);
  ctx.fillStyle = "#4caf50"; ctx.beginPath(); ctx.arc(tx, ty, 10, 0, 2 * Math.PI); ctx.fill();
  ctx.fillStyle = "#42a5f5"; ctx.beginPath(); ctx.arc(size / 2, size / 2, 9, 0, 2 * Math.PI); ctx.fill();
}
for (const [id, type] of [["guide-replan", "guide_replan"], ["guide-lost", "guide_replan"], ["guide-stop", "guide_stop"]]) {
  $(id).addEventListener("click", async () => {
    vibrate(30);
    if (type === "guide_stop") endGuide();
    try { (await connect()).control(type); } catch (err) { /* the next answer reconnects */ }
  });
}
// tap the instruction: plan again, which also says the next step at once
$("guide-text").addEventListener("click", async () => { try { (await connect()).control("guide_replan"); } catch (err) { /* offline */ } });
function guideMask(e) {
  window.BasirGuide = { ...(window.BasirGuide || {}), mask: { polygon: e.polygon || [], size: e.size, at: performance.now() } };
  $("guide-view").hidden = true;  // found: the camera view with the mask is what matters now
  $("guide-card").hidden = false;
  $("guide-card").classList.add("found");
  guideLine(`${e.phrase}: ${t("found")}`);
}
function endGuide() { window.BasirGuide = null; $("guide-card").hidden = true; $("guide-view").hidden = true; }
function showHeard(text) { $("ask-heard").textContent = text; $("overlay-heard").textContent = text; }

// The orb's liquid follows your voice while listening and Basir's voice while speaking.
const orb = createOrb($("orb"));
const orbState = () => (micMuted && (state === "listening" || state === "idle") ? "muted" : state);
function meter() {
  const energy = orb.frame(orbState(), !micMuted && client ? client.level : 0, client ? client.outputLevel : 0);
  $("bubble").style.setProperty("--energy", energy.toFixed(3));
  if (streaming) requestAnimationFrame(meter);
}

// --- events from the laptop ------------------------------------------------------------------

function settle() {
  // The turn is over: always-on listens again, hold mode waits for the next press.
  inTurn = false;
  setState(!listening ? "idle" : talking ? "hearing" : "listening");
}

function onEvent(e) {
  switch (e.type) {
    case "ready":
      speech = !!e.speech;
      retry = 0;
      client?.configure({ lang: settings.lang, muted: settings.muted });
      if (!speech) showAnswer("The laptop's speech service is not running (scripts/stack.sh up --voice).");
      setState(listening ? "listening" : "idle");
      break;
    case "speech_start": talking = true; if (!inTurn) setState("hearing"); break;
    case "partial": showHeard(e.text); break;
    case "discarded": talking = false; if (!inTurn) { showHeard(t("missed")); setState(listening ? "listening" : "idle"); } break;
    case "echo": talking = false; break; // the laptop heard the answer coming back out of the speaker and ignored it
    case "searching": if (!answer && e.phrase) showAnswer(`${t("looking")} ${e.phrase}…`); break;
    case "sighting": vibrate([20, 30, 20]); showSighting(e); break;
    case "user":
      showSighting(null);
      talking = false;
      inTurn = true;
      answer = "";
      showHeard(`${t("you")}: ${e.text}`);
      showAnswer("…");
      setState("thinking");
      break;
    case "delta":
      if (!answer) vibrate(30);
      answer += e.text;
      showAnswer(answer);
      break;
    case "playback": if (e.playing) setState("speaking"); else if (state === "speaking" && !inTurn) settle(); break;
    case "done": if (!answer) showAnswer(e.text); break;
    case "turn_end": inTurn = false; if (!client?.playing) settle(); break;
    case "interrupted": vibrate(15); settle(); break;
    case "error": case "speech_error": showAnswer(e.detail); vibrate([80, 40, 80]); settle(); break;
    case "closed": onClosed(e.code); break;
    // Phase 4 guidance: phone.js draws the target (window.BasirGuide); here the card and the spoken lines.
    case "guide": guide(e); break;
    case "guide_say": case "guide_moved": case "guide_next": case "guide_lost":
      if (e.say && e.say !== $("guide-card-text").textContent) showAnswer(e.say);
      break;
    case "guide_found": vibrate([40, 40, 120]); guideMask(e); if (e.say) showAnswer(e.say); break;
    case "guide_track": guideMask(e); break;
    case "guide_done": if (e.say) showAnswer(e.say); endGuide(); break;
  }
}

function onClosed(code) {
  client = null;
  inTurn = false;
  held = false;
  if (code === 1008) {
    listening = false;
    wake.release("ask");
    showAnswer("The laptop no longer knows this phone. Reload the page to pair again.");
    setState("error");
    return;
  }
  if (alwaysOn() && listening) { setState("offline"); scheduleReconnect(); }
  else { listening = false; setState("idle"); } // hold mode reconnects on the next press
}

function scheduleReconnect() {
  clearTimeout(retryTimer);
  const delay = Math.min(10000, 1000 * 2 ** retry++);
  retryTimer = setTimeout(async () => {
    if (!alwaysOn()) return;
    try { await startListening(); } catch (e) { scheduleReconnect(); }
  }, delay);
}

// --- the connection --------------------------------------------------------------------------

async function connect() {
  if (client?.open) return client;
  if (connecting) return connecting;
  const device = store.get("basir-device") || "";
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  const next = createAsk({
    url: `${scheme}://${location.host}/ws/ask/${encodeURIComponent(device)}`,
    auth: store.get("basir-token") || "",
    workletUrl: "/static/ask/worklet.js",
    onEvent,
  });
  connecting = next.connect().then(() => { client = next; return next; }).finally(() => { connecting = null; });
  return connecting;
}

async function startListening() {
  const c = await connect();
  await c.startMic();
  c.setPaused(micMuted);
  listening = true;
  wake.hold("ask");
  setState(inTurn ? state : "listening");
}

function stopListening() {
  listening = false;
  client?.stopMic(false);
  wake.release("ask");
  clearTimeout(retryTimer);
  if (!inTurn) setState("idle");
}

// --- the bubble (while streaming) ------------------------------------------------------------

window.addEventListener("basir-stream", async (e) => {
  streaming = !!e.detail.on;
  if (streaming) {
    micMuted = false;
    requestAnimationFrame(meter);
    if (!listening) {
      try { await startListening(); } catch (err) { showAnswer(`Could not start the microphone: ${err.message}`); setState("idle"); }
    }
  } else if (!settings.free && listening) {
    stopListening();
  }
  render();
});

$("bubble").addEventListener("click", async () => {
  vibrate(20);
  if (state === "speaking" || state === "thinking") { await client?.interrupt(); return; }
  if (!listening) {
    try { await startListening(); } catch (err) { showAnswer(`Could not start the microphone: ${err.message}`); }
    return;
  }
  micMuted = !micMuted;
  client?.setPaused(micMuted);
  render();
});


// --- the Ask card (not streaming) -------------------------------------------------------------

const talk = $("talk");
talk.addEventListener("contextmenu", (e) => e.preventDefault()); // a long press must not open a menu
talk.addEventListener("pointerdown", async (e) => {
  e.preventDefault();
  vibrate(20);
  if (state === "speaking" || state === "thinking") { // any press stops the answer first
    await client?.interrupt();
    if (settings.free) return;
  } else if (settings.free) {
    try { listening ? stopListening() : await startListening(); } catch (err) { showAnswer(`Could not start: ${err.message}`); setState("idle"); }
    return;
  }
  held = true;
  render();
  try {
    const c = await connect();
    if (held) await c.startMic();
    if (!held) c.stopMic(true); // released while the connection was still opening
    else setState("listening");
  } catch (err) {
    held = false;
    showAnswer(`Could not start: ${err.message}`);
    setState("idle");
  }
});
const release = () => {
  if (settings.free || !held) return;
  held = false;
  vibrate(20);
  client?.stopMic(true);
  setState(state === "listening" || state === "hearing" ? "thinking" : state);
};
for (const ev of ["pointerup", "pointercancel", "pointerleave"]) talk.addEventListener(ev, release);

$("free").addEventListener("click", () => {
  settings.free = !settings.free;
  store.set("basir-ask-free", settings.free ? "1" : "0");
  if (!settings.free && listening && !streaming) stopListening();
  render();
});

function toggleVoice() {
  settings.muted = !settings.muted;
  store.set("basir-ask-muted", settings.muted ? "1" : "0");
  client?.configure({ muted: settings.muted });
  render();
}
$("mute").addEventListener("click", toggleVoice);

function setLang(lang) {
  settings.lang = lang;
  store.set("basir-ask-lang", lang);
  client?.configure({ lang });
  window.BasirI18n?.apply();
  render();
}
for (const b of document.querySelectorAll("#ask-lang button")) b.addEventListener("click", () => setLang(b.dataset.lang));

render();
