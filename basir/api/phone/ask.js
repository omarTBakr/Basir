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
import { createCues } from "/phone/cues.js";

const $ = (id) => document.getElementById(id);
const store = {
  get: (k) => { try { return localStorage.getItem(k); } catch (e) { return null; } },
  set: (k, v) => { try { localStorage.setItem(k, v); } catch (e) { /* private mode */ } },
};
const vibrate = (pattern) => { try { navigator.vibrate?.(pattern); } catch (e) { /* not supported */ } };
const wake = window.BasirWake || { hold() {}, release() {} };
const LANGS = ["auto", "en", "ar"];
const t = (key) => (window.BasirI18n ? window.BasirI18n.t(key) : key);
// docs/40: the heading as sound and vibration (phone/cues.js); Settings and the guided walk use it too
const cues = createCues();
window.BasirCues = cues;

const settings = {
  free: store.get("basir-ask-free") === "1",
  muted: store.get("basir-ask-muted") === "1",
  lang: LANGS.includes(store.get("basir-ask-lang")) ? store.get("basir-ask-lang") : "auto",
};

let client = null; // the open connection
let connecting = null;
let speech = true; // the laptop's speech service is up
let state = "idle"; // idle | listening | hearing | thinking | speaking | offline | error
window.BasirAskState = () => state; // docs/42: the front camera never switches in while Basir hears or speaks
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
  for (const [id, key, on] of [["cue-sound", "cue-sound", cues.sound], ["cue-vibe", "cue-vibe", cues.vibe]]) {
    $(id).textContent = `${t(key)}: ${t(on ? "on" : "off")}`;
    $(id).classList.toggle("on", on);
    $(id).setAttribute("aria-pressed", String(on));
  }
}

function setState(next) {
  state = next; cues.mute(next); render();
  window.dispatchEvent(new CustomEvent("basir-ask-state", { detail: { state: next } }));  // phone.js waits to warn
}

function showAnswer(text) { $("ask-answer").textContent = text; $("overlay-answer").textContent = text; }
// Where the object was seen and how long ago: the object zoomed in (docs/56, `image`), the whole keyframe with its
// mask and box (`image_full`) a tap away. Hidden once guidance finds it: then the live outline shows it.
let sightingImages = null;
function showSighting(e) {
  sightingImages = e && e.image ? { crop: e.image, full: e.image_full || e.image } : null;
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
for (const prefix of ["overlay", "ask"]) {
  $(`${prefix}-sighting`).addEventListener("click", (ev) => {
    const big = ev.currentTarget.classList.toggle("big");
    if (sightingImages) $(`${prefix}-sighting-img`).src = big ? sightingImages.full : sightingImages.crop;
  });
}

// Directions (docs/34): while Basir guides, four soft arrows sit over the camera and only the one to move towards
// is lit (the laptop picks it: forward, left, right or back). The voice says the rest; a short buzz marks a new
// arrow, a long one "found it", which also turns the arrows off and edges the screen green.
const ARROWS = ["forward", "left", "right", "back"];
let litArrow = null;
function lightArrow(arrow) {
  for (const a of ARROWS) $(`arrow-${a}`).classList.toggle("on", a === arrow);
  if (arrow && arrow !== litArrow) vibrate(60);
  litArrow = arrow;
}
// docs/39: the exact arrow. The laptop sends the angle to move (`heading.relative_deg`, + = right) for one frame
// (`heading.seq`); between its answers the arrow is turned here, 60 times a second, by how far the phone has turned
// since that frame (its own gyroscope, phone.js `basirPose`), so it never lags and is exact again at each answer.
// The cone behind it is `uncertainty_deg`. It is never hidden while guiding.
let heading = null, headingLoop = null;
const v3 = {
  rot: (q, v) => {  // rotate v by the unit quaternion q = [x, y, z, w]
    const [x, y, z, w] = q, [a, b, c] = v;
    const ix = w * a + y * c - z * b, iy = w * b + z * a - x * c, iz = w * c + x * b - y * a, iw = -x * a - y * b - z * c;
    return [ix * w + iw * -x + iy * -z - iz * -y, iy * w + iw * -y + iz * -x - ix * -z, iz * w + iw * -z + ix * -y - iy * -x];
  },
  dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  cross: (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
  minus: (a, b) => a.map((v, i) => v - b[i] * 1),
  scale: (a, k) => a.map((v) => v * k),
};
function turnedRight(then, now, upScreen) {
  // degrees the phone turned to the right (about gravity) from rotation `then` to `now`
  const back = [0, 0, -1];  // the camera looks out of the back of the screen
  const up = v3.rot(then, upScreen);
  const flat = (v) => v3.minus(v, v3.scale(up, v3.dot(v, up)));
  const f0 = flat(v3.rot(then, back)), f1 = flat(v3.rot(now, back));
  const left = Math.atan2(v3.dot(up, v3.cross(f0, f1)), v3.dot(f0, f1)) * 180 / Math.PI;
  return -left;
}
function wedge(deg) {  // the cone: an arc of +-deg around straight up, radius 92
  const d = Math.max(2, Math.min(179, deg)) * Math.PI / 180, r = 92;
  const x = Math.sin(d) * r, y = -Math.cos(d) * r;
  return `M0 0 L${(-x).toFixed(1)} ${y.toFixed(1)} A${r} ${r} 0 ${d > Math.PI / 2 ? 1 : 0} 1 ${x.toFixed(1)} ${y.toFixed(1)} Z`;
}
function sayAngle(deg, metres) {
  const a = Math.round(Math.abs(deg) / 5) * 5;
  const where = a <= 10 ? t("deg-ahead") : a >= 170 ? t("deg-behind") : `${a}${deg > 0 ? t("deg-right") : t("deg-left")}`;
  return `${where} · ${metres.toFixed(1)} m`;
}
function drawHeading() {
  headingLoop = null;
  if (!heading || $("guide-arrows").hidden) return;
  const pose = window.basirPose;
  let shown = heading.relative_deg;
  const then = pose && heading.seq != null ? pose.at(heading.seq) : null, now = pose ? pose.rotation() : null;
  if (then && now) shown -= turnedRight(then, now, pose.up());
  shown = ((shown + 540) % 360) - 180;
  $("heading-turn").setAttribute("transform", `rotate(${shown.toFixed(1)})`);
  $("heading-cone").setAttribute("d", wedge(heading.uncertainty_deg));
  $("heading-cone").setAttribute("transform", `rotate(${shown.toFixed(1)})`);
  $("heading-text").textContent = sayAngle(shown, heading.distance_m);
  if ($("guide-arrows").classList.contains("found")) cues.stop();  // in view: the green edge, no beacon
  else cues.update(shown, heading.distance_m);  // docs/40: pitch, side and buzz pattern say the angle
  headingLoop = requestAnimationFrame(drawHeading);
}
function guide(e) {
  window.BasirGuide = { ...(window.BasirGuide || {}), target: e.position, phrase: e.phrase };
  const view = $("guide-arrows");
  view.hidden = !streaming;
  const tracking = e.state === "tracking";
  view.classList.toggle("found", tracking);
  lightArrow(tracking ? null : e.arrow || null);
  if (e.heading) heading = e.heading;
  if (heading && !headingLoop) headingLoop = requestAnimationFrame(drawHeading);
  $("guide-sr").textContent = tracking
    ? `${e.phrase}: ${t("found")}`
    : heading ? `${e.phrase}: ${sayAngle(heading.relative_deg, heading.distance_m)}` : e.text || "";
}
function needsSensors() {
  $("sensors-needed").hidden = false;
  vibrate([80, 40, 80]);
}
$("sensors-allow").addEventListener("click", async () => {
  for (const n of ["gyro", "gravity"]) if (window.BasirSensors && !window.BasirSensors.on(n)) window.BasirSensors.set(n, true);
  if (window.basirPose) await window.basirPose.askMotion();
  $("sensors-needed").hidden = true;
});
$("guide-stop").addEventListener("click", async () => {
  vibrate(30);
  endGuide();
  try { (await connect()).control("guide_stop"); } catch (err) { /* the next answer reconnects */ }
});
function guideMask(e) {
  window.BasirGuide = { ...(window.BasirGuide || {}), mask: { polygon: e.polygon || [], size: e.size, at: performance.now() } };
  $("guide-arrows").classList.add("found");
  showSighting(null);  // docs/56: found: the live outline shows it now, not the old picture
  lightArrow(null);
  $("guide-sr").textContent = `${e.phrase}: ${t("found")}`;
}
function endGuide() {
  window.BasirGuide = null;
  cues.stop();
  lightArrow(null);
  $("guide-arrows").classList.remove("found");
  $("guide-arrows").hidden = true;
  heading = null;
}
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
  // the guided walk (phone/walk.js) follows questions and guidance: an ask step sees the question, a follow step ends
  // when the object is found
  if (e.type === "user" || e.type === "tool" || e.type?.startsWith("guide") || e.type?.startsWith("person")
      || e.type === "people" || e.type === "owner_seen" || e.type === "object_unknown") {
    window.dispatchEvent(new CustomEvent("basir-ask-event", { detail: e }));
  }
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
    case "guide_seen": vibrate([30, 30, 30]); if (e.say) showAnswer(e.say); break;
    case "guide_needs_sensors": needsSensors(); break;
    case "guide_say": case "guide_moved": case "guide_next": case "guide_out_of_view":
      if (e.say) showAnswer(e.say);
      break;
    case "guide_found": vibrate([40, 40, 120]); cues.found(); guideMask(e); if (e.say) showAnswer(e.say); break;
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
  c.setPaused(micMuted || walkSpeaking);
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
  if (!streaming) $("guide-arrows").hidden = true;  // no camera, no pose: nothing to point with
  render();
});

$("bubble").addEventListener("click", async () => {
  vibrate(20);
  cues.unlock();
  if (state === "speaking" || state === "thinking") { await client?.interrupt(); return; }
  if (!listening) {
    try { await startListening(); } catch (err) { showAnswer(`Could not start the microphone: ${err.message}`); }
    return;
  }
  micMuted = !micMuted;
  client?.setPaused(micMuted || walkSpeaking);
  render();
});


// The guided walk speaks its steps out loud: the microphone pauses meanwhile, so a step is never taken for a question.
let walkSpeaking = false;
window.addEventListener("basir-walk-speaking", (e) => {
  walkSpeaking = !!e.detail.on;
  client?.setPaused(micMuted || walkSpeaking);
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

// docs/40: guidance cues in Settings
$("cue-sound").addEventListener("click", () => { cues.unlock(); cues.setSound(!cues.sound); render(); });
$("cue-vibe").addEventListener("click", () => { cues.setVibe(!cues.vibe); vibrate(30); render(); });
let trying = false;
$("cue-try").addEventListener("click", async () => {
  if (trying) return;
  trying = true;
  cues.unlock();
  $("cue-try").disabled = true;
  await cues.demo((deg) => { $("cue-now").textContent = sayAngle(deg, 2).split(" · ")[0]; });
  $("cue-now").textContent = "";
  $("cue-try").disabled = false;
  trying = false;
});

function setLang(lang) {
  settings.lang = lang;
  store.set("basir-ask-lang", lang);
  client?.configure({ lang });
  window.BasirI18n?.apply();
  render();
}
for (const b of document.querySelectorAll("#ask-lang button")) b.addEventListener("click", () => setLang(b.dataset.lang));

render();
