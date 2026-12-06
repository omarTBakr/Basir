// The phone's Ask controls: the Ask card and the AR overlay share one connection and one state.
//
// Hold mode (default): hold the button, talk, release; the answer is shown and read aloud.
// Hands-free mode: tap once and just talk. The speech service's voice activity detection ends each
// question by itself. The microphone is paused from the question until the answer has been spoken,
// so the phone does not hear its own speaker; tap the button to stop an answer.
//
// The connection is /ws/ask/<device> on the phone listener, with the device token as the first
// message. It opens on first use and reconnects by itself while hands-free is on.

import { createAsk } from "/static/ask/voice.js";

const $ = (id) => document.getElementById(id);
const store = {
  get: (k) => { try { return localStorage.getItem(k); } catch (e) { return null; } },
  set: (k, v) => { try { localStorage.setItem(k, v); } catch (e) { /* private mode */ } },
};
const vibrate = (pattern) => { try { navigator.vibrate?.(pattern); } catch (e) { /* not supported */ } };
const wake = window.BasirWake || { hold() {}, release() {} };

const settings = {
  free: store.get("basir-ask-free") === "1",
  muted: store.get("basir-ask-muted") === "1",
  lang: store.get("basir-ask-lang") || "auto",
};

let client = null; // the open connection
let connecting = null;
let speech = true; // the laptop's speech service is up
let state = "idle"; // idle | listening | hearing | thinking | speaking | offline | error
let held = false; // hold mode: the button is down
let listening = false; // hands-free: the microphone is on
let inTurn = false; // between the question and the end of its answer
let answer = "";
let retry = 0;
let retryTimer = null;

// --- what the user sees ----------------------------------------------------------------------

const STATUS = {
  idle: () => (speech ? (settings.free ? "Ready · tap to start listening" : "Ready · hold the button and ask") : "Voice is off on the laptop · ask in the Console"),
  listening: () => (settings.free ? "Listening… just talk" : "Listening… release to send"),
  hearing: () => "Hearing you…",
  thinking: () => "Thinking…",
  speaking: () => "Speaking… tap to stop",
  offline: () => "Reconnecting to the laptop…",
  error: () => "Something went wrong",
};

function buttonLabel() {
  if (state === "speaking" || state === "thinking") return "Stop answer";
  if (settings.free) return listening ? "Stop listening" : "Start listening";
  return held ? "Release to send" : "Hold to ask";
}

function render() {
  const text = STATUS[state]();
  for (const id of ["ask-state", "overlay-state"]) {
    $(id).textContent = text;
    $(id).className = `ask-state ${state}`;
  }
  for (const id of ["talk", "overlay-talk"]) {
    const b = $(id);
    b.textContent = buttonLabel();
    b.classList.toggle("on", held || state === "speaking" || state === "thinking");
    b.classList.toggle("free", settings.free && listening && !inTurn);
    b.disabled = !speech && state !== "speaking" && state !== "thinking";
  }
  $("free").textContent = `Hands-free: ${settings.free ? "on" : "off"}`;
  $("free").classList.toggle("on", settings.free);
  $("free").setAttribute("aria-pressed", String(settings.free));
  $("overlay-free").textContent = settings.free ? "Hands-free ✓" : "Hands-free";
  $("overlay-free").classList.toggle("on", settings.free);
  $("mute").textContent = `Voice: ${settings.muted ? "off" : "on"}`;
  $("mute").classList.toggle("on", settings.muted);
  for (const b of document.querySelectorAll("#ask-lang button")) b.classList.toggle("on", b.dataset.lang === settings.lang);
}

function setState(next) { state = next; render(); }

function showAnswer(text) { $("ask-answer").textContent = text; $("overlay-answer").textContent = text; }
function showHeard(text) { $("ask-heard").textContent = text; }

// --- events from the laptop ------------------------------------------------------------------

function settle() {
  // The turn is over: hands-free listens again, hold mode waits for the next press.
  inTurn = false;
  client?.setPaused(false);
  setState(settings.free && listening ? "listening" : "idle");
}

function onEvent(e) {
  switch (e.type) {
    case "ready":
      speech = !!e.speech;
      retry = 0;
      client?.configure({ lang: settings.lang, muted: settings.muted });
      if (!speech) showAnswer("The laptop's speech service is not running (scripts/stack.sh up --voice).");
      setState("idle");
      break;
    case "speech_start": if (!inTurn) setState("hearing"); break;
    case "partial": showHeard(e.text); break;
    case "discarded": showHeard("Didn't catch that. Try again."); if (!inTurn) setState(settings.free && listening ? "listening" : "idle"); break;
    case "user":
      inTurn = true;
      answer = "";
      showHeard(`You: ${e.text}`);
      showAnswer("…");
      if (settings.free) client?.setPaused(true); // do not hear our own answer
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
    case "interrupted": settle(); break;
    case "error": case "speech_error": showAnswer(e.detail); vibrate([80, 40, 80]); settle(); break;
    case "closed": onClosed(e.code); break;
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
  if (settings.free && listening) { setState("offline"); scheduleReconnect(); }
  else setState("idle"); // hold mode reconnects on the next press
}

function scheduleReconnect() {
  clearTimeout(retryTimer);
  const delay = Math.min(10000, 1000 * 2 ** retry++);
  retryTimer = setTimeout(async () => {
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
  c.setPaused(inTurn);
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

// --- the buttons ------------------------------------------------------------------------------

function wire(button) {
  button.addEventListener("contextmenu", (e) => e.preventDefault()); // a long press must not open a menu
  button.addEventListener("pointerdown", async (e) => {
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
  for (const ev of ["pointerup", "pointercancel", "pointerleave"]) button.addEventListener(ev, release);
}

wire($("talk"));
wire($("overlay-talk"));

function toggleFree() {
  settings.free = !settings.free;
  store.set("basir-ask-free", settings.free ? "1" : "0");
  if (!settings.free && listening) stopListening();
  render();
}
$("free").addEventListener("click", toggleFree);
$("overlay-free").addEventListener("click", toggleFree);

$("mute").addEventListener("click", () => {
  settings.muted = !settings.muted;
  store.set("basir-ask-muted", settings.muted ? "1" : "0");
  client?.configure({ muted: settings.muted });
  render();
});

for (const b of document.querySelectorAll("#ask-lang button")) {
  b.addEventListener("click", () => {
    settings.lang = b.dataset.lang;
    store.set("basir-ask-lang", settings.lang);
    client?.configure({ lang: settings.lang });
    render();
  });
}

render();
