// The phone's "Hold to ask" buttons (the Ask card, and the AR overlay while streaming).
// Connects to /ws/ask/<device> on the first press, with the device token as the first
// message, like the stream socket. Release sends what was said; the answer is read aloud.

import { createAsk } from "/static/ask/voice.js";

const $ = (id) => document.getElementById(id);
const store = (k) => { try { return localStorage.getItem(k); } catch (e) { return null; } };

let ask = null;
let connecting = null;
let answer = "";

function show(heard, text) {
  if (heard !== null) $("ask-heard").textContent = heard;
  if (text !== null) { $("ask-answer").textContent = text; $("overlay-answer").textContent = text; }
}

function onEvent(e) {
  switch (e.type) {
    case "ready": if (!e.speech) show("", "Voice is off on the laptop (start the stack with --voice)."); break;
    case "speech_start": show("Listening…", null); break;
    case "partial": show(e.text, null); break;
    case "discarded": show("Didn't catch that. Hold the button and try again.", null); break;
    case "user": answer = ""; show(`You: ${e.text}`, "…"); break;
    case "delta": answer += e.text; show(null, answer); break;
    case "done": if (!answer) show(null, e.text); break;
    case "error": case "speech_error": show(null, e.detail); break;
    case "closed":
      ask = null;
      if (e.code === 1008) show("", "The laptop no longer knows this phone. Reload the page to pair again.");
      break;
  }
}

async function connect() {
  if (ask?.open) return ask;
  if (connecting) return connecting;
  const device = store("basir-device");
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  const client = createAsk({
    url: `${scheme}://${location.host}/ws/ask/${encodeURIComponent(device || "")}`,
    auth: store("basir-token") || "",
    workletUrl: "/static/ask/worklet.js",
    onEvent,
  });
  connecting = client.connect().then(() => { ask = client; return client; }).finally(() => { connecting = null; });
  return connecting;
}

function holdToTalk(button) {
  let held = false;
  button.addEventListener("pointerdown", async (e) => {
    e.preventDefault();
    held = true;
    button.classList.add("on");
    try {
      const client = await connect();
      client.interrupt();
      if (held) await client.startMic();
    } catch (err) {
      show("", `Could not start: ${err.message}`);
      button.classList.remove("on");
      held = false;
    }
  });
  const release = () => {
    if (!held) return;
    held = false;
    button.classList.remove("on");
    ask?.stopMic();
  };
  for (const ev of ["pointerup", "pointercancel", "pointerleave"]) button.addEventListener(ev, release);
  button.addEventListener("contextmenu", (e) => e.preventDefault()); // long press must not open a menu
}

holdToTalk($("talk"));
holdToTalk($("overlay-talk"));
