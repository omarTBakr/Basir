// The guided test walk (docs/40): Basir talks you through a scripted walk while the laptop records it.
//
// Settings → Guided test walk → Start. The laptop's scripts (eval/walks/*.yaml) come over the stream socket
// ({"type": "walks"}). Starting one starts a recording named after it; each step is shown on a card over the camera,
// spoken by the phone (the microphone pauses meanwhile, so a step is never taken for a question) and marked in the
// recording ({"type": "mark", ...} → marks.jsonl). Questions you ask go into the recording by themselves
// (questions.jsonl), so scripts/score_walk.py can score the walk step by step.
//
// Moving on: tap the card (or Next). Pan, walk and turn steps also move on by themselves after their `min_s`;
// a follow step moves on once Basir says the object is found. Stop ends the walk and the recording.

const $ = (id) => document.getElementById(id);
const t = (key) => (window.BasirI18n ? window.BasirI18n.t(key) : key);
const lang = () => (window.BasirI18n ? window.BasirI18n.lang() : "en");
const stream = () => window.BasirStream;
const vibrate = (pattern) => { try { navigator.vibrate?.(pattern); } catch (e) { /* not supported */ } };

let walks = [];
let walk = null;  // the walk being recorded
let index = -1;
let autoTimer = null;
let waitingFor = null;  // "start" | "stop": a recording reply the walk is waiting for

const title = (w) => (lang() === "ar" ? w.title_ar : w.title_en);
const sayOf = (s) => (lang() === "ar" ? s.say_ar : s.say_en);
const questionOf = (s) => (lang() === "ar" ? s.question_ar : s.question_en) || "";

function status(text) { $("walk-status").textContent = text || ""; }

function showWalks() {
  const pick = $("walk-pick");
  const chosen = pick.value;
  pick.replaceChildren(...walks.map((w) => {
    const o = document.createElement("option");
    o.value = w.name;
    o.textContent = `${title(w)} (${w.steps.length})`;
    return o;
  }));
  if (walks.some((w) => w.name === chosen)) pick.value = chosen;
  $("walk-start").disabled = !walks.length || !!walk;
  if (!walks.length) status(stream()?.streaming() ? t("walk-none") : t("walk-stream"));
}

function requestWalks() {
  if (stream()?.streaming()) stream().send({ type: "walks" });
  else showWalks();
}

function speak(text) {
  if (!("speechSynthesis" in window) || !text) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = lang() === "ar" ? "ar-EG" : "en-US";
  const voices = speechSynthesis.getVoices();
  const voice = voices.find((v) => v.lang.toLowerCase().startsWith(u.lang.slice(0, 2)));
  if (voice) u.voice = voice;
  const done = () => { clearTimeout(fallback); window.dispatchEvent(new CustomEvent("basir-walk-speaking", { detail: { on: false } })); };
  const fallback = setTimeout(done, 1500 + text.length * 120);  // some phones never fire onend
  u.onend = done;
  u.onerror = done;
  window.dispatchEvent(new CustomEvent("basir-walk-speaking", { detail: { on: true } }));
  speechSynthesis.speak(u);
}

function mark(step, kind, extra = {}) {
  stream()?.send({ type: "mark", step, kind, walk: walk?.name, index, timestamp: performance.now() / 1000, ...extra });
}

function showStep() {
  clearTimeout(autoTimer);
  const step = walk.steps[index];
  $("walk-card").hidden = false;
  $("walk-count").textContent = `${t("walk-step")} ${index + 1} ${t("walk-of")} ${walk.steps.length} · ${title(walk)}`;
  $("walk-say").textContent = sayOf(step);
  const q = questionOf(step);
  $("walk-question").hidden = !q;
  $("walk-question").textContent = q ? `${t("walk-ask")} «${q}»` : "";
  vibrate([30, 40, 30]);
  speak(sayOf(step));
  mark(step.id, step.kind, { object: step.object, question: q || undefined });
  if (step.min_s && ["pan", "walk", "turn"].includes(step.kind)) autoTimer = setTimeout(next, step.min_s * 1000);
}

function next() {
  if (!walk) return;
  if (index + 1 >= walk.steps.length) return finish("finished");
  index += 1;
  showStep();
}

function begin(w) {
  walk = w;
  index = -1;
  $("settings").hidden = true;
  showWalks();
  mark("start", "start");
  next();
}

function start() {
  const chosen = walks.find((w) => w.name === $("walk-pick").value);
  if (!chosen) return;
  if (!stream()?.streaming()) { status(t("walk-stream")); return; }
  window.BasirCues?.unlock();  // a tap: audio may start now
  waitingFor = { kind: "start", walk: chosen };
  if (stream().recording()) stream().send({ type: "record", on: false });  // a plain recording: start a walk's own
  else stream().send({ type: "record", on: true, walk: chosen.name });
}

function finish(why) {
  if (!walk) return;
  clearTimeout(autoTimer);
  mark("end", "end", { event: why });
  waitingFor = { kind: "stop" };
  stream()?.send({ type: "record", on: false });
  walk = null;
  index = -1;
  $("walk-question").hidden = true;
  $("walk-say").textContent = "…";
  showWalks();
}

function onRecording(m) {
  if (!waitingFor) return;
  if (waitingFor.kind === "start") {
    if (!m.on && !m.error) {  // the plain recording stopped: now the walk's own
      stream().send({ type: "record", on: true, walk: waitingFor.walk.name });
      return;
    }
    const w = waitingFor.walk;
    waitingFor = null;
    if (m.on && m.walk === w.name) begin(w);
    else status(m.error || "Could not start recording");
  } else if (waitingFor.kind === "stop" && !m.on) {
    waitingFor = null;
    const text = `${t("walk-done")} ${m.session || ""}`;
    $("walk-count").textContent = "";
    $("walk-say").textContent = text;
    status(text);
    speak(t("walk-done"));
    vibrate([40, 40, 120]);
    setTimeout(() => { if (!walk) $("walk-card").hidden = true; }, 6000);
  }
}

window.addEventListener("basir-stream-message", (e) => {
  const m = e.detail;
  if (m.type === "walks") {
    walks = Array.isArray(m.walks) ? m.walks : [];
    status(m.error || "");
    showWalks();
  } else if (m.type === "recording") onRecording(m);
});

window.addEventListener("basir-stream", (e) => {
  if (e.detail.on) setTimeout(requestWalks, 500);  // the socket has just opened
  else if (walk) {  // the camera stopped: phone.js has closed the recording
    clearTimeout(autoTimer);
    walk = null;
    waitingFor = null;
    $("walk-card").hidden = true;
    showWalks();
  }
});

// A follow step moves on once the object is found (or guidance gives up).
window.addEventListener("basir-ask-event", (e) => {
  const step = walk?.steps[index];
  if (!step || step.kind !== "follow") return;
  if (e.detail.type === "guide_found" || e.detail.type === "guide_done") {
    clearTimeout(autoTimer);
    autoTimer = setTimeout(next, 2500);  // let Basir say "found it" first
  }
});

$("walk-start").addEventListener("click", start);
$("walk-next").addEventListener("click", (e) => { e.stopPropagation(); next(); });
$("walk-stop").addEventListener("click", (e) => { e.stopPropagation(); finish("stopped"); });
$("walk-card").addEventListener("click", () => next());
$("open-settings").addEventListener("click", requestWalks);
$("overlay-settings").addEventListener("click", requestWalks);
showWalks();
