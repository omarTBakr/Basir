// People in view and the session's end (docs/41).
//
// The laptop sends, on the Ask socket, `{"type": "people", "faces": [{box, name}], ...}` about twice a second while
// faces are checked: the names (and "someone new") show as chips above the captions. `person_seen` (Basir says
// "Ahmed is in front of you") and `person_unknown` (Basir asks who it is) buzz once.
//
// Settings → This session → End session and forget: the stream socket's `{"type": "end_session"}` erases this
// session's people and objects on the laptop now; frames that follow start a new session.

const $ = (id) => document.getElementById(id);
const t = (key) => (window.BasirI18n ? window.BasirI18n.t(key) : key);
const vibrate = (pattern) => { try { navigator.vibrate?.(pattern); } catch (e) { /* not supported */ } };

const STALE_MS = 2500; // chips go when no face report came for this long
let lastReport = 0;
let clearTimer = null;

export function chips(faces) {
  // names first (each once), then how many faces are not introduced
  const names = [...new Set(faces.filter((f) => f.name).map((f) => f.name))];
  const unknown = faces.filter((f) => !f.name).length;
  return { names, unknown };
}

function show(faces) {
  const box = $("people-here");
  if (!box) return;
  const { names, unknown } = chips(faces || []);
  box.replaceChildren();
  for (const name of names) {
    const chip = document.createElement("span");
    chip.textContent = name;
    box.append(chip);
  }
  if (unknown) {
    const chip = document.createElement("span");
    chip.className = "unknown";
    chip.textContent = unknown > 1 ? `${unknown} × ${t("people-unknown")}` : t("people-unknown");
    box.append(chip);
  }
  box.hidden = !box.childElementCount;
  box.setAttribute("aria-label", names.length ? `${t("people-here")} ${names.join(", ")}` : "");
}

window.addEventListener("basir-ask-event", (event) => {
  const e = event.detail || {};
  if (e.type === "people") {
    lastReport = Date.now();
    show(e.faces);
    clearTimeout(clearTimer);
    clearTimer = setTimeout(() => { if (Date.now() - lastReport >= STALE_MS) show([]); }, STALE_MS);
  } else if (e.type === "person_seen") {
    vibrate([25, 40, 25]);
  } else if (e.type === "person_unknown") {
    vibrate([60]);
  }
});

$("session-end")?.addEventListener("click", () => {
  const status = $("session-status");
  if (!window.confirm(t("session-confirm"))) return;
  const sent = window.BasirStream?.send({ type: "end_session" });
  if (!sent && status) status.textContent = t("walk-stream");
});

window.addEventListener("basir-stream-message", (event) => {
  const m = event.detail || {};
  if (m.type !== "session_ended") return;
  show([]);
  const status = $("session-status");
  if (status) status.textContent = t("session-ended");
  vibrate([40, 40, 40]);
});
