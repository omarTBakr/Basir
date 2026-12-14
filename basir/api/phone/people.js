// People in view, the People sheet and the session's end (docs/41, docs/44).
//
// The laptop sends, on the Ask socket, `{"type": "people", "camera", "faces": [{box, name, owner?}], width, height}`
// about twice a second while faces are checked. They show two ways:
//   - chips above the captions: names first, "You" for the phone's owner, then how many faces are new;
//   - boxes over the camera picture, for the camera on screen only (mirrored on the selfie view): green with the
//     name for someone introduced, amber "Someone new", blue "You".
// `person_seen` (Basir says "Ahmed is in front of you") and `person_unknown` (Basir asks who it is) buzz once.
//
// The People sheet (the People button while streaming): who is in view now, introduce the new face by typing,
// this session's people with Forget, and whether Basir knows your face (Learn my face again). It talks to the laptop
// over the stream socket: `people_list`, `introduce`, `forget_person` (basir/api/ingest.py `_control`).
//
// Settings → This session → End session and forget: the stream socket's `{"type": "end_session"}` erases this
// session's people and objects on the laptop now; frames that follow start a new session.

const $ = (id) => document.getElementById(id);
const t = (key) => (window.BasirI18n ? window.BasirI18n.t(key) : key);
const vibrate = (pattern) => { try { navigator.vibrate?.(pattern); } catch (e) { /* not supported */ } };
const send = (body) => !!window.BasirStream?.send(body);

const STALE_MS = 2500; // chips and boxes go when no face report came for this long
const COLOURS = { known: "#22c55e", unknown: "#f59e0b", owner: "#3b82f6" };
const reports = {}; // docs/42: camera ("back" | "front") -> {faces, width, height, at}
let clearTimer = null;

function fresh() {
  const now = Date.now();
  return Object.fromEntries(Object.entries(reports).filter(([, r]) => now - r.at < STALE_MS));
}

export function kindOf(face) {
  return face.owner ? "owner" : face.name ? "known" : "unknown";
}

export function chips(faces) {
  // names first (each once), then you, then how many faces are not introduced
  const names = [...new Set(faces.filter((f) => f.name && !f.owner).map((f) => f.name))];
  const owner = faces.some((f) => f.owner);
  const unknown = faces.filter((f) => kindOf(f) === "unknown").length;
  return { names, owner, unknown };
}

// Where a box of a `width` × `height` frame lands on a `W` × `H` screen showing it with object-fit: cover.
export function toScreen(box, width, height, W, H, mirrored) {
  const scale = Math.max(W / width, H / height);
  const dx = (W - width * scale) / 2, dy = (H - height * scale) / 2;
  let [x0, y0, x1, y1] = box.map((v, i) => (i % 2 === 0 ? v * scale + dx : v * scale + dy));
  if (mirrored) [x0, x1] = [W - x1, W - x0];
  return [x0, y0, x1, y1];
}

function label(face) {
  const kind = kindOf(face);
  return kind === "owner" ? t("people-you") : kind === "known" ? face.name : t("people-new-face");
}

function drawBoxes(current) {
  const canvas = $("face-canvas");
  if (!canvas) return;
  const W = window.innerWidth, H = window.innerHeight, dpr = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
  }
  const g = canvas.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);
  const facing = window.BasirFront?.facing() || "back";
  const shown = current[facing];  // with both cameras at once, the other camera's faces are chips only
  if (!shown || !shown.width || !shown.height) return;
  g.font = "600 17px system-ui, 'Noto Sans Arabic', sans-serif";
  g.textBaseline = "bottom";
  for (const face of shown.faces || []) {
    const [x0, y0, x1, y1] = toScreen(face.box, shown.width, shown.height, W, H, facing === "front");
    const colour = COLOURS[kindOf(face)];
    g.lineWidth = 3; g.strokeStyle = colour;
    g.beginPath(); g.roundRect(x0, y0, x1 - x0, y1 - y0, 10); g.stroke();
    const text = label(face), w = g.measureText(text).width + 16;
    const left = Math.min(Math.max(0, x0), W - w), top = y0 >= 28 ? y0 - 28 : Math.min(y1 + 2, H - 26);  // on screen
    g.fillStyle = colour; g.beginPath(); g.roundRect(left, top, w, 26, 8); g.fill();
    g.fillStyle = "#fff"; g.fillText(text, left + 8, top + 23);
  }
}

function show() {
  const current = fresh();
  const faces = Object.values(current).flatMap((r) => r.faces || []);
  drawBoxes(current);
  const box = $("people-here");
  if (box) {
    const { names, owner, unknown } = chips(faces);
    box.replaceChildren();
    for (const name of names) box.append(Object.assign(document.createElement("span"), { textContent: name }));
    if (owner) box.append(Object.assign(document.createElement("span"), { className: "owner", textContent: t("people-you") }));
    if (unknown) {
      const text = unknown > 1 ? `${unknown} × ${t("people-unknown")}` : t("people-unknown");
      box.append(Object.assign(document.createElement("span"), { className: "unknown", textContent: text }));
    }
    box.hidden = !box.childElementCount;
    box.setAttribute("aria-label", names.length ? `${t("people-here")} ${names.join(", ")}` : "");
  }
  if (!$("people-sheet").hidden) renderInView(faces);
}

window.addEventListener("basir-ask-event", (event) => {
  const e = event.detail || {};
  if (e.type === "people") {
    reports[e.camera || "back"] = { faces: e.faces || [], width: e.width, height: e.height, at: Date.now() };
    show();
    clearTimeout(clearTimer);
    clearTimer = setTimeout(show, STALE_MS);
  } else if (e.type === "person_seen" || e.type === "owner_seen") {
    vibrate([25, 40, 25]);
  } else if (e.type === "person_unknown" || e.type === "object_unknown") {
    vibrate([60]);
  }
});
window.addEventListener("resize", show);
window.addEventListener("basir-facing", show);
window.addEventListener("basir-lang", show);

// ---- the People sheet ----------------------------------------------------------------------------------

let opener = null, listTimer = null;

function item(kind, title, sub, action) {
  const li = document.createElement("li");
  li.className = kind;
  const who = document.createElement("span");
  who.className = "who";
  who.textContent = title;
  if (sub) who.append(Object.assign(document.createElement("small"), { textContent: sub }));
  li.append(who);
  if (action) li.append(action);
  return li;
}

function renderInView(faces) {
  const list = $("people-inview");
  list.replaceChildren();
  for (const face of faces) list.append(item(kindOf(face), label(face), ""));
  if (!faces.length) list.append(item("empty", t("people-none-inview"), ""));
  $("people-introduce").hidden = !faces.some((f) => kindOf(f) === "unknown");
}

function ago(seconds) {
  if (seconds < 60) return `${seconds} s`;
  return seconds < 3600 ? `${Math.round(seconds / 60)} min` : `${Math.round(seconds / 3600)} h`;
}

function renderList(m) {
  $("people-off").hidden = m.on !== false;
  const list = $("people-list");
  list.replaceChildren();
  for (const p of m.people || []) {
    const forget = Object.assign(document.createElement("button"), { textContent: t("people-forget") });
    forget.addEventListener("click", () => {
      if (!window.confirm(t("people-forget-confirm").replace("{name}", p.name))) return;
      send({ type: "forget_person", name: p.name });
    });
    const seen = p.in_view ? t("people-in-view") : p.seen_s == null ? t("people-not-seen") : t("people-seen").replace("{ago}", ago(p.seen_s));
    list.append(item(p.in_view ? "known" : "", p.name, [p.relation, seen].filter(Boolean).join(" · "), forget));
  }
  if (!(m.people || []).length) list.append(item("empty", t("people-none"), ""));
  const owner = !m.owner ? t("people-owner-no") : m.owner_name ? t("people-owner-named").replace("{name}", m.owner_name) : t("people-owner-ok");
  $("people-owner").textContent = owner;
}

function openSheet(e) {
  opener = e && e.currentTarget;
  $("people-sheet").hidden = false;
  $("people-reply").textContent = "";
  show();
  if (!send({ type: "people_list" })) $("people-reply").textContent = t("people-stream-off");
  clearInterval(listTimer);
  listTimer = setInterval(() => send({ type: "people_list" }), 3000);  // "in view" and "seen ago" stay current
  $("close-people").focus();
}

function closeSheet() {
  if ($("people-sheet").hidden) return;
  $("people-sheet").hidden = true;
  clearInterval(listTimer); listTimer = null;
  if (opener && opener.isConnected) opener.focus();
}

$("overlay-people")?.addEventListener("click", openSheet);
$("close-people")?.addEventListener("click", closeSheet);
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeSheet(); });

$("people-introduce")?.addEventListener("submit", (e) => {
  e.preventDefault();
  const name = $("people-name").value.trim();
  if (!name) return;
  if (send({ type: "introduce", name, relation: $("people-relation").value.trim() })) {
    $("people-name").value = ""; $("people-relation").value = "";
  } else $("people-reply").textContent = t("people-stream-off");
});

$("people-relearn")?.addEventListener("click", () => {
  if (window.BasirFront?.canEnrol()) { window.BasirFront.enrol(); closeSheet(); }
  else $("people-reply").textContent = t("people-relearn-front");
});

window.addEventListener("basir-stream-message", (event) => {
  const m = event.detail || {};
  if (m.type === "people_list") renderList(m);
  else if (m.type === "people_reply") {
    $("people-reply").textContent = m.message || "";
    vibrate(m.status === "introduced" || m.status === "forgotten" ? [25, 40, 25] : [60]);
  } else if (m.type === "session_ended") {
    for (const k of Object.keys(reports)) delete reports[k];
    show();
    const status = $("session-status");
    if (status) status.textContent = t("session-ended");
    vibrate([40, 40, 40]);
  }
});

$("session-end")?.addEventListener("click", () => {
  const status = $("session-status");
  if (!window.confirm(t("session-confirm"))) return;
  if (!send({ type: "end_session" }) && status) status.textContent = t("walk-stream");
});
