// Basir phone page: pair with the laptop, then stream colour (+ depth and pose with WebXR AR) over the wire protocol v2.
// While streaming: keep the screen on, reconnect after a Wi-Fi drop, lower the frame rate when the laptop
// falls behind or the phone runs hot, report battery and CPU load, record the session on the laptop
// (colour only from the camera, colour + depth + pose in AR), and offer to resume AR after the page
// was in the background. While streaming, the screen shows the camera with Basir's always-listening
// mic bubble at the bottom (phone/ask.js), told about the stream by a "basir-stream" window event.
// Language, spoken answers, hands-free, recording and the technical numbers live in one Settings panel,
// which moves into the stream overlay while streaming (WebXR's DOM overlay shows only that subtree).
// The interface follows the answer language: Arabic turns the page right-to-left (window.BasirI18n).
(() => {
  const $ = (id) => document.getElementById(id);
  const store = {
    get: (k) => { try { return localStorage.getItem(k); } catch (e) { return null; } },
    set: (k, v) => { try { localStorage.setItem(k, v); } catch (e) {} },
    del: (k) => { try { localStorage.removeItem(k); } catch (e) {} },
  };
  const AR_FPS = 5, CAMERA_FPS = 10, MIN_FPS = 1, CAMERA_MIN_FPS = 5, COLOUR_WIDTH = 640, DEPTH_WIDTH = 160, MAX_BUFFERED = 1 << 20;
  const RECONNECT_FOR_MS = 3 * 60 * 1000, STATUS_EVERY_MS = 10000, ADAPT_EVERY_MS = 2000;

  // ---- interface language: English, or Arabic right-to-left (phone/ask.js uses it too) ----
  const STRINGS = window.BasirStrings;  // phone/strings.js
  const uiLang = () => {
    const chosen = store.get("basir-ask-lang");
    if (chosen === "ar" || chosen === "en") return chosen;
    return (navigator.language || "en").toLowerCase().startsWith("ar") ? "ar" : "en";
  };
  const t = (key) => STRINGS[uiLang()][key] ?? STRINGS.en[key] ?? key;
  function applyLang() {
    const lang = uiLang();
    document.documentElement.lang = lang;
    document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";
    for (const el of document.querySelectorAll("[data-i18n]")) el.textContent = t(el.dataset.i18n);
    for (const el of document.querySelectorAll("[data-i18n-placeholder]")) el.placeholder = t(el.dataset.i18nPlaceholder);
    // what TalkBack reads, in the same language as the screen (docs/50)
    for (const el of document.querySelectorAll("[data-i18n-label]")) el.setAttribute("aria-label", t(el.dataset.i18nLabel));
    for (const el of document.querySelectorAll("[data-i18n-alt]")) el.alt = t(el.dataset.i18nAlt);
    if (!recording) $("record").textContent = t("record");
    if (mode) { setStreamText(reconnectStarted ? t("reconnecting") : statusLine()); $("mode-text").textContent = resumeAR ? t("ar-paused") : modeText(); }
    window.dispatchEvent(new Event("basir-lang"));  // the flip button and people.js relabel themselves
  }
  window.BasirI18n = { t, apply: () => applyLang(), lang: uiLang };

  // ---- keep the screen on while streaming or listening (phone/ask.js uses it too) ------
  const wake = {
    reasons: new Set(), lock: null,
    async update() {
      const want = this.reasons.size > 0 && document.visibilityState === "visible";
      if (want && !this.lock && navigator.wakeLock) {
        try {
          this.lock = await navigator.wakeLock.request("screen");
          this.lock.addEventListener("release", () => { this.lock = null; });
        } catch (e) { /* low battery mode or no permission: the screen may dim */ }
      } else if (!want && this.lock) { this.lock.release(); this.lock = null; }
    },
    hold(reason) { this.reasons.add(reason); this.update(); },
    release(reason) { this.reasons.delete(reason); this.update(); },
  };
  window.BasirWake = wake;

  // ---- spoken and felt warnings (docs/47) ---------------------------------------------
  // Basir's user may not see the screen, so the problems the screen shows are also said by the phone's own voice
  // (it works with the laptop gone) and felt as a vibration pattern of their own. Each is said once when its state
  // changes, never over Basir's own voice: it waits until Ask is idle. Muting Basir keeps only the vibration.
  const BUZZ = { "say-lost": [300, 100, 300], "say-back": [60], "say-battery": [200, 100, 200, 100, 200],
                 "say-hot": [500], "say-gave-up": [300, 100, 300, 100, 600] };
  let askState = "idle", pendingSay = null;
  window.addEventListener("basir-ask-state", (e) => {
    askState = e.detail.state;
    if (pendingSay && !["hearing", "thinking", "speaking"].includes(askState)) { const next = pendingSay; pendingSay = null; sayNow(next); }
  });
  function sayNow(text) {
    if (store.get("basir-ask-muted") === "1" || !("speechSynthesis" in window)) return;
    const u = new SpeechSynthesisUtterance(text);
    u.lang = uiLang() === "ar" ? "ar-EG" : "en-US";
    const voice = speechSynthesis.getVoices().find((v) => v.lang.toLowerCase().startsWith(u.lang.slice(0, 2)));
    if (voice) u.voice = voice;
    speechSynthesis.speak(u);
  }
  function warnAloud(key, values = {}) {
    let text = t(key);
    for (const [k, v] of Object.entries(values)) text = text.replace(`{${k}}`, v);
    try { navigator.vibrate?.(BUZZ[key] || [200]); } catch (e) { /* not supported */ }
    if (["hearing", "thinking", "speaking"].includes(askState)) pendingSay = text;  // said when Basir is done
    else sayNow(text);
  }
  // said without a buzz, after Basir's own voice (the scan's hints, docs/57)
  const say = (text) => { if (["hearing", "thinking", "speaking"].includes(askState)) pendingSay = text; else sayNow(text); };
  window.BasirWarn = { warnAloud, BUZZ, say };

  // ---- battery and CPU load (Chrome on Android) ----------------------------------------
  let battery = null, pressure = null, saidLow = false, saidHot = false;
  if (navigator.getBattery) navigator.getBattery().then((b) => { battery = b; showHealth(); b.addEventListener("levelchange", showHealth); b.addEventListener("chargingchange", showHealth); }).catch(() => {});
  if ("PressureObserver" in window) {
    try { new PressureObserver((records) => { pressure = records[records.length - 1].state; showHealth(); }).observe("cpu", { sampleInterval: 2000 }); } catch (e) { /* not allowed here */ }
  }
  function showHealth() {
    const low = battery && battery.level < 0.2 && !battery.charging;
    const hot = pressure === "serious" || pressure === "critical";
    $("battery").textContent = battery ? `${Math.round(battery.level * 100)}%${battery.charging ? " ⚡" : ""}` : "–";
    const warn = [low ? `Battery low (${Math.round(battery.level * 100)}%): plug the phone in for long sessions.` : "",
                  hot ? "The phone is working hard (hot): the frame rate is lowered." : ""].filter(Boolean).join(" ");
    for (const id of ["warn", "overlay-warn"]) { $(id).textContent = warn; $(id).hidden = !warn; }
    if (low && !saidLow) warnAloud("say-battery", { n: Math.round(battery.level * 100) });
    if (hot && !saidHot) warnAloud("say-hot");
    saidLow = Boolean(low); saidHot = hot;
  }

  const model = (navigator.userAgentData && navigator.userAgentData.platform) || (navigator.userAgent.match(/;\s*([^;)]+)\s+Build/) || [])[1] || "phone";
  let device = store.get("basir-device");
  if (!device) { device = `phone-${Math.random().toString(36).slice(2, 6)}`; store.set("basir-device", device); }
  $("who").textContent = `${model} · ${device}`;

  // ---- Settings panel ----------------------------------------------------------------
  let settingsOpener = null;
  function openSettings(e) {
    settingsOpener = e && e.currentTarget;
    $("settings").hidden = false;
    // colour-only phones: the one-time distance calibration (docs/32)
    $("calibration").hidden = mode !== "camera";
    if (mode === "camera" && ws && ws.readyState === 1) ws.send(JSON.stringify({ type: "calibration_status" }));
    $("close-settings").focus();
  }
  function closeSettings() {
    if ($("settings").hidden) return;
    $("settings").hidden = true;
    if (settingsOpener && settingsOpener.isConnected) settingsOpener.focus();
  }
  $("open-settings").addEventListener("click", openSettings);
  $("overlay-settings").addEventListener("click", openSettings);
  $("close-settings").addEventListener("click", closeSettings);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeSettings(); });
  // While streaming the panel has to be inside #overlay to be visible in AR; otherwise it belongs to the page.
  const placeSettings = (inOverlay) => (inOverlay ? $("overlay") : document.body).appendChild($("settings"));

  function show(id) {
    for (const s of ["connecting", "pairing", "ready", "streaming", "error", "building"]) $(`s-${s}`).hidden = s !== id;
  }
  function fail(text) { $("error-text").textContent = text; show("error"); $("s-ask").hidden = true; }

  // docs/57: while the laptop builds the scanned room, how far it is (GET /build every 3 s), then back to the camera
  let buildTimer = null;
  function building(text) {
    $("building-text").textContent = text || "";
    $("building-bar").value = 0;
    $("building-done").hidden = true;
    show("building"); $("s-ask").hidden = true;
    clearInterval(buildTimer);
    const poll = async () => {
      try {
        const b = await (await fetch("/build", { cache: "no-store" })).json();
        if (b.line) $("building-text").textContent = b.line;
        $("building-bar").value = b.percent || 0;
        if (b.state === "passed" || b.state === "failed") {
          clearInterval(buildTimer); buildTimer = null;
          $("building-done").hidden = false;
          try { navigator.vibrate?.(b.state === "passed" ? [40, 40, 120] : [80, 40, 80]); } catch (e) { /* none */ }
          if (b.state === "passed") sayNow(t("scan-ready"));
        }
      } catch (e) { /* the laptop is busy: next time */ }
    };
    poll(); buildTimer = setInterval(poll, 3000);
  }
  $("building-done").addEventListener("click", () => { clearInterval(buildTimer); buildTimer = null; ready(); });

  // ---- pairing ------------------------------------------------------------
  async function pairFlow() {
    if (store.get("basir-token")) return ready();
    show("connecting");
    let ask;
    try {
      const r = await fetch("/pair", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ device, label: model }) });
      if (!r.ok) throw new Error((await r.json()).detail || r.status);
      ask = await r.json();
    } catch (e) { return fail(`Could not ask the laptop to pair (${e.message}). Is Basir running there?`); }
    $("code").textContent = ask.code;
    show("pairing");
    while (true) {
      await new Promise((ok) => setTimeout(ok, 1000));
      let status;
      try { status = await (await fetch(`/pair/${ask.request_id}`)).json(); } catch (e) { continue; }
      if (status.status === "approved") { store.set("basir-token", status.token); return ready(); }
      if (status.status === "denied") return fail("The laptop denied this phone.");
      if (status.detail) return pairFlow();  // expired: ask again
    }
  }

  async function ready() {
    // docs/57: a room build has the laptop's GPU: show its progress, not the Start buttons, until it ends
    try {
      const b = await (await fetch("/build", { cache: "no-store" })).json();
      if (b.state === "running") return building(b.line);
    } catch (e) { /* an older laptop: no /build */ }
    show("ready");
    $("s-ask").hidden = false;  // asking works once paired, streaming or not (phone/ask.js)
    let ar = false;
    try { ar = !!(navigator.xr && await navigator.xr.isSessionSupported("immersive-ar")); } catch (e) {}
    // One primary Start: AR when the phone has it, the camera otherwise (and then no word about AR).
    $("start-ar").hidden = !ar;
    $("start-camera").className = ar ? "link" : "primary";
    $("start-camera").dataset.i18n = ar ? "camera-only" : "start";
    $("start-camera").textContent = t($("start-camera").dataset.i18n);
    $("ar-note").textContent = ar ? "AR needs Google Play Services for AR (ARCore). Depth needs a phone with the ARCore Depth API." : "This browser has no WebXR AR: colour only, depth estimated by the laptop.";
  }

  // ---- wire protocol v2 -------------------------------------------------------
  let ws = null, seq = 0, sent = 0, sentTimes = [], busy = false;
  const sentRotations = new Map();  // frame seq -> the gyroscope rotation sent with it (docs/39)
  let fps = AR_FPS, maxFps = AR_FPS, latency = null, mode = null, skipped = 0, encodeMs = null;
  let reconnectStarted = 0, reconnectTimer = null, adaptTimer = null, statusTimer = null;
  let recording = false, recSession = null, recWalk = null, recTimer = null;
  const streaming = () => !!(session || stream || resumeAR);

  function setStreamText(text) { if ($("overlay-text").textContent !== text) $("overlay-text").textContent = text; }
  // The one status line while streaming: plain words, and where the depth comes from.
  const statusLine = () => sensorsMsg || t(mode === "ar" && hasDepthMode ? "stream-depth" : "stream-laptop");

  function openSocket() {
    return new Promise((resolve, reject) => {
      // The token goes in the first message, never in the URL (URLs end up in server logs).
      const url = `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/stream/${encodeURIComponent(device)}`;
      const socket = new WebSocket(url);
      socket.binaryType = "arraybuffer";
      socket.onopen = () => { socket.send(JSON.stringify({ type: "auth", token: store.get("basir-token") || "" })); resolve(socket); };
      socket.onerror = () => reject(new Error("connection failed"));
      socket.onmessage = (e) => {
        const m = JSON.parse(e.data);
        if (m.latency_ms !== undefined) { latency = m.latency_ms; $("latency").textContent = Math.round(m.latency_ms); }
        if (m.type === "recording") onRecording(m);
        if (m.type === "calibration") onCalibration(m);
        if (m.type === "owner" || m.type === "owner_enrolled") onOwner(m);
        if (m.type === "calibration_progress") $("cal-status").textContent = `${t("cal-busy")} ${m.frames}/${m.of}`;
        // the guided walk (phone/walk.js) and the People sheet (phone/people.js) listen to their own replies
        if (["walks", "marked", "recording", "session_ended", "people_list", "people_reply", "scan", "scan_hint"].includes(m.type)) {
          window.dispatchEvent(new CustomEvent("basir-stream-message", { detail: m }));
        }
      };
      socket.onclose = (e) => {
        if (ws !== socket) return;
        ws = null;
        if (e.code === 1008) {
          stop();
          store.del("basir-token");
          return fail("The laptop no longer knows this phone, or its token expired. Tap Try again to pair it again.");
        }
        if (e.code === 1013 && /building/.test(e.reason || "")) { stop(); return building(t("scan-building-title")); }  // docs/57
        if (e.code === 4001) { stop(); return fail("This phone connected again from another tab or page, which took over the stream."); }
        if (!streaming()) { stop(); return fail(`The connection closed (${e.code}). Tap Try again.`); }
        reconnect();  // Wi-Fi dropped or the laptop restarted: keep the camera running and retry
      };
    });
  }

  function reconnect() {
    if (!reconnectStarted) { reconnectStarted = performance.now(); warnAloud("say-lost"); }
    if (performance.now() - reconnectStarted > RECONNECT_FOR_MS) {
      warnAloud("say-gave-up");
      stop(); return fail("Lost the laptop for 3 minutes. Check the Wi-Fi and tap Try again.");
    }
    const delay = Math.min(10000, 1000 * 2 ** Math.floor((performance.now() - reconnectStarted) / 15000));
    setStreamText(t("reconnecting"));
    $("mode-text").textContent = "Reconnecting to the laptop… (the camera keeps running)";
    clearTimeout(reconnectTimer);
    reconnectTimer = setTimeout(async () => {
      if (!streaming()) return;
      try {
        ws = await openSocket();
        reconnectStarted = 0;
        warnAloud("say-back");
        $("mode-text").textContent = modeText();
        setStreamText(statusLine());
        if (recording) ws.send(JSON.stringify({ type: "record", on: true, session: recSession, walk: recWalk || undefined }));  // resume the same folder
        sendStatus();
      } catch (e) { reconnect(); }
    }, delay);
  }

  // Lower the frame rate when the laptop falls behind, the upload backs up or the phone runs hot;
  // raise it again slowly when things are fine. In camera mode the laptop's tracker keeps only the newest frame,
  // so a busy GPU is no reason to slow down: fewer frames only make it lose its place (the 2026-12-10 walk fell to
  // 2 frames a second while questions ran). There only the upload and the phone's heat lower it, to 5 at least
  // unless the phone is hot.
  function adapt() {
    const buffered = ws ? ws.bufferedAmount : 0;
    const hot = pressure === "serious" || pressure === "critical";
    const slow = mode === "camera" ? false : latency !== null && latency > 600;
    const floor = mode === "camera" && !hot && buffered <= 256 * 1024 ? CAMERA_MIN_FPS : MIN_FPS;
    if (slow || buffered > 256 * 1024 || hot) fps = Math.max(floor, fps * 0.7);
    else if ((latency === null || latency < 300) && buffered < 64 * 1024) fps = Math.min(maxFps, fps + 0.5);
    $("fps-target").textContent = fps.toFixed(1);
  }

  let streamSince = 0, sensorsWarned = false, sensorsMsg = "";
  function sendStatus() {
    if (!ws || ws.readyState !== 1) return;
    ws.send(JSON.stringify({ type: "status", battery: battery ? battery.level : null, charging: battery ? battery.charging : null,
                             pressure, fps_target: Math.round(fps * 10) / 10, mode, skipped,
                             fps_sent: sentTimes.length / 2, encode_ms: encodeMs === null ? null : Math.round(encodeMs), encoder: encoderName(),
                             rotation_source: rotationSource, sensors }));
    // Camera mode without any motion sensor: say so on screen, once, with how to turn them on.
    if (mode === "camera" && rotationSource === "none" && !sensorsWarned && Date.now() - streamSince > 5000) {
      sensorsWarned = true;
      sensorsMsg = !sensorOn.gyro ? t("sensor-gyro-off-warning") : sensors.secure
        ? "Motion sensors are off: directions after a turn can't be trusted. Chrome: ⋮ → Site settings → Motion sensors → Allow, then reload."
        : "Motion sensors need a secure page: open the https:// address and reload.";
      setStreamText(statusLine());
    }
    if (sensorsMsg && rotationSource !== "none") { sensorsMsg = ""; setStreamText(statusLine()); }
  }

  function streamStarted(kind) {
    streamSince = Date.now(); sensorsWarned = false;
    mode = kind; maxFps = kind === "ar" ? AR_FPS : CAMERA_FPS; fps = maxFps; latency = null;
    wake.hold("stream");
    clearInterval(adaptTimer); clearInterval(statusTimer);
    adaptTimer = setInterval(adapt, ADAPT_EVERY_MS);
    statusTimer = setInterval(sendStatus, STATUS_EVERY_MS);
    sendStatus();
    adapt();
    $("record").hidden = false;
    setStreamText(statusLine());
    placeSettings(true);
    $("overlay").classList.toggle("camera", kind === "camera");
    if (kind === "camera") {  // docs/57: is this phone calibrated? (the laptop knows once its first frame arrived)
      for (const ms of [1500, 4000]) setTimeout(() => { if (ws && ws.readyState === 1 && mode === "camera") ws.send(JSON.stringify({ type: "calibration_status" })); }, ms);
    }
    setTimeout(startFront, 1500);  // docs/42: once the back camera runs
    $("overlay-flip").hidden = kind !== "camera";  // docs/43: AR owns the back camera
    $("overlay").hidden = false;
    window.dispatchEvent(new CustomEvent("basir-stream", { detail: { on: true, mode: kind } }));
  }

  // ---- depth calibration (colour-only): stand a measured distance from a wall, tap Measure ----
  $("cal-measure").addEventListener("click", () => {
    const distance = parseFloat($("cal-distance").value);
    if (!ws || ws.readyState !== 1 || !(distance > 0)) return;
    $("cal-measure").disabled = true;
    $("cal-status").textContent = t("cal-busy");
    ws.send(JSON.stringify({ type: "calibrate", distance_m: distance }));
  });
  // docs/57: a phone never calibrated must measure once before anything it streams is kept: the calibration
  // section moves onto a full-screen card (no skip) and back into Settings once the scale is saved
  function requireCalibration(on) {
    const card = $("cal-required"), section = $("calibration");
    if (on) { $("cal-required-slot").appendChild(section); section.hidden = false; card.hidden = false; $("cal-distance").focus(); }
    else if (!card.hidden) { $("calibration-home").after(section); section.hidden = mode !== "camera"; card.hidden = true; }
  }
  window.BasirCalibration = { require: () => requireCalibration(true), needed: () => !$("cal-required").hidden };
  function onCalibration(m) {
    if (m.required) { requireCalibration(true); return; }
    if (m.ok && m.scale && !$("cal-required").hidden) {
      requireCalibration(false);
      $("cal-status").textContent = t("cal-saved");
      sayNow(t("cal-saved"));
    }
    $("cal-measure").disabled = false;
    if (m.ok && m.scale) {
      const was = m.was !== undefined && m.was !== null ? ` (${t("cal-was")} ${Number(m.was).toFixed(2)})` : "";
      $("cal-status").textContent = `${t("cal-done")} ${Number(m.scale).toFixed(2)}${was}`;
    }
    else $("cal-status").textContent = m.why ? `${t("cal-fail")}: ${m.why}` : t("cal-none");
    try { navigator.vibrate?.(m.ok ? [40, 40, 120] : [80, 40, 80]); } catch (e) { /* not supported */ }
  }

  // ---- recording on the laptop, in the TUM layout (colour only, or colour + depth + pose) ---
  function toggleRecord() {
    if (!ws || ws.readyState !== 1) return;
    ws.send(JSON.stringify(recording ? { type: "record", on: false } : { type: "record", on: true }));
  }
  function onRecording(m) {
    recording = !!m.on;
    if (m.session && m.on) { recSession = m.session; recWalk = m.walk || null; }
    $("record").classList.toggle("on", recording);
    $("record").textContent = recording ? `${t("recording")} · ${m.frames || 0}` : t("record");
    $("rec-dot").hidden = !recording;
    let text = "";
    if (m.error) text = `Recording: ${m.error}`;
    else if (recording) text = `Recording ${m.session}: ${m.frames} frames${m.colour_only ? " (colour only)" : ""}, ${Math.round(m.seconds)} s${m.dropped ? `, ${m.dropped} dropped (laptop disk too slow)` : ""}`;
    else if (m.session) text = `Saved ${m.frames} frames to ${m.folder} on the laptop.`;
    $("rec-text").textContent = text; $("rec-text").hidden = !text;
    clearInterval(recTimer);
    if (recording) recTimer = setInterval(() => { if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: "record_status" })); }, 2000);
    else { recSession = null; recWalk = null; }
  }
  // For phone/walk.js (docs/40): send a control message on the stream socket, and what the stream is doing.
  window.BasirStream = {
    send(body) { if (!ws || ws.readyState !== 1) return false; ws.send(JSON.stringify(body)); return true; },
    streaming: () => streaming() && !!mode,
    recording: () => recording,
    session: () => recSession,
    end(text) { stop(); fail(text); },  // docs/57: the laptop took the GPU to build the room: stop, say when to return
    start: () => startCamera(),  // docs/57: Start scanning starts the camera itself
    connected: () => !!ws && ws.readyState === 1,
    building(text) { stop(); building(text); },  // docs/57: the room build's progress page
  };

  function message(header, jpeg, depth) {
    if (depth) header.jpeg_bytes = jpeg.byteLength;
    const head = new TextEncoder().encode(JSON.stringify(header));
    const out = new Uint8Array(4 + head.length + jpeg.byteLength + (depth ? depth.byteLength : 0));
    new DataView(out.buffer).setUint32(0, head.length, false);
    out.set(head, 4);
    out.set(new Uint8Array(jpeg), 4 + head.length);
    if (depth) out.set(new Uint8Array(depth.buffer), 4 + head.length + jpeg.byteLength);
    return out.buffer;
  }

  function send(header, jpeg, depth) {
    if (!ws || ws.readyState !== 1 || ws.bufferedAmount > MAX_BUFFERED) { skipped++; return; }
    if (header.rotation) {  // docs/39: the exact arrow turns by how far the phone turned since this frame
      sentRotations.set(seq, header.rotation);
      if (sentRotations.size > 200) sentRotations.delete(sentRotations.keys().next().value);
    }
    ws.send(message({ seq: seq++, timestamp: performance.now() / 1000, ...header }, jpeg, depth));
    sent++;
    const now = performance.now();
    sentTimes = sentTimes.filter((t) => now - t < 2000).concat(now);
    $("sent").textContent = sent;
    $("fps").textContent = (sentTimes.length / 2).toFixed(1);
  }

  const jpegOf = (canvas) => new Promise((ok) => canvas.toBlob((b) => b.arrayBuffer().then(ok), "image/jpeg", 0.7));

  // docs/55: the stream's JPEG on a thread of its own (encoder.js). Chrome encodes toBlob in the page's idle time:
  // with the preview drawing, the realme took 0.3-2.3 s a frame. Falls back to toBlob here where there is no
  // OffscreenCanvas or the worker fails three times.
  const ENCODER_TRIES = 3;
  let encoderFails = 0, encoderId = 0;
  const encoderWaits = new Map();
  const encoder = (() => {
    try { return "OffscreenCanvas" in window && "createImageBitmap" in window ? new Worker("/phone/encoder.js") : null; }
    catch (e) { return null; }
  })();
  const giveUpOnEncoder = (why) => {
    encoderFails = ENCODER_TRIES;
    for (const w of encoderWaits.values()) w.fail(new Error(why));
    encoderWaits.clear();
  };
  if (encoder) {
    encoder.onmessage = (ev) => {
      const w = encoderWaits.get(ev.data.id);
      if (!w) return;
      encoderWaits.delete(ev.data.id);
      if (ev.data.error) w.fail(new Error(ev.data.error)); else w.ok(ev.data.jpeg);
    };
    encoder.onerror = () => giveUpOnEncoder("encoder worker failed");
  }
  const encoderName = () => (encoder && encoderFails < ENCODER_TRIES ? "worker" : "page");
  async function jpegOfVideo(video, width, height, canvas) {
    if (encoderName() === "worker") {
      try {
        const bitmap = await createImageBitmap(video, { resizeWidth: width, resizeHeight: height, resizeQuality: "medium" });
        const id = encoderId++;
        return await new Promise((ok, fail) => {
          encoderWaits.set(id, { ok, fail });
          setTimeout(() => { if (encoderWaits.delete(id)) fail(new Error("encoder took over 3 s")); }, 3000);
          encoder.postMessage({ id, bitmap, quality: 0.7 }, [bitmap]);
        });
      } catch (e) { encoderFails += 1; }
    }
    canvas.width = width; canvas.height = height;
    canvas.getContext("2d").drawImage(video, 0, 0, width, height);
    return jpegOf(canvas);
  }

  // ---- gravity (docs/32): which way is up in the camera picture, so the laptop never has to assume the phone
  // was held level. accelerationIncludingGravity points up at rest (device axes: x right, y to the top, z out of
  // the screen); turned by the screen rotation, then into OpenCV camera axes (x right, y down, z out of the back).
  let gravity = null, gSmooth = null;
  // What the motion sensors do, sent with each status (docs/38): a walk with none of them gives rough directions.
  const sensors = { secure: window.isSecureContext, motion_events: 0, rate: false, accel: false, linear: false, sensor_error: null, off: [] };
  // Settings → Phone sensors: each one can be turned off (basir-sensor-<name> = "0"); on by default. Off means it
  // is not read and not sent: the laptop then works as with a phone that has none (rough directions after a turn).
  const SENSOR_NAMES = ["gyro", "gravity", "motion"];
  const sensorOn = Object.fromEntries(SENSOR_NAMES.map((n) => [n, store.get(`basir-sensor-${n}`) !== "0"]));
  const sensorsOff = () => SENSOR_NAMES.filter((n) => !sensorOn[n]);
  sensors.off = sensorsOff();
  // docs/55: the mean acceleration (m/s², gravity removed, camera axes) since the last frame, sent with the next one
  let accelSum = [0, 0, 0], accelCount = 0;
  const takeAccel = () => {
    if (!accelCount) return null;
    const a = accelSum.map((v) => Math.round(v / accelCount * 1e3) / 1e3);
    accelSum = [0, 0, 0]; accelCount = 0;
    return a.every((v) => Number.isFinite(v) && Math.abs(v) < 50) ? a : null;
  };
  window.addEventListener("devicemotion", (ev) => {
    sensors.motion_events += 1;
    sensors.rate = sensors.rate || !!(ev.rotationRate && ev.rotationRate.alpha != null);
    sensors.accel = sensors.accel || !!(ev.accelerationIncludingGravity && ev.accelerationIncludingGravity.x != null);
    const m = ev.acceleration;  // docs/55: without gravity, for how far the phone moved while tracking was lost
    if (m && m.x != null && sensorOn.motion) {
      const ta = ((screen.orientation && screen.orientation.angle) || window.orientation || 0) * Math.PI / 180;
      const mx = m.x * Math.cos(ta) - m.y * Math.sin(ta), my = m.x * Math.sin(ta) + m.y * Math.cos(ta);
      accelSum[0] += mx; accelSum[1] -= my; accelSum[2] -= m.z; accelCount += 1;  // camera axes, like gravity
      sensors.linear = true;
    }
    const a = ev.accelerationIncludingGravity;
    if (!a || a.x == null || !sensorOn.gravity) return;
    gSmooth = gSmooth ? gSmooth.map((v, i) => 0.85 * v + 0.15 * [a.x, a.y, a.z][i]) : [a.x, a.y, a.z];
    const n = Math.hypot(...gSmooth);
    if (n < 5 || n > 15) return;  // shaking or falling: no clean gravity now
    const th = ((screen.orientation && screen.orientation.angle) || window.orientation || 0) * Math.PI / 180;
    const [x, y, z] = gSmooth.map((v) => v / n);
    const xs = x * Math.cos(th) - y * Math.sin(th), ys = x * Math.sin(th) + y * Math.cos(th);
    gravity = [xs, -ys, -z].map((v) => Math.round(v * 1e4) / 1e4);
  });
  // ---- rotation (docs/32): how the phone is turned, from its gyroscope, so the laptop knows how far it turned while
  // its tracker was lost. A unit quaternion [x, y, z, w] of the screen's axes in a reference frame of the phone's
  // own; only differences between two frames are used. RelativeOrientationSensor where Chrome allows it, else the
  // gyroscope's rotation rate from devicemotion, integrated here.
  let rotation = null, rotationSource = "none", qInt = [0, 0, 0, 1], lastMotion = null, orientationSensor = null;

  // Settings → Phone sensors (see sensorOn above): turn one on or off now; the next frame and status follow.
  function setSensor(name, on) {
    sensorOn[name] = !!on;
    store.set(`basir-sensor-${name}`, on ? "1" : "0");
    sensors.off = sensorsOff();
    if (name === "gyro") {
      if (!on) { rotation = null; rotationSource = "none"; lastMotion = null; }
      try { if (orientationSensor) on ? orientationSensor.start() : orientationSensor.stop(); } catch (e) { /* refused */ }
      sensorsWarned = false;
    }
    if (name === "gravity" && !on) { gravity = null; gSmooth = null; }
    if (name === "motion" && !on) { accelSum = [0, 0, 0]; accelCount = 0; }
    showSensors();
    sendStatus();
  }
  function showSensors() {
    const working = { gyro: rotationSource !== "none", gravity: gravity !== null, motion: sensors.linear };
    for (const n of SENSOR_NAMES) {
      const b = $(`sensor-${n}`);
      if (!b) continue;
      b.textContent = `${t(`sensor-${n}`)}: ${t(sensorOn[n] ? "on" : "off")}`;
      b.classList.toggle("on", sensorOn[n]);
      b.setAttribute("aria-pressed", String(sensorOn[n]));
      $(`sensor-${n}-state`).textContent = !sensorOn[n] ? t("sensor-off") : (working[n] ? t("sensor-working") : t("sensor-none"));
    }
  }
  for (const n of SENSOR_NAMES) $(`sensor-${n}`)?.addEventListener("click", () => setSensor(n, !sensorOn[n]));
  showSensors();
  setInterval(showSensors, 2000);  // "working" once readings come in
  window.BasirSensors = { set: setSensor, on: (n) => sensorOn[n], off: sensorsOff };
  const qmul = (a, b) => [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
  const qround = (q) => { const n = Math.hypot(...q) || 1; return q.map((v) => Math.round(v / n * 1e5) / 1e5); };
  try {
    if ("RelativeOrientationSensor" in window) {
      const sensor = new RelativeOrientationSensor({ frequency: 30, referenceFrame: "screen" });
      orientationSensor = sensor;
      sensor.addEventListener("reading", () => { if (sensor.quaternion && sensorOn.gyro) { rotation = qround(sensor.quaternion); rotationSource = "sensor"; } });
      sensor.addEventListener("error", (ev) => {
        sensors.sensor_error = (ev.error && (ev.error.name || ev.error.message)) || "error";
        if (rotationSource === "sensor") rotationSource = "none";
        rotation = null;
      });
      if (sensorOn.gyro) sensor.start();
    } else sensors.sensor_error = "not in this browser";
  } catch (e) { sensors.sensor_error = e.name || String(e); /* not allowed here: the rotation rate below */ }
  window.addEventListener("devicemotion", (ev) => {
    if (!sensorOn.gyro) { lastMotion = null; return; }
    if (rotationSource === "sensor") return;
    const r = ev.rotationRate;
    const now = performance.now();
    if (!r || r.alpha == null || lastMotion === null) { lastMotion = now; return; }
    const dt = Math.min(0.1, (now - lastMotion) / 1000);
    lastMotion = now;
    // degrees/s about the device's z (alpha), x (beta) and y (gamma) axes, turned into the screen's axes
    const th = ((screen.orientation && screen.orientation.angle) || window.orientation || 0) * Math.PI / 180;
    const wx = r.beta * Math.cos(th) - r.gamma * Math.sin(th), wy = r.beta * Math.sin(th) + r.gamma * Math.cos(th);
    const w = [wx, wy, r.alpha].map((v) => v * Math.PI / 180);
    const angle = Math.hypot(...w) * dt;
    if (angle > 1e-9) {
      const s = Math.sin(angle / 2) / (Math.hypot(...w) || 1);
      qInt = qmul(qInt, [w[0] * s, w[1] * s, w[2] * s, Math.cos(angle / 2)]);
    }
    rotation = qround(qInt);
    rotationSource = "gyroscope";
  });

  // docs/39: what ask.js needs to turn the exact arrow between the laptop's answers, at screen rate: the rotation
  // now, the one sent with a frame, and which way is up in screen axes (x right, y up, z out of the screen).
  window.basirPose = {
    rotation: () => rotation,
    at: (s) => sentRotations.get(s) || null,
    up: () => (gravity ? [gravity[0], -gravity[1], -gravity[2]] : [0, 1, 0]),
    source: () => rotationSource,
    askMotion: () => askMotion(),
  };

  async function askMotion() {  // iOS asks first; Android allows it
    try { if (typeof DeviceMotionEvent !== "undefined" && DeviceMotionEvent.requestPermission) await DeviceMotionEvent.requestPermission(); } catch (e) { /* refused: no gravity */ }
  }

  // ---- camera only (any browser) ----------------------------------------------
  let stream = null, timer = null, resumeAR = false, hasDepthMode = false;
  const modeText = () => (mode === "ar" ? `AR: colour${hasDepthMode ? ", depth" : ""} and position.` : "Camera: colour only; depth estimated by the laptop.");
  // Open the back or the front camera. Android often refuses the other camera for a moment right after one was
  // stopped (NotReadableError / AbortError): try again a few times; a front camera not labelled exactly "user" is
  // still found on the last try. A refused permission is final.
  const CAMERA_TRIES = 4, CAMERA_RETRY_MS = 350;
  async function openFacing(which) {
    const size = { width: { ideal: 640 }, height: { ideal: 480 } };
    let last = null;
    for (let i = 0; i < CAMERA_TRIES; i++) {
      const facingMode = which === "front" ? (i < CAMERA_TRIES - 1 ? { exact: "user" } : { ideal: "user" }) : "environment";
      try {
        return await navigator.mediaDevices.getUserMedia({ video: { facingMode, ...size }, audio: false });
      } catch (e) {
        last = e;
        if (e && (e.name === "NotAllowedError" || e.name === "SecurityError")) break;
        await new Promise((ok) => setTimeout(ok, CAMERA_RETRY_MS));
      }
    }
    throw last || new Error("no camera");
  }
  const openCamera = () => openFacing("back");

  // Show a camera stream on the screen's video: `srcObject` set once (setting it again reloads the element, which
  // then stays paused and black: the flip bug of 2026-12-14), played, and waited for until frames really arrive.
  async function showStream(video, s) {
    if (video.srcObject !== s) video.srcObject = s;
    try { await video.play(); } catch (e) { /* autoplay refused: retried below */ }
    const end = performance.now() + 2500;
    while (performance.now() < end && (!video.videoWidth || video.paused)) {
      if (video.paused) { try { await video.play(); } catch (e) { /* not yet */ } }
      await new Promise((ok) => setTimeout(ok, 50));
    }
    return !!video.videoWidth && !video.paused;
  }
  async function startCamera() {
    try {
      askMotion();
      stream = await openCamera();
      if (!ws) ws = await openSocket();
    } catch (e) { return fail(`Could not start the camera (${e.message}).`); }
    const video = $("video");
    video.hidden = false; await showStream(video, stream);
    // docs/55: up to two encodes in flight (on the encoder worker, else two canvases here), so a slow encode runs
    // while the next frame is taken; each capture is timed from the last one's start, not from its encode's end
    const canvases = [document.createElement("canvas"), document.createElement("canvas")];
    let encoding = 0, nextCanvas = 0;
    mode = "camera";
    $("mode-text").textContent = modeText();
    $("depth").textContent = "none";
    show("streaming");
    streamStarted("camera");
    let captured = 0, lastSentOrder = -1;
    const tick = async () => {
      if (!stream) return;
      const started = performance.now();
      if (!busy && !front.switching && video.videoWidth && facing === "front") {
        // docs/43: flipped: the front camera's pictures go to the face check only, FRONT_HZ a second
        if (performance.now() - frontSentAt >= 1000 / FRONT_HZ) {
          busy = true; frontSentAt = performance.now();
          await sendFront(video, front.enrolFrames);
          busy = false;
        }
      } else if (!busy && !front.switching && video.videoWidth && encoding < canvases.length) {
        const canvas = canvases[nextCanvas]; nextCanvas = (nextCanvas + 1) % canvases.length;
        const turn = rotation, accel = takeAccel();  // read at capture, before the encode
        // the capture time, not the send time: the turn and the acceleration belong to this moment
        const header = { timestamp: started / 1000, ...(gravity ? { gravity } : {}), ...(turn ? { rotation: turn } : {}),
                         ...(accel ? { accel } : {}) };
        const order = captured++;
        encoding++;
        const encodeStart = performance.now();
        const height = Math.round(COLOUR_WIDTH * video.videoHeight / video.videoWidth);
        jpegOfVideo(video, COLOUR_WIDTH, height, canvas).then((jpeg) => {
          encoding--;
          const took = performance.now() - encodeStart;
          encodeMs = encodeMs === null ? took : 0.8 * encodeMs + 0.2 * took;
          if (order > lastSentOrder) { lastSentOrder = order; send(header, jpeg, null); }  // never out of order
        });
      }
      timer = setTimeout(tick, Math.max(0, 1000 / fps - (performance.now() - started)));
    };
    tick();
  }

  // The camera track usually ends while the page is in the background: reopen it on return.
  async function restoreCamera() {
    const track = stream && stream.getVideoTracks()[0];
    if (!track || track.readyState !== "ended") return;
    try {
      stream = await openFacing(facing);
      await showStream($("video"), stream);
    } catch (e) { stop(); fail(`Could not reopen the camera (${e.message}).`); }
  }

  // ---- front camera for faces (docs/42) -----------------------------------------
  // The selfie camera's frames go to the laptop's face check only (header `camera: "front"`): never mapped,
  // remembered or recorded. Both cameras at once when the phone allows it. A phone that runs one camera at a time
  // ("flip" mode, 2026-12-14) never switches by itself: the front camera runs only when the user presses Flip, or
  // for one look when they ask to learn their face. (The old automatic look every 8 s made the picture switch back
  // and forth, about 4 s each time on the realme.)
  // The first time, Basir learns the owner's face (frames marked `enrol`), so it never asks about the holder.
  const FRONT_HZ = 2, ENROL_WAIT_MS = 2500, ENROL_MS = 4000;
  const front = { want: localStorage.getItem("basir-front") === "1", mode: null, stream: null, video: null, canvas: null,
    timer: null, switching: false, seq: 0, enrolling: false, enrolFrames: false };
  const pause = (ms) => new Promise((ok) => setTimeout(ok, ms));
  const openFront = () => openFacing("front");
  const setFrontStatus = (key) => { $("front-status").textContent = key ? t(key) : ""; };

  async function frontVideo(s) {
    if (!front.video) front.video = Object.assign(document.createElement("video"), { muted: true, playsInline: true });
    front.video.srcObject = s;
    await front.video.play();
    const end = performance.now() + 1500;
    while (!front.video.videoWidth && performance.now() < end) await pause(50);
    return front.video.videoWidth ? front.video : null;
  }

  function lit(v) {  // a second camera the phone refuses often gives black frames
    const c = document.createElement("canvas"); c.width = 32; c.height = 24;
    const g = c.getContext("2d"); g.drawImage(v, 0, 0, 32, 24);
    const d = g.getImageData(0, 0, 32, 24).data;
    let sum = 0;
    for (let i = 0; i < d.length; i += 4) sum += d[i] + d[i + 1] + d[i + 2];
    return sum / (d.length / 4) / 3 > 8;
  }

  async function sendFront(v, enrol) {
    if (!ws || ws.readyState !== 1 || ws.bufferedAmount > MAX_BUFFERED || !v.videoWidth) return;
    const c = front.canvas || (front.canvas = document.createElement("canvas"));
    c.width = COLOUR_WIDTH; c.height = Math.round(COLOUR_WIDTH * v.videoHeight / v.videoWidth);
    c.getContext("2d").drawImage(v, 0, 0, c.width, c.height);
    const jpeg = await jpegOf(c);
    if (!ws || ws.readyState !== 1) return;
    ws.send(message({ seq: front.seq++, timestamp: performance.now() / 1000, camera: "front", ...(enrol ? { enrol: true } : {}),
      ...(gravity ? { gravity } : {}), ...(rotation ? { rotation } : {}) }, jpeg, null));  // the laptop turns its pose by it
  }

  const backLive = () => mode === "ar" || !!(stream && stream.getVideoTracks()[0]?.readyState === "live");

  async function startFront() {
    if (!front.want || front.mode || !mode) return;
    setFrontStatus("front-starting");
    let s = null;
    try {
      const back = $("video"), before = back.currentTime;
      s = await openFront();
      const v = await frontVideo(s);
      await pause(800);
      if (v && lit(v) && backLive() && (mode === "ar" || back.currentTime > before)) {
        front.stream = s; front.mode = "both";
        front.timer = setInterval(() => { if (front.video && facing === "back") sendFront(front.video, front.enrolFrames); }, 1000 / FRONT_HZ);
      } else throw new Error("one camera at a time");
    } catch (e) {
      if (s && front.mode !== "both") s.getTracks().forEach((tr) => tr.stop());
      if (mode === "camera" && !backLive()) await restoreCamera();
      if (mode !== "camera") { setFrontStatus("front-ar"); return; }
      front.mode = "flip";  // no automatic looks: Flip (or Learn my face) opens the front camera
    }
    setFrontStatus(front.mode === "both" ? "front-both" : "front-flip");
    $("front-enrol").hidden = false;
    // answered with {"type": "owner", "enrolled"}: learn it if not. In flip mode the face is learnt at the first flip.
    if (front.mode === "both" || facing === "front") window.BasirStream.send({ type: "owner" });
  }

  // One camera at a time, only when the user asks to learn their face from the back camera: stop the back camera,
  // look with the front one for `ms`, then reopen the back one. Marked `look`, so the laptop does not greet.
  async function peek(ms, enrol) {
    if (front.switching || mode !== "camera" || !stream) return;
    front.switching = true;
    let s = null;
    for (let i = 0; busy && i < 50; i++) await pause(20);
    try {
      window.BasirStream.send({ type: "camera", facing: "front", look: true });  // docs/43: the tracker pauses
      stream.getTracks().forEach((tr) => tr.stop());
      s = await openFront();
      const v = await frontVideo(s);
      const end = performance.now() + ms;
      while (v && performance.now() < end && mode === "camera") {
        await sendFront(v, enrol);
        await pause(1000 / (enrol ? 4 : FRONT_HZ));
      }
    } catch (e) { /* the front camera refused this time: try again at the next turn */ }
    finally {
      if (s) s.getTracks().forEach((tr) => tr.stop());
      if (mode === "camera") {
        try { stream = await openCamera(); await showStream($("video"), stream); }
        catch (e) { stop(); fail(`Could not reopen the camera (${e.message}).`); }
        window.BasirStream.send({ type: "camera", facing: "back", look: true });
      }
      front.switching = false;
    }
  }

  async function enrolOwner() {
    if ((!front.mode && facing !== "front") || front.enrolling) return;
    front.enrolling = true;
    setFrontStatus("owner-learning");
    window.BasirStream.send({ type: "enrol_owner", start: true });  // Basir says to hold the phone up
    await pause(ENROL_WAIT_MS);
    if (facing === "front" || front.mode === "both") { front.enrolFrames = true; await pause(ENROL_MS); front.enrolFrames = false; }
    else if (front.mode === "flip") await peek(ENROL_MS, true);  // the user asked: one look
    front.enrolling = false;
    window.BasirStream.send({ type: "enrol_owner", done: true });
  }

  function onOwner(m) {
    if (m.type === "owner" && m.people && !m.enrolled) enrolOwner();
    if (m.type === "owner_enrolled") setFrontStatus(m.ok ? "owner-ok" : "owner-failed");
  }

  function stopFront() {
    clearInterval(front.timer); front.timer = null;
    if (front.stream) front.stream.getTracks().forEach((tr) => tr.stop());
    front.stream = null; front.mode = null; front.enrolling = false; front.enrolFrames = false;
    $("front-enrol").hidden = true;
    setFrontStatus(front.want ? "" : "front-off");
  }

  $("front-use").checked = front.want;
  $("front-use").addEventListener("change", (ev) => {
    front.want = ev.target.checked;
    localStorage.setItem("basir-front", front.want ? "1" : "0");
    if (front.want) startFront(); else stopFront();
  });
  $("front-enrol").addEventListener("click", enrolOwner);

  // ---- the flip button (docs/43) --------------------------------------------------
  // Camera mode only: the front camera streams instead of the back one, to the face check only. The laptop pauses
  // the back camera's tracking and keeps the phone's pose turning with the gyroscope, so a face seen meanwhile gets a
  // place, directions stay right, and the back camera resumes in the same space when you flip back.
  let facing = "back", frontSentAt = 0;

  // The flip button, the top-bar badge and the mirrored selfie view follow `facing`.
  function applyFacing() {
    const front = facing === "front";
    $("video").classList.toggle("front", front);
    const b = $("overlay-flip");
    b.setAttribute("aria-pressed", String(front));
    b.querySelector(".label").textContent = t(front ? "flip-back" : "flip-front");
    $("front-badge").hidden = !front;
    window.dispatchEvent(new CustomEvent("basir-facing", { detail: { facing } }));
  }

  async function flip() {
    if (mode !== "camera" || front.switching || !stream) return;
    const toFront = facing === "back";
    const button = $("overlay-flip");
    front.switching = true;  // the tick and the automatic look wait
    button.disabled = true; button.classList.add("busy");
    try {
      for (let i = 0; busy && i < 50; i++) await pause(20);  // a back frame being encoded goes out before "front"
      if (toFront) window.BasirStream.send({ type: "camera", facing: "front" });  // the tracker pauses, not lost
      stream.getTracks().forEach((tr) => tr.stop());  // most phones open one camera at a time
      let next = toFront ? "front" : "back", s = null;
      try {
        s = await openFacing(next);
      } catch (e) {
        next = facing;  // stay where we were
        try { s = await openFacing(next); } catch (e2) { stop(); fail(`Could not reopen the camera (${e2.message}).`); return; }
        setStreamText(t("flip-failed"));
      }
      stream = s; facing = next;
      if (!(await showStream($("video"), stream))) setStreamText(t("flip-failed"));
      window.BasirStream.send({ type: "camera", facing });
      applyFacing();
      if (facing === "front") window.BasirStream.send({ type: "owner" });  // learn the owner's face if not yet
    } finally {
      front.switching = false;
      button.disabled = false; button.classList.remove("busy");
    }
  }
  $("overlay-flip").addEventListener("click", flip);
  window.addEventListener("basir-lang", applyFacing);
  // people.js (the People sheet): which camera streams, and "Learn my face again"
  // canEnrol: "both", or "flip" (one look with the front camera), or already on the front camera
  window.BasirFront = { facing: () => facing, canEnrol: () => !!front.mode || facing === "front", enrol: () => enrolOwner() };

  // ---- WebXR AR: colour (camera-access), depth (depth-sensing), pose -------------
  let session = null;
  const VERT = "attribute vec2 p; varying vec2 uv; void main() { uv = p * 0.5 + 0.5; gl_Position = vec4(p, 0.0, 1.0); }";
  const FRAG = "precision mediump float; varying vec2 uv; uniform sampler2D t; void main() { gl_FragColor = texture2D(t, vec2(uv.x, 1.0 - uv.y)); }";

  function program(gl) {
    const make = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; };
    const prog = gl.createProgram();
    gl.attachShader(prog, make(gl.VERTEX_SHADER, VERT)); gl.attachShader(prog, make(gl.FRAGMENT_SHADER, FRAG));
    gl.linkProgram(prog);
    const buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    return { prog, buffer, loc: gl.getAttribLocation(prog, "p") };
  }

  function readColour(gl, glp, texture, width, height, target) {
    if (!target.fb || target.w !== width || target.h !== height) {
      target.tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, target.tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      target.fb = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, target.fb);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, target.tex, 0);
      Object.assign(target, { w: width, h: height, pixels: new Uint8ClampedArray(width * height * 4) });
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.fb);
    gl.viewport(0, 0, width, height);
    gl.useProgram(glp.prog);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.bindBuffer(gl.ARRAY_BUFFER, glp.buffer);
    gl.enableVertexAttribArray(glp.loc);
    gl.vertexAttribPointer(glp.loc, 2, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, target.pixels);
    return new ImageData(target.pixels, width, height);
  }

  // ---- Phase 4 guidance: draw the target where it is right now (phone/ask.js sets window.BasirGuide) ----
  // The target's position is in this AR session's world (the frames' poses), so the phone projects it itself
  // every animation frame: no lag, no server work. The mask polygon comes in sent-frame pixels.
  function drawGuide(view) {
    const canvas = $("guide-canvas"), g = window.BasirGuide;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1, W = innerWidth * dpr, H = innerHeight * dpr;
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, W, H);
    if (!g || !g.target) return;
    const [x, y, z] = g.target, m = view.transform.inverse.matrix, p = view.projectionMatrix;
    const vx = m[0] * x + m[4] * y + m[8] * z + m[12], vy = m[1] * x + m[5] * y + m[9] * z + m[13];
    const vz = m[2] * x + m[6] * y + m[10] * z + m[14];
    const cx = p[0] * vx + p[8] * vz, cy = p[5] * vy + p[9] * vz, cw = -vz;  // perspective: w = -z_view
    const front = vz < 0;
    const sx = (cx / cw + 1) / 2 * W, sy = (1 - cy / cw) / 2 * H;
    const found = g.mask && performance.now() - g.mask.at < 3000;
    if (found && g.mask.polygon.length >= 3) {
      const [fw, fh] = g.mask.size;
      ctx.beginPath();
      g.mask.polygon.forEach(([px, py], i) => (i ? ctx.lineTo(px / fw * W, py / fh * H) : ctx.moveTo(px / fw * W, py / fh * H)));
      ctx.closePath();
      ctx.fillStyle = "rgba(34,197,94,.35)"; ctx.fill();
      ctx.lineWidth = 4 * dpr; ctx.strokeStyle = "#22c55e"; ctx.stroke();
    }
    const margin = 40 * dpr;
    if (front && sx > margin && sx < W - margin && sy > margin && sy < H - margin) {
      ctx.beginPath(); ctx.arc(sx, sy, 28 * dpr, 0, 2 * Math.PI);
      ctx.lineWidth = 5 * dpr; ctx.strokeStyle = found ? "#22c55e" : "#facc15"; ctx.stroke();
      return;
    }
    // Off screen (or behind): an arrow at the edge, pointing the way to turn.
    let dx = (front ? 1 : -1) * (sx - W / 2), dy = (front ? 1 : -1) * (sy - H / 2);
    if (!front && Math.abs(dx) < 1) dx = 1;
    const k = Math.min((W / 2 - margin) / Math.abs(dx || 1), (H / 2 - margin) / Math.abs(dy || 1));
    const ex = W / 2 + dx * k, ey = H / 2 + dy * k, a = Math.atan2(dy, dx);
    ctx.save(); ctx.translate(ex, ey); ctx.rotate(a);
    ctx.beginPath(); ctx.moveTo(24 * dpr, 0); ctx.lineTo(-16 * dpr, -18 * dpr); ctx.lineTo(-16 * dpr, 18 * dpr); ctx.closePath();
    ctx.fillStyle = "#facc15"; ctx.fill(); ctx.restore();
  }

  function intrinsics(p, width, height) {  // WebXR projection (column-major) -> pinhole, OpenCV image axes
    return { fx: p[0] * width / 2, fy: p[5] * height / 2, cx: (1 - p[8]) * width / 2, cy: (1 + p[9]) * height / 2, width, height };
  }

  function poseCv(m) {  // camera->world, WebXR camera (x right, y up, -z forward) -> OpenCV camera (y down, z forward), row-major
    const s = [1, -1, -1, 1], out = [];
    for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) out.push(m[c * 4 + r] * s[c]);
    return out;
  }

  function depthGrid(info, width, height) {  // metres -> uint16 mm, sampled on a view-aligned grid
    const out = new Uint16Array(width * height);
    for (let j = 0; j < height; j++) for (let i = 0; i < width; i++) {
      const d = info.getDepthInMeters((i + 0.5) / width, (j + 0.5) / height);
      out[j * width + i] = d > 0 && d < 65 ? Math.round(d * 1000) : 0;
    }
    return out;
  }

  // Every AR start opens a new "local" space with a new origin: name it, so the laptop never compares positions
  // from before a pause with positions after it (each origin gets its own memory session, docs/35).
  const pageTag = Math.random().toString(36).slice(2, 8);
  let arOrigin = 0, arWorld = null;
  async function startAR() {
    try {
      session = await navigator.xr.requestSession("immersive-ar", {
        requiredFeatures: ["local"],
        optionalFeatures: ["depth-sensing", "camera-access", "dom-overlay"],
        depthSensing: { usagePreference: ["cpu-optimized"], dataFormatPreference: ["luminance-alpha", "float32"] },
        domOverlay: { root: $("overlay") },
      });
      if (!ws) ws = await openSocket();
    } catch (e) { if (session) session.end(); return fail(`Could not start AR (${e.message}).`); }
    resumeAR = false;
    $("resume").hidden = true;
    $("overlay").hidden = false;
    const canvas = document.createElement("canvas");
    const gl = canvas.getContext("webgl", { xrCompatible: true });
    await gl.makeXRCompatible();
    session.updateRenderState({ baseLayer: new XRWebGLLayer(session, gl) });
    const space = await session.requestReferenceSpace("local");
    arWorld = `xr_${pageTag}_${++arOrigin}`;
    const binding = typeof XRWebGLBinding === "function" ? new XRWebGLBinding(session, gl) : null;
    const glp = program(gl), target = {}, out = document.createElement("canvas");
    const hasDepth = (session.enabledFeatures || []).includes("depth-sensing");
    hasDepthMode = hasDepth;
    mode = "ar";
    $("mode-text").textContent = modeText();
    $("depth").textContent = hasDepth ? "on" : "off";
    show("streaming");
    if (recording === false) onRecording({ on: false });
    streamStarted("ar");
    let last = 0;
    session.addEventListener("end", () => {
      session = null;
      $("overlay").hidden = true;
      if (!ws && !reconnectTimer) return;  // stop() ended it
      if (document.visibilityState === "hidden" || performance.now() - hiddenAt < 3000) {
        // Android ends AR when the page goes to the background; keep the connection (and the
        // recording) and offer to resume: starting AR again needs a tap.
        resumeAR = true;
        $("resume").hidden = false;
        $("mode-text").textContent = t("ar-paused");
        return;
      }
      stop();
    });
    session.requestAnimationFrame(function onFrame(time, frame) {
      if (!session) return;
      session.requestAnimationFrame(onFrame);
      const pose = frame.getViewerPose(space);
      if (pose) drawGuide(pose.views[0]);
      if (!pose || busy || time - last < 1000 / fps) return;
      const view = pose.views[0];
      if (!view.camera || !binding) return;
      last = time; busy = true;
      const w = COLOUR_WIDTH, h = Math.round(COLOUR_WIDTH * view.camera.height / view.camera.width);
      const image = readColour(gl, glp, binding.getCameraImage(view.camera), w, h, target);
      gl.bindFramebuffer(gl.FRAMEBUFFER, session.renderState.baseLayer.framebuffer);
      let depth = null, depthMeta = null;
      if (hasDepth) {
        try {
          const info = frame.getDepthInformation(view);
          if (info) {
            const dh = Math.round(DEPTH_WIDTH * h / w);
            depth = depthGrid(info, DEPTH_WIDTH, dh);
            depthMeta = { width: DEPTH_WIDTH, height: dh, scale: 0.001 };
          }
        } catch (e) { /* depth not ready yet */ }
      }
      const header = { pose: poseCv(view.transform.matrix), intrinsics: intrinsics(view.projectionMatrix, w, h), depth: depthMeta, world: arWorld };
      out.width = w; out.height = h;
      out.getContext("2d").putImageData(image, 0, 0);
      jpegOf(out).then((jpeg) => { send(header, jpeg, depth); busy = false; });
    });
  }

  function stop() {
    requireCalibration(false);
    const socket = ws; ws = null;
    if (socket) {
      // docs/57: Stop during a room scan ends the scan, which builds the room, like Done
      if (recording && socket.readyState === 1) socket.send(JSON.stringify(recWalk === "scan" ? { type: "scan", on: false } : { type: "record", on: false }));
      socket.close();
    }
    clearTimeout(timer); timer = null;
    clearTimeout(reconnectTimer); reconnectTimer = null; reconnectStarted = 0;
    clearInterval(adaptTimer); clearInterval(statusTimer); clearInterval(recTimer);
    recording = false; recSession = null; recWalk = null; resumeAR = false; mode = null;
    $("resume").hidden = true; $("rec-text").hidden = true;
    $("record").hidden = true; $("record").classList.remove("on"); $("record").textContent = t("record");
    $("rec-dot").hidden = true;
    closeSettings();
    placeSettings(false);
    $("overlay").hidden = true;
    window.dispatchEvent(new CustomEvent("basir-stream", { detail: { on: false } }));
    wake.release("stream");
    stopFront();
    facing = "back";
    $("overlay-flip").hidden = true;
    applyFacing();
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stream = null;
    if (session) session.end();
    $("video").hidden = true;
    busy = false;
    ready();
  }

  $("start-ar").addEventListener("click", startAR);
  $("start-camera").addEventListener("click", startCamera);
  $("stop").addEventListener("click", stop);
  $("overlay-stop").addEventListener("click", stop);
  $("record").addEventListener("click", toggleRecord);
  $("resume").addEventListener("click", startAR);
  let hiddenAt = -1e9;
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "hidden") hiddenAt = performance.now();
    else { wake.update(); if (stream) restoreCamera(); }
  });
  $("retry").addEventListener("click", pairFlow);
  applyLang();
  if (!window.isSecureContext) fail("Open this page with https:// (the address the laptop shows), not http://.");
  else pairFlow();
})();
