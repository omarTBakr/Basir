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
  const STRINGS = {
    en: {
      title: "Basir", settings: "Settings", close: "Close", connecting: "Connecting", "connecting-text": "Talking to the laptop…",
      pairing: "Approve this phone", "pairing-text": "On the laptop, open Devices and press Approve next to this code:",
      "pairing-wait": "This screen moves on by itself once you approve.",
      ready: "Ready", "ready-text": "Point the phone around the room. Basir maps it and answers your questions.",
      start: "Start", "camera-only": "Camera only (no depth)", paused: "Paused", resume: "Resume", stop: "Stop",
      ask: "Ask Basir", "ask-hint": "Hold the button and ask: “Where is my water bottle?”", problem: "Problem", retry: "Try again",
      "stop-guide": "Stop guiding", "guide-label": "Directions", language: "Language",
      "sensors-title": "Turn on motion sensors", "sensors-allow": "Allow motion sensors",
      "sensors-steps": "Exact directions need the phone's motion sensors. Chrome: ⋮ → Site settings → Motion sensors → Allow, then reload. iPhone: tap the button below.",
      "deg-left": "° to your left", "deg-right": "° to your right", "deg-ahead": "straight ahead", "deg-behind": "behind you",
      calibrate: "Calibrate distance", "calibrate-text": "Stand this far from a flat wall, aim the camera at its middle and tap Measure.",
      measure: "Measure", metres: "metres", "cal-none": "Not calibrated yet", "cal-done": "Calibrated: depth ×",
      "cal-busy": "Measuring… hold still", "cal-fail": "Could not measure", "cal-was": "was", auto: "Auto", technical: "Technical status",
      voice: "Spoken answers", free: "Hands-free", on: "on", off: "off", record: "● Record this session", recording: "■ Stop recording",
      "stream-depth": "Streaming · depth from the phone", "stream-laptop": "Streaming · depth estimated by the laptop",
      reconnecting: "Reconnecting to the laptop…", "ar-paused": "AR paused while the page was in the background. Tap Resume.",
      hold: "Hold to ask", release: "Release to send", "stop-answer": "Stop answer", "start-listening": "Start listening", "stop-listening": "Stop listening",
      "st-tap": "Tap to start listening", "st-ready": "Ready · hold the button and ask", "st-novoice": "Voice is off on the laptop · ask in the Console",
      "st-muted": "Microphone muted · tap the bubble", "st-listen": "Listening… just talk", "st-listen-hold": "Listening… release to send",
      "st-hearing": "Hearing you…", "st-thinking": "Thinking…", "st-speaking": "Speaking… talk or tap to interrupt", "st-speaking-hold": "Speaking… tap to stop",
      "st-offline": "Reconnecting to the laptop…", "st-error": "Something went wrong", found: "found",
      seen: "seen", missed: "Didn't catch that.", looking: "Looking for", you: "You",
      "cue-sound": "Guidance sound", "cue-vibe": "Guidance vibration", "cue-try": "Try the cues", "cues": "Directions you hear and feel",
      "cue-help": "High beep = ahead, low = behind; with headphones it comes from the side to turn to. Quick double tick = on track. Buzz: two short = turn right, one long = turn left, three long = behind.",
      walk: "Guided test walk", "walk-help": "Basir talks you through a short walk while it records, so the laptop can score it.",
      "walk-start": "Start", "walk-next": "Next", "walk-stop": "Stop the walk", "walk-done": "Walk finished. Saved on the laptop as",
      "walk-step": "Step", "walk-of": "of", "walk-ask": "Ask:", "walk-none": "No walks on the laptop (eval/walks).", "walk-stream": "Start the camera first.",
      session: "This session", "session-help": "People you introduced and the objects seen live only for this session. Ending it forgets them all now; they are also forgotten a couple of minutes after you stop.",
      "session-end": "End session and forget", "session-ended": "Session ended: people and objects forgotten.", "session-confirm": "Forget everyone you introduced and every object seen in this session?",
      "people-unknown": "someone new", "people-here": "In view:",
      people: "People", "people-off": "People are off on the laptop.", "people-inview": "In view now", "people-introduce": "Introduce the new face",
      "people-name": "Name", "people-relation": "Relation (optional)", "people-save": "Save", "people-session": "Introduced this session",
      "people-you": "You", "people-forget": "Forget", "people-none-inview": "No face in view.", "people-none": "Nobody introduced yet.",
      "people-owner-ok": "Basir knows your face: it never asks about you.", "people-owner-named": "Basir knows your face and calls you {name}.", "people-owner-no": "Basir has not learnt your face yet.",
      "people-in-view": "in view", "people-seen": "seen {ago} ago", "people-not-seen": "not seen since introduced",
      "people-forget-confirm": "Forget {name}?", "people-relearn-front": "Turn on the front camera first (Settings, or the flip button).",
      "people-new-face": "Someone new", "people-stream-off": "Start the camera first.", "front-badge": "Front camera · faces only",
      front: "Front camera for faces", "front-help": "The selfie camera also looks for people next to you. Its pictures are only checked for faces: never saved, mapped or recorded.",
      "front-use": "Use the front camera", "front-enrol": "Learn my face again", "front-starting": "Opening the front camera…",
      "front-both": "Both cameras run at once.", "front-flip": "This phone runs one camera at a time: press Flip to use the front camera.",
      "front-ar": "Not available in AR mode on this phone: use Camera mode.", "front-off": "Off.", "front-refused": "The front camera could not be opened.",
      "flip-front": "Front camera", "flip-back": "Back camera", "flip-failed": "Could not switch cameras.",
      "say-lost": "I lost the laptop. I will keep trying.", "say-back": "Connected to the laptop again.",
      "say-battery": "The battery is low, {n} percent. Please plug the phone in.", "say-hot": "The phone is hot, so I am slowing down.",
      "say-gave-up": "I lost the laptop for three minutes. Check the Wi-Fi, then tap Try again.",
      "owner-learning": "Learning your face: hold the phone in front of your face.", "owner-ok": "Your face is learnt: Basir never asks about you.", "owner-failed": "Could not learn your face. Try again in good light.",
    },
    ar: {
      title: "بصير", settings: "الإعدادات", close: "إغلاق", connecting: "جارٍ الاتصال", "connecting-text": "جارٍ الاتصال باللابتوب…",
      pairing: "وافق على هذا الهاتف", "pairing-text": "على اللابتوب افتح «الأجهزة» واضغط «موافقة» بجانب هذا الرمز:",
      "pairing-wait": "ستنتقل هذه الشاشة وحدها بعد الموافقة.",
      ready: "جاهز", "ready-text": "حرّك الهاتف حول الغرفة. بصير يرسم خريطتها ويجيب عن أسئلتك.",
      start: "ابدأ", "camera-only": "الكاميرا فقط (بدون عمق)", paused: "متوقف مؤقتًا", resume: "استئناف", stop: "إيقاف",
      ask: "اسأل بصير", "ask-hint": "اضغط مطولًا على الزر واسأل: «وين زجاجة المية؟»", problem: "مشكلة", retry: "حاول مرة أخرى",
      "stop-guide": "أوقف الإرشاد", "guide-label": "الاتجاهات", language: "اللغة",
      "sensors-title": "شغّل مستشعرات الحركة", "sensors-allow": "اسمح بمستشعرات الحركة",
      "sensors-steps": "الاتجاهات الدقيقة تحتاج مستشعرات حركة الهاتف. كروم: ⋮ ← إعدادات الموقع ← مستشعرات الحركة ← سماح، ثم أعد التحميل. آيفون: اضغط الزر بالأسفل.",
      "deg-left": "° إلى يسارك", "deg-right": "° إلى يمينك", "deg-ahead": "أمامك مباشرة", "deg-behind": "خلفك",
      calibrate: "معايرة المسافة", "calibrate-text": "قف على هذه المسافة من حائط مستوٍ، ووجّه الكاميرا إلى منتصفه ثم اضغط «قياس».",
      measure: "قياس", metres: "متر", "cal-none": "لم تتم المعايرة بعد", "cal-done": "تمت المعايرة: العمق ×",
      "cal-busy": "جارٍ القياس… لا تتحرك", "cal-fail": "تعذّر القياس", "cal-was": "كان", auto: "تلقائي", technical: "الحالة التقنية",
      voice: "الإجابات المنطوقة", free: "بدون يدين", on: "تشغيل", off: "إيقاف", record: "● سجّل هذه الجلسة", recording: "■ أوقف التسجيل",
      "stream-depth": "بث مباشر · العمق من الهاتف", "stream-laptop": "بث مباشر · العمق يقدّره اللابتوب",
      reconnecting: "إعادة الاتصال باللابتوب…", "ar-paused": "توقف الواقع المعزز عندما خرجت من الصفحة. اضغط «استئناف».",
      hold: "اضغط مطولًا للسؤال", release: "اترك للإرسال", "stop-answer": "أوقف الإجابة", "start-listening": "ابدأ الاستماع", "stop-listening": "أوقف الاستماع",
      "st-tap": "اضغط لبدء الاستماع", "st-ready": "جاهز · اضغط مطولًا واسأل", "st-novoice": "الصوت متوقف على اللابتوب · اسأل من لوحة التحكم",
      "st-muted": "الميكروفون مكتوم · اضغط الدائرة", "st-listen": "أستمع… تكلّم", "st-listen-hold": "أستمع… اترك للإرسال",
      "st-hearing": "أسمعك…", "st-thinking": "أفكر…", "st-speaking": "أتكلم… تكلّم أو اضغط للمقاطعة", "st-speaking-hold": "أتكلم… اضغط للإيقاف",
      "st-offline": "إعادة الاتصال باللابتوب…", "st-error": "حدث خطأ", found: "وجدته",
      seen: "شوهدت", missed: "لم أفهم، أعد من فضلك.", looking: "أبحث عن", you: "أنت",
      "cue-sound": "صوت الإرشاد", "cue-vibe": "اهتزاز الإرشاد", "cue-try": "جرّب الإشارات", "cues": "اتجاهات تسمعها وتحسّها",
      "cue-help": "صفارة حادة = أمامك، غليظة = خلفك؛ مع السماعات تأتي من الجهة التي تستدير إليها. نقرتان سريعتان = على الطريق الصحيح. الاهتزاز: قصيران = يمين، طويل = يسار، ثلاثة طويلة = خلفك.",
      walk: "جولة اختبار موجّهة", "walk-help": "يرشدك بصير خلال جولة قصيرة وهو يسجّل، ليقيّمها اللابتوب.",
      "walk-start": "ابدأ", "walk-next": "التالي", "walk-stop": "أوقف الجولة", "walk-done": "انتهت الجولة. حُفظت على اللابتوب باسم",
      "walk-step": "الخطوة", "walk-of": "من", "walk-ask": "اسأل:", "walk-none": "لا توجد جولات على اللابتوب (eval/walks).", "walk-stream": "شغّل الكاميرا أولاً.",
      session: "هذه الجلسة", "session-help": "الأشخاص الذين عرّفتني بهم والأشياء التي رأيتها تبقى لهذه الجلسة فقط. إنهاؤها ينساهم جميعاً الآن، وتُنسى أيضاً بعد دقيقتين من التوقف.",
      "session-end": "أنهِ الجلسة وانسَ", "session-ended": "انتهت الجلسة: نُسي الأشخاص والأشياء.", "session-confirm": "أنسى كل من عرّفتني به وكل شيء رأيته في هذه الجلسة؟",
      "people-unknown": "شخص جديد", "people-here": "أمامك:",
      people: "الأشخاص", "people-off": "التعرّف على الأشخاص متوقف على الحاسوب.", "people-inview": "أمامك الآن", "people-introduce": "عرّف بالوجه الجديد",
      "people-name": "الاسم", "people-relation": "القرابة (اختياري)", "people-save": "حفظ", "people-session": "من عرّفتني بهم في هذه الجلسة",
      "people-you": "أنت", "people-forget": "انسَ", "people-none-inview": "لا وجه أمام الكاميرا.", "people-none": "لم تعرّفني بأحد بعد.",
      "people-owner-ok": "بصير يعرف وجهك: لن يسأل عنك.", "people-owner-named": "بصير يعرف وجهك ويناديك {name}.", "people-owner-no": "لم يتعلم بصير وجهك بعد.",
      "people-in-view": "أمامك", "people-seen": "شوهد قبل {ago}", "people-not-seen": "لم يُرَ منذ التعريف",
      "people-forget-confirm": "أنسى {name}؟", "people-relearn-front": "شغّل الكاميرا الأمامية أولًا (من الإعدادات أو زر التبديل).",
      "people-new-face": "شخص جديد", "people-stream-off": "شغّل الكاميرا أولًا.", "front-badge": "الكاميرا الأمامية · للوجوه فقط",
      front: "الكاميرا الأمامية للوجوه", "front-help": "تبحث كاميرا السيلفي أيضاً عن الأشخاص بجانبك. صورها تُفحص للوجوه فقط: لا تُحفظ ولا تُسجَّل.",
      "front-use": "استخدم الكاميرا الأمامية", "front-enrol": "تعلّم وجهي من جديد", "front-starting": "جارٍ فتح الكاميرا الأمامية…",
      "front-both": "الكاميرتان تعملان معاً.", "front-flip": "هذا الهاتف يشغّل كاميرا واحدة في كل مرة: اضغط زر التبديل لاستخدام الكاميرا الأمامية.",
      "front-ar": "غير متاحة في وضع الواقع المعزز على هذا الهاتف: استخدم وضع الكاميرا.", "front-off": "متوقفة.", "front-refused": "تعذّر فتح الكاميرا الأمامية.",
      "flip-front": "الكاميرا الأمامية", "flip-back": "الكاميرا الخلفية", "flip-failed": "تعذّر تبديل الكاميرا.",
      "say-lost": "فقدت الاتصال باللابتوب. سأستمر في المحاولة.", "say-back": "عاد الاتصال باللابتوب.",
      "say-battery": "البطارية منخفضة، {n} بالمئة. من فضلك اشحن الهاتف.", "say-hot": "الهاتف ساخن، لذلك سأبطئ.",
      "say-gave-up": "فقدت الاتصال باللابتوب ثلاث دقائق. تحقق من الواي فاي ثم اضغط «حاول مرة أخرى».",
      "owner-learning": "أتعلّم وجهك: امسك الهاتف أمام وجهك.", "owner-ok": "تعلّمت وجهك: لن يسأل بصير عنك.", "owner-failed": "تعذّر تعلّم وجهك. حاول مرة أخرى في إضاءة جيدة.",
    },
  };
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
  window.BasirWarn = { warnAloud, BUZZ };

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
    for (const s of ["connecting", "pairing", "ready", "streaming", "error"]) $(`s-${s}`).hidden = s !== id;
  }
  function fail(text) { $("error-text").textContent = text; show("error"); $("s-ask").hidden = true; }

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
  let fps = AR_FPS, maxFps = AR_FPS, latency = null, mode = null, skipped = 0;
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
        if (["walks", "marked", "recording", "session_ended", "people_list", "people_reply"].includes(m.type)) {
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
                             rotation_source: rotationSource, sensors }));
    // Camera mode without any motion sensor: say so on screen, once, with how to turn them on.
    if (mode === "camera" && rotationSource === "none" && !sensorsWarned && Date.now() - streamSince > 5000) {
      sensorsWarned = true;
      sensorsMsg = sensors.secure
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
  function onCalibration(m) {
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

  // ---- gravity (docs/32): which way is up in the camera picture, so the laptop never has to assume the phone
  // was held level. accelerationIncludingGravity points up at rest (device axes: x right, y to the top, z out of
  // the screen); turned by the screen rotation, then into OpenCV camera axes (x right, y down, z out of the back).
  let gravity = null, gSmooth = null;
  // What the motion sensors do, sent with each status (docs/38): a walk with none of them gives rough directions.
  const sensors = { secure: window.isSecureContext, motion_events: 0, rate: false, accel: false, sensor_error: null };
  window.addEventListener("devicemotion", (ev) => {
    sensors.motion_events += 1;
    sensors.rate = sensors.rate || !!(ev.rotationRate && ev.rotationRate.alpha != null);
    sensors.accel = sensors.accel || !!(ev.accelerationIncludingGravity && ev.accelerationIncludingGravity.x != null);
    const a = ev.accelerationIncludingGravity;
    if (!a || a.x == null) return;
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
  let rotation = null, rotationSource = "none", qInt = [0, 0, 0, 1], lastMotion = null;
  const qmul = (a, b) => [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
  const qround = (q) => { const n = Math.hypot(...q) || 1; return q.map((v) => Math.round(v / n * 1e5) / 1e5); };
  try {
    if ("RelativeOrientationSensor" in window) {
      const sensor = new RelativeOrientationSensor({ frequency: 30, referenceFrame: "screen" });
      sensor.addEventListener("reading", () => { if (sensor.quaternion) { rotation = qround(sensor.quaternion); rotationSource = "sensor"; } });
      sensor.addEventListener("error", (ev) => {
        sensors.sensor_error = (ev.error && (ev.error.name || ev.error.message)) || "error";
        if (rotationSource === "sensor") rotationSource = "none";
        rotation = null;
      });
      sensor.start();
    } else sensors.sensor_error = "not in this browser";
  } catch (e) { sensors.sensor_error = e.name || String(e); /* not allowed here: the rotation rate below */ }
  window.addEventListener("devicemotion", (ev) => {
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
    const canvas = document.createElement("canvas");
    mode = "camera";
    $("mode-text").textContent = modeText();
    $("depth").textContent = "none";
    show("streaming");
    streamStarted("camera");
    const tick = async () => {
      if (!stream) return;
      if (!busy && !front.switching && video.videoWidth && facing === "front") {
        // docs/43: flipped: the front camera's pictures go to the face check only, FRONT_HZ a second
        if (performance.now() - frontSentAt >= 1000 / FRONT_HZ) {
          busy = true; frontSentAt = performance.now();
          await sendFront(video, front.enrolFrames);
          busy = false;
        }
      } else if (!busy && !front.switching && video.videoWidth) {
        busy = true;
        canvas.width = COLOUR_WIDTH; canvas.height = Math.round(COLOUR_WIDTH * video.videoHeight / video.videoWidth);
        canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
        const turn = rotation;  // read at capture, before the encode
        send({ ...(gravity ? { gravity } : {}), ...(turn ? { rotation: turn } : {}) }, await jpegOf(canvas), null);
        busy = false;
      }
      timer = setTimeout(tick, 1000 / fps);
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
    const socket = ws; ws = null;
    if (socket) {
      if (recording && socket.readyState === 1) socket.send(JSON.stringify({ type: "record", on: false }));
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
