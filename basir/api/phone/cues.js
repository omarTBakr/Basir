// Guidance you can hear and feel (docs/40), for when the screen is not looked at.
//
// The exact-heading angle (docs/39: + = right, 0 = straight ahead, ±180 = behind) is turned into:
//
// Sound: short pulses. Through headphones they come from the side to turn to (stereo pan = sin(angle)). The phone
//   speaker is mono, so the angle is also the pitch: high when ahead, low when behind. Within ±10° the pulse becomes
//   a quick high double tick: "on track". Pulses come faster as the object gets closer. Found: a rising chime.
// Vibration: right = two short buzzes, left = one long, behind = three long; repeated more often the further off.
//   On track: a light tick every 3 s while walking. (Found keeps its own long buzz in ask.js.)
//
// The beacon is silent while Basir hears you, thinks or speaks, so the microphone never picks up a beep as words.
// Settings: basir-cue-sound and basir-cue-vibe in localStorage ("0" = off; default on).

const store = {
  get: (k) => { try { return localStorage.getItem(k); } catch (e) { return null; } },
  set: (k, v) => { try { localStorage.setItem(k, v); } catch (e) { /* private mode */ } },
};

export const ON_TRACK_DEG = 10;
const VIBE_FROM_DEG = 15;
const BEHIND_DEG = 135;
export const PATTERNS = { right: [40, 60, 40], left: [160], behind: [160, 80, 160, 80, 160], track: [15] };

// What to play and buzz for one angle and distance: pure, so it can be tested.
export function cueFor(deg, distance) {
  const a = ((((deg + 180) % 360) + 360) % 360) - 180;  // -180..180
  const off = Math.abs(a);
  const onTrack = off <= ON_TRACK_DEG;
  const d = Number.isFinite(distance) ? Math.max(0, distance) : 3;
  const side = off >= BEHIND_DEG ? "behind" : a > 0 ? "right" : "left";
  return {
    deg: a,
    onTrack,
    freq: onTrack ? 1320 : Math.round(330 + 550 * (1 - off / 180)),  // 880 Hz just off ahead .. 330 Hz behind
    pan: onTrack ? 0 : Math.sin(a * Math.PI / 180),  // behind is centred: the low pitch says it
    every: Math.round(Math.min(1400, Math.max(350, 300 + d * 250))),  // ms between pulses: faster when close
    vibe: onTrack ? "track" : off < VIBE_FROM_DEG ? null : side,
    vibeEvery: onTrack ? 3000 : Math.round(Math.max(1000, 3000 - 2000 * off / 180)),
  };
}

export function createCues() {
  let ctx = null;
  let sound = store.get("basir-cue-sound") !== "0";
  let vibe = store.get("basir-cue-vibe") !== "0";
  let current = null;  // the latest {deg, distance}
  let muted = false;
  let pulseTimer = null, lastVibe = 0, lastKey = "";

  function audio() {
    if (!ctx) {
      try { ctx = new (window.AudioContext || window.webkitAudioContext)(); } catch (e) { return null; }
    }
    if (ctx.state === "suspended") ctx.resume();
    return ctx;
  }

  function tone(freq, pan, start, length, volume = 0.12) {
    const c = audio();
    if (!c) return;
    const osc = c.createOscillator(), gain = c.createGain();
    osc.type = "sine";
    osc.frequency.value = freq;
    gain.gain.setValueAtTime(0, start);
    gain.gain.linearRampToValueAtTime(volume, start + 0.008);
    gain.gain.exponentialRampToValueAtTime(0.0001, start + length);
    let out = gain;
    if (c.createStereoPanner) {
      const p = c.createStereoPanner();
      p.pan.value = pan;
      gain.connect(p);
      out = p;
    }
    osc.connect(gain);
    out.connect(c.destination);
    osc.start(start);
    osc.stop(start + length + 0.02);
  }

  function buzz(pattern) { try { navigator.vibrate?.(pattern); } catch (e) { /* not supported */ } }

  function log(cue) {
    const key = `${cue.onTrack ? "track" : cue.vibe || "-"}:${Math.round(cue.deg / 15) * 15}`;
    if (key !== lastKey) { lastKey = key; console.debug("[BasirCues]", JSON.stringify(cue)); }
  }

  function pulse() {
    pulseTimer = null;
    if (!current) return;
    const cue = cueFor(current.deg, current.distance);
    log(cue);
    if (sound && !muted) {
      const c = audio();
      if (c) {
        const now = c.currentTime + 0.01;
        if (cue.onTrack) { tone(cue.freq, 0, now, 0.03); tone(cue.freq, 0, now + 0.09, 0.03); }
        else tone(cue.freq, cue.pan, now, 0.07);
      }
    }
    const ms = performance.now();
    if (vibe && cue.vibe && ms - lastVibe >= cue.vibeEvery) { buzz(PATTERNS[cue.vibe]); lastVibe = ms; }
    pulseTimer = setTimeout(pulse, cue.every);
  }

  return {
    // The angle to move (+ right) and the distance in metres; call as often as you like (ask.js: every frame).
    update(deg, distance) {
      if (!Number.isFinite(deg)) return;
      current = { deg, distance };
      if (!pulseTimer) pulse();
    },
    found() {
      current = null;
      clearTimeout(pulseTimer); pulseTimer = null;
      if (!sound) return;
      const c = audio();
      if (!c) return;
      const now = c.currentTime + 0.01;
      [660, 880, 1320].forEach((f, i) => tone(f, 0, now + i * 0.12, 0.18, 0.15));
    },
    stop() { current = null; clearTimeout(pulseTimer); pulseTimer = null; lastKey = ""; },
    // Ask's state: silent while it hears, thinks or speaks.
    mute(state) { muted = state === "hearing" || state === "thinking" || state === "speaking"; },
    unlock() { audio(); },  // call from a tap: browsers start audio only after one
    get sound() { return sound; },
    get vibe() { return vibe; },
    setSound(on) { sound = !!on; store.set("basir-cue-sound", sound ? "1" : "0"); },
    setVibe(on) { vibe = !!on; store.set("basir-cue-vibe", vibe ? "1" : "0"); },
    // "Try the cues": every direction for a moment, so the sounds and buzzes can be learnt. `say(deg)` labels each.
    async demo(say = () => {}) {
      const was = current;
      for (const deg of [0, 45, 90, 135, 180, -135, -90, -45, 0]) {
        say(deg);
        lastVibe = 0;
        this.update(deg, 2);
        await new Promise((ok) => setTimeout(ok, 2200));
      }
      this.stop();
      if (was) this.update(was.deg, was.distance);
    },
  };
}
