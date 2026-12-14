// Basir's voice orb: a glassy sphere with liquid inside, drawn on a canvas every frame.
//
// The liquid's surface is a sum of travelling sine waves with a soft white crest. Its height and
// the waves' size follow what is happening:
//   listening  calm, gentle swell            hearing   the waves follow the microphone level
//   thinking   slow slosh up and down        speaking  the waves follow Basir's own voice
//   muted      grey, still                   offline   orange, slow
//
//   const orb = createOrb(canvas);
//   orb.frame(state, micLevel, voiceLevel);   // call from requestAnimationFrame

const PALETTE = {
  normal: { sky: ["#f2fbff", "#d6f1ff"], deep: ["#4fb3ff", "#0a6cff", "#0047c2"], crest: "rgba(255,255,255,0.9)" },
  muted: { sky: ["#f4f5f7", "#e2e5ea"], deep: ["#b8bec8", "#8a93a0", "#6b7280"], crest: "rgba(255,255,255,0.8)" },
  offline: { sky: ["#fff7ed", "#ffe4c7"], deep: ["#fdba74", "#f97316", "#c2410c"], crest: "rgba(255,255,255,0.85)" },
};

export function createOrb(canvas) {
  const ctx = canvas.getContext("2d");
  let energy = 0; // smoothed 0..1
  let fill = 0.45; // smoothed liquid height, 0 (empty) .. 1 (full)
  let phase = 0;
  let last = performance.now();
  const calm = window.matchMedia?.("(prefers-reduced-motion: reduce)") || { matches: false };

  function size() {
    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    const css = canvas.clientWidth || 92;
    if (canvas.width !== Math.round(css * dpr)) { canvas.width = canvas.height = Math.round(css * dpr); }
    return canvas.width;
  }

  function surface(x, r, amp, t) {
    // Height of the liquid surface at x (−r..r): three travelling waves, larger in the middle.
    const u = x / r;
    const taper = Math.cos(u * Math.PI / 2) ** 0.6;
    return taper * amp * (Math.sin(u * 2.6 + t * 1.7) * 0.55 + Math.sin(u * 5.1 - t * 2.3) * 0.3 + Math.sin(u * 9.3 + t * 3.1) * 0.15);
  }

  function frame(state, micLevel = 0, voiceLevel = 0) {
    const now = performance.now();
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    const w = size(), r = w / 2, cx = r, cy = r;

    // What drives the liquid in each state.
    let target = 0.12, targetFill = 0.45, speed = 1;
    if (state === "hearing" || state === "listening") target = 0.12 + Math.min(1, micLevel * 9) * 0.88;
    if (state === "speaking") { target = 0.2 + Math.min(1, voiceLevel * 7) * 0.8; targetFill = 0.5; speed = 1.4; }
    if (state === "thinking") { target = 0.35; targetFill = 0.45 + Math.sin(now / 450) * 0.12; speed = 0.8; }
    if (state === "muted") { target = 0.03; speed = 0.3; }
    if (state === "offline" || state === "error") { target = 0.08; speed = 0.4; }
    energy += (target - energy) * Math.min(1, dt * (target > energy ? 14 : 4)); // rise fast, fall slowly
    fill += (targetFill + energy * 0.08 - fill) * Math.min(1, dt * 3);
    phase += dt * speed * (1 + energy * 2.2) * (calm.matches ? 0.25 : 1);  // "remove animations": a slow swell

    const colours = state === "muted" ? PALETTE.muted : state === "offline" || state === "error" ? PALETTE.offline : PALETTE.normal;
    ctx.clearRect(0, 0, w, w);
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, r * 0.98, 0, Math.PI * 2);
    ctx.clip();

    // The sky: the empty part of the sphere.
    const sky = ctx.createLinearGradient(0, 0, 0, w);
    sky.addColorStop(0, colours.sky[0]);
    sky.addColorStop(1, colours.sky[1]);
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, w, w);

    // The liquid: a wavy surface, deep blue below it.
    const level = cy + r - fill * 2 * r; // y of the calm surface
    const amp = r * (0.06 + energy * 0.32);
    const path = new Path2D();
    path.moveTo(0, w);
    for (let x = 0; x <= w; x += Math.max(1, w / 90)) path.lineTo(x, level + surface(x - cx, r, amp, phase));
    path.lineTo(w, w);
    path.closePath();
    const deep = ctx.createLinearGradient(0, level - amp, 0, w);
    deep.addColorStop(0, colours.deep[0]);
    deep.addColorStop(0.45, colours.deep[1]);
    deep.addColorStop(1, colours.deep[2]);
    ctx.fillStyle = deep;
    ctx.fill(path);

    // A second, fainter wave behind, so the liquid looks deep.
    ctx.globalAlpha = 0.35;
    const back = new Path2D();
    back.moveTo(0, w);
    for (let x = 0; x <= w; x += Math.max(1, w / 90)) back.lineTo(x, level - amp * 0.4 + surface(x - cx, r, amp * 0.8, -phase * 0.8 + 2));
    back.lineTo(w, w);
    back.closePath();
    ctx.fillStyle = colours.deep[0];
    ctx.fill(back);
    ctx.globalAlpha = 1;

    // The white crest along the surface.
    ctx.beginPath();
    for (let x = 0; x <= w; x += Math.max(1, w / 90)) {
      const y = level + surface(x - cx, r, amp, phase);
      if (x === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = colours.crest;
    ctx.lineWidth = r * (0.07 + energy * 0.06);
    ctx.shadowColor = "rgba(255,255,255,0.9)";
    ctx.shadowBlur = r * 0.25;
    ctx.stroke();
    ctx.shadowBlur = 0;

    // Glass: a soft highlight top left and a darker rim.
    const shine = ctx.createRadialGradient(cx - r * 0.35, cy - r * 0.45, r * 0.05, cx - r * 0.35, cy - r * 0.45, r * 0.6);
    shine.addColorStop(0, "rgba(255,255,255,0.75)");
    shine.addColorStop(1, "rgba(255,255,255,0)");
    ctx.fillStyle = shine;
    ctx.fillRect(0, 0, w, w);
    const rim = ctx.createRadialGradient(cx, cy, r * 0.75, cx, cy, r);
    rim.addColorStop(0, "rgba(0,40,120,0)");
    rim.addColorStop(1, "rgba(0,40,120,0.22)");
    ctx.fillStyle = rim;
    ctx.fillRect(0, 0, w, w);
    ctx.restore();
    return energy;
  }

  return { frame };
}
