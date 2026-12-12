// Guide me tab (docs/33): start / stop / re-plan, and a top-down drawing of the phone, path and object.
(function () {
  const form = document.getElementById("guide-form");
  const msg = document.getElementById("guide-msg");
  const device = document.getElementById("guide-device");
  const canvas = document.getElementById("guide-map");
  const ctx = canvas.getContext("2d");

  async function post(url, body) {
    const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.detail || r.statusText);
    return data;
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const f = new FormData(form);
    const body = { device: f.get("device") };
    if (f.get("object_id")) body.object_id = f.get("object_id");
    else body.phrase = f.get("phrase");
    try {
      const r = await post("/api/guide", body);
      msg.textContent = "Guiding to the " + r.label + (r.phone_hears ? " (the phone speaks it)" : " (the phone's Ask is closed: shown here only)");
    } catch (err) { msg.textContent = String(err.message || err); }
  });
  document.getElementById("guide-stop").addEventListener("click", () =>
    post("/api/guide/stop", { device: device.value }).then(() => { msg.textContent = "Stopped."; }, (err) => { msg.textContent = err.message; }));
  document.getElementById("guide-replan").addEventListener("click", () =>
    post("/api/guide/replan", { device: device.value }).then((r) => { msg.textContent = r.replanned ? "Planning again." : "Not guiding."; }, (err) => { msg.textContent = err.message; }));

  // floor axes from "up": the same construction as basir/spatial/navigation.py floor_axes
  function axes(up) {
    const n = Math.hypot(up[0], up[1], up[2]); const u = up.map((v) => v / n);
    const h = Math.abs(u[0]) < 0.9 ? [1, 0, 0] : [0, 0, 1];
    const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let e1 = cross(h, u); const m = Math.hypot(...e1); e1 = e1.map((v) => v / m);
    return [e1, cross(u, e1)];
  }
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

  function draw(guide) {
    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    const style = getComputedStyle(document.documentElement);
    ctx.strokeStyle = style.getPropertyValue("--border") || "#ccc";
    ctx.lineWidth = 1;
    if (!guide || !guide.camera) { ctx.fillStyle = "#888"; ctx.fillText("Not guiding", 12, 20); return; }
    const [e1, e2] = axes(guide.up || [0, 1, 0]);
    const pts = [guide.camera, guide.position, ...(guide.path || [])].map((p) => [dot(p, e1), dot(p, e2)]);
    const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
    const cx = (Math.min(...xs) + Math.max(...xs)) / 2, cy = (Math.min(...ys) + Math.max(...ys)) / 2;
    const span = Math.max(2, Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) * 1.3;
    const s = w / span;
    const px = (p) => [w / 2 + (dot(p, e1) - cx) * s, h / 2 - (dot(p, e2) - cy) * s];
    for (let m = Math.floor(cx - span / 2); m <= cx + span / 2; m++) { const x = w / 2 + (m - cx) * s; ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); }
    for (let m = Math.floor(cy - span / 2); m <= cy + span / 2; m++) { const y = h / 2 - (m - cy) * s; ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }
    if (guide.path && guide.path.length > 1) {
      ctx.strokeStyle = "#e8710a"; ctx.lineWidth = 4; ctx.beginPath();
      guide.path.forEach((p, i) => { const [x, y] = px(p); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); });
      ctx.stroke();
    }
    const [tx, ty] = px(guide.position);
    ctx.fillStyle = "#1e8e3e"; ctx.beginPath(); ctx.arc(tx, ty, 9, 0, 2 * Math.PI); ctx.fill();
    const [mx, my] = px(guide.camera);
    ctx.fillStyle = "#1a73e8"; ctx.beginPath(); ctx.arc(mx, my, 8, 0, 2 * Math.PI); ctx.fill();
    // the way the phone points: the target's bearing turned back by the reported bearing
    const ang = Math.atan2(-(ty - my), tx - mx) + (guide.bearing_deg || 0) * Math.PI / 180;
    ctx.strokeStyle = "#1a73e8"; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(mx, my);
    ctx.lineTo(mx + 28 * Math.cos(ang), my - 28 * Math.sin(ang)); ctx.stroke();
  }

  async function poll() {
    if (device.value) {
      try {
        const r = await (await fetch("/api/guide/" + encodeURIComponent(device.value))).json();
        draw(r.view && r.view.guide);
      } catch (e) { draw(null); }
    } else draw(null);
    setTimeout(poll, 1000);
  }
  poll();
})();
