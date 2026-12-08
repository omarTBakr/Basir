// Ask over a WebSocket: typed questions, the microphone (16 kHz PCM up), and the spoken answer
// (PCM down, played back to back). Shared by the Console's Ask tab and the phone page.
// Resampling and playback are ported from notebookllm-minus (voice_core.js).
//
//   const ask = createAsk({ url, auth, onEvent });
//   await ask.connect();
//   ask.question("where is my water bottle?");
//   await ask.startMic(); ... ask.stopMic();   // hold to talk: release decodes what was said
//   ask.interrupt();                            // stop the answer
//   ask.setPaused(true);                        // keep the mic open but send nothing (hands-free, while speaking)
//
// Besides the server's events, onEvent gets {type: "playback", playing} when answer audio starts and
// when the last scheduled clip has finished.

const TARGET_RATE = 16000;

/** Float samples at inRate to 16 kHz 16-bit PCM, averaging each window (enough for speech). */
export function downsampleTo16k(samples, inRate) {
  const ratio = inRate / TARGET_RATE;
  const length = Math.floor(samples.length / ratio);
  const out = new Int16Array(length);
  for (let i = 0; i < length; i += 1) {
    const start = Math.floor(i * ratio);
    const end = Math.max(start + 1, Math.floor((i + 1) * ratio));
    let sum = 0;
    for (let j = start; j < end && j < samples.length; j += 1) sum += samples[j];
    const value = Math.max(-1, Math.min(1, sum / (end - start)));
    out[i] = value < 0 ? value * 0x8000 : value * 0x7fff;
  }
  return out;
}

/** Little-endian 16-bit PCM bytes to floats in [-1, 1). */
export function pcm16ToFloat32(buffer) {
  const view = new DataView(buffer);
  const out = new Float32Array(Math.floor(buffer.byteLength / 2));
  for (let i = 0; i < out.length; i += 1) out[i] = view.getInt16(i * 2, true) / 0x8000;
  return out;
}

export function createAsk({ url, auth = null, onEvent = () => {}, workletUrl }) {
  let socket = null;
  let audio = null; // AudioContext, created on the first user gesture (browsers require one)
  let mic = null; // { stream, source, node }
  let sending = false;
  let paused = false;
  let sampleRate = 22050; // of the sentence being received
  let playAt = 0;
  const playing = new Set();

  function ensureAudio() {
    if (!audio) audio = new (window.AudioContext || window.webkitAudioContext)();
    if (audio.state === "suspended") audio.resume();
    return audio;
  }

  let level = 0; // the microphone's latest RMS
  let gain = null; // all answer audio goes through it, so talking can lower it
  let duckTimer = null;
  let analyser = null; // measures the answer audio, for a level meter
  let tapBuffer = null;
  function output() {
    const ctx = ensureAudio();
    if (!gain) {
      gain = ctx.createGain();
      analyser = ctx.createAnalyser();
      analyser.fftSize = 512;
      tapBuffer = new Float32Array(analyser.fftSize);
      gain.connect(analyser);
      analyser.connect(ctx.destination);
    }
    return gain;
  }
  function outputLevel() {
    if (!analyser || playing.size === 0) return 0;
    analyser.getFloatTimeDomainData(tapBuffer);
    let sum = 0;
    for (let i = 0; i < tapBuffer.length; i++) sum += tapBuffer[i] * tapBuffer[i];
    return Math.sqrt(sum / tapBuffer.length);
  }
  function duck(on) {
    if (!gain) return;
    clearTimeout(duckTimer);
    gain.gain.setTargetAtTime(on ? 0.25 : 1, audio.currentTime, 0.05);
    if (on) duckTimer = setTimeout(() => duck(false), 3000); // a noise, not words: back to full volume
  }

  function playbackChanged(wasPlaying) {
    const now = playing.size > 0;
    if (now !== wasPlaying) onEvent({ type: "playback", playing: now });
  }

  function stopPlayback() {
    const was = playing.size > 0;
    for (const node of playing) { try { node.stop(); } catch (e) { /* already ended */ } }
    playing.clear();
    playAt = 0;
    playbackChanged(was);
  }

  function play(buffer) {
    const ctx = ensureAudio();
    const samples = pcm16ToFloat32(buffer);
    if (!samples.length) return;
    const clip = ctx.createBuffer(1, samples.length, sampleRate);
    clip.copyToChannel(samples, 0);
    const node = ctx.createBufferSource();
    node.buffer = clip;
    node.connect(output());
    playAt = Math.max(playAt, ctx.currentTime + 0.05);
    node.start(playAt);
    playAt += clip.duration;
    const was = playing.size > 0;
    playing.add(node);
    playbackChanged(was);
    node.onended = () => { if (playing.delete(node)) playbackChanged(true); };
  }

  function handle(message) {
    if (typeof message.data !== "string") { play(message.data); return; }
    let event;
    try { event = JSON.parse(message.data); } catch (e) { return; }
    if (event.type === "audio") sampleRate = event.sample_rate || sampleRate;
    // Talking lowers the answer's volume at once; the laptop decides from the words whether it was
    // the user (interrupted / stop_audio / a new question) or the speaker's own echo.
    if (event.type === "speech_start") duck(true);
    if (event.type === "interrupted" || event.type === "stop_audio" || event.type === "user") stopPlayback();
    if (["interrupted", "stop_audio", "user", "echo", "discarded"].includes(event.type)) duck(false);
    onEvent(event);
  }

  function send(value) {
    if (socket && socket.readyState === WebSocket.OPEN) socket.send(value);
  }

  return {
    connect() {
      return new Promise((resolve, reject) => {
        socket = new WebSocket(url);
        socket.binaryType = "arraybuffer";
        socket.onopen = () => { if (auth) socket.send(JSON.stringify({ type: "auth", token: auth })); resolve(); };
        socket.onerror = () => reject(new Error("Could not reach the laptop."));
        socket.onmessage = handle;
        socket.onclose = (e) => onEvent({ type: "closed", code: e.code, reason: e.reason });
      });
    },
    get open() { return !!socket && socket.readyState === WebSocket.OPEN; },
    get playing() { return playing.size > 0; },
    get listening() { return sending; },
    get level() { return sending ? level : 0; },
    get outputLevel() { return outputLevel(); },
    setPaused(value) { paused = !!value; },
    question(text) { ensureAudio(); send(JSON.stringify({ type: "ask", text })); },
    configure(settings) { send(JSON.stringify({ type: "config", ...settings })); },
    interrupt() { stopPlayback(); send(JSON.stringify({ type: "interrupt" })); },
    control(type) { send(JSON.stringify({ type })); },  // e.g. "guide_replan", "guide_stop" (docs/32)
    async startMic() {
      const ctx = ensureAudio();
      if (!mic) {
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
        });
        await ctx.audioWorklet.addModule(workletUrl);
        const source = ctx.createMediaStreamSource(stream);
        const node = new AudioWorkletNode(ctx, "mic-capture");
        node.port.onmessage = (e) => {
          let sum = 0;
          for (let i = 0; i < e.data.length; i++) sum += e.data[i] * e.data[i];
          level = paused ? 0 : Math.sqrt(sum / e.data.length); // RMS 0..1, for a level meter
          if (sending && !paused) send(downsampleTo16k(e.data, ctx.sampleRate).buffer);
        };
        source.connect(node);
        mic = { stream, source, node };
      }
      sending = true;
    },
    /** Stop sending; with decode, tell the speech service to transcribe what it has now. */
    stopMic(decode = true) {
      if (!sending) return;
      sending = false;
      if (decode) send(JSON.stringify({ type: "end" }));
    },
    close() {
      sending = false;
      stopPlayback();
      if (mic) { mic.stream.getTracks().forEach((t) => t.stop()); mic.node.disconnect(); mic = null; }
      if (socket) socket.close();
    },
  };
}
