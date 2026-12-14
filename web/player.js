"use strict";

const $ = id => document.getElementById(id);
const form = $("player"), dialogue = $("dialogue"), cue = $("cue"), send = $("send");
const historyList = $("history");
const targetBpm = $("target-bpm"), targetKey = $("target-key");
const canvas = document.querySelector("canvas");
const state = $("state"), toggle = $("toggle"), volume = $("volume");
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
const rate = 48000, preroll = 6;
let current = null, previousVolume = volume.value;

for (const mode of ["minor", "major"]) {
  for (const note of "C C♯ D E♭ E F F♯ G A♭ A B♭ B".split(" ")) {
    $("key").add(new Option(note + " " + mode));
  }
}
$("key").value = "D minor";
$("minus").onclick = () => $("bpm").stepDown();
$("plus").onclick = () => $("bpm").stepUp();
$("theme").oninput = () => $("theme").setCustomValidity("");

function setVolume() {
  const v = Number(volume.value);
  volume.style.setProperty("--fill", v + "%");
  $("mute").classList.toggle("muted", v === 0);
  $("mute").setAttribute("aria-label", v ? "静音" : "取消静音");
  if (v) previousVolume = v;
  if (current) current.gain.gain.setTargetAtTime(v / 100, current.ctx.currentTime, .015);
}
volume.oninput = setVolume;
$("mute").onclick = () => {
  volume.value = Number(volume.value) ? 0 : previousVolume;
  setVolume();
};

function setState(text, issue = false) {
  if (state.textContent !== text) state.textContent = text;
  state.toggleAttribute("data-issue", issue);
}

function setError(text = "") {
  $("error").hidden = !text;
  $("error").textContent = text;
}

function setActive(active) {
  for (const id of ["theme", "bpm", "minus", "plus", "key"]) $(id).disabled = active;
  toggle.classList.toggle("active", active);
  toggle.querySelector("span").textContent = active ? "停止即兴" : "开始即兴";
  form.classList.toggle("playing", active);
  targetBpm.textContent = $("bpm").value;
  targetKey.textContent = $("key").value;
  const theme = $("session-theme");
  theme.hidden = !active;
  theme.querySelector("strong").textContent = theme.title = $("theme").value.trim();
  dialogue.hidden = !active;
  historyList.replaceChildren();
  historyList.hidden = true;
  $("restore").hidden = true;
  $("examples").hidden = false;
  cue.value = "";
  cue.disabled = send.disabled = true;
  cueError();
}

async function request(path, options) {
  const res = await fetch(path, { cache: "no-store", ...options });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.error || "本地服务异常 (" + res.status + ")");
  }
  return res;
}

function post(path, body) {
  return request(path, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body), keepalive: true, signal: AbortSignal.timeout(10000)
  });
}

async function checkStatus() {
  const session = current;
  try {
    if (session?.stopping) return;
    const url = session?.id ? "/status?id=" + encodeURIComponent(session.id) : "/status";
    const res = await request(url, { signal: AbortSignal.timeout(5000) });
    const { ready, message, cues } = await res.json();
    if (session !== current || session?.stopping) return;
    if (!session) {
      if ($("error").hidden) setState(ready ? "就绪" : (message || "待启动"));
    } else {
      session.phase = !message || message === "就绪" ? "正在生成" : message;
      if (cues?.length) showCues(session, cues, true);
    }
  } catch {
    if (!session && !current && $("error").hidden) setState("服务未连接", true);
  } finally {
    setTimeout(checkStatus, current?.id ? 1000 : 2000);
  }
}

function cueError(text = "") {
  $("cue-error").hidden = !text;
  $("cue-error").textContent = text;
}

function cueStatus(item, position) {
  if (item.state === "failed") return "未能生成";
  if (item.state === "superseded") return "已替代";
  if (item.state === "scheduled" && Number.isFinite(item.target)) {
    const left = Math.ceil(item.target - position);
    return left > 0 ? "距切换约 " + left + " 秒" : "已到切换点";
  }
  return item.state === "generating" ? "正在生成" : "等待乐句衔接";
}

// Keep the last reply visible through line wrapping and viewport changes,
// while leaving the scroll position alone when reading earlier turns.
let followCues = true;
historyList.onscroll = () => {
  followCues = historyList.scrollHeight - historyList.scrollTop - historyList.clientHeight < 12;
};
function scrollCues() {
  if (followCues) historyList.scrollTop = historyList.scrollHeight;
}
new ResizeObserver(scrollCues).observe(historyList);

function showCues(session, cues, snapshot = false) {
  const fresh = cues.some(item => !session.cues.has(item.seq));
  // Only a status snapshot defines the retained history. A send response is one turn.
  if (snapshot) {
    for (const [seq, entry] of session.cues) {
      if (seq >= cues[0].seq) break;
      entry.row.remove();
      session.cues.delete(seq);
    }
  }
  for (const item of cues) {
    let entry = session.cues.get(item.seq);
    if (!entry) {
      const row = document.createElement("li");
      row.dataset.seq = item.seq;
      const text = document.createElement("strong");
      const status = document.createElement("span");
      status.className = "cue-state";
      const reply = document.createElement("div");
      reply.className = "cue-reply";
      row.append(text, status, reply);
      historyList.append(row);
      entry = { row, text, status, reply };
      session.cues.set(item.seq, entry);
    }
    entry.item = item;
    entry.row.dataset.state = item.state;
    if (entry.text.textContent !== item.text) entry.text.textContent = item.text;
    if (entry.reply.textContent !== item.reply) entry.reply.textContent = item.reply;
  }
  $("examples").hidden = true;
  historyList.hidden = false;
  $("restore").hidden = false;
  session.updateCues();
  if (fresh) followCues = true;
  scrollCues();
}

function updateSend() {
  send.disabled = !current?.id || current.stopping || current.posting || !cue.value.trim();
}

function suggest(text) {
  if (cue.disabled) return;
  cue.value = text;
  cue.focus();
  updateSend();
}
$("restore").onclick = () => suggest("回到最初的主题");
$("examples").onclick = event => {
  const example = event.target.closest("button");
  if (example) suggest(example.textContent);
};
cue.oninput = updateSend;
let composing = false;
cue.addEventListener("compositionstart", () => { composing = true; });
cue.addEventListener("compositionend", () => { composing = false; updateSend(); });
cue.onkeydown = event => {
  if (event.key !== "Enter" || event.isComposing || composing || event.keyCode === 229) return;
  event.preventDefault();
  if (!send.disabled) dialogue.requestSubmit();
};
dialogue.onsubmit = async event => {
  event.preventDefault();
  const session = current, text = cue.value.trim();
  if (composing || !text || !session?.id || session.stopping || session.posting) return;
  session.posting = true;
  cueError();
  updateSend();
  try {
    const response = await post("/steer", { id: session.id, text, position: session.played });
    const { seq, reply } = await response.json();
    if (session !== current || session.stopping) return;
    if (!session.cues.has(seq)) showCues(session, [{ seq, text, reply, state: "queued" }]);
    if (cue.value.trim() === text) cue.value = "";
    cue.focus({preventScroll:true});
  } catch (error) {
    if (session === current && !session.stopping) {
      cueError(error instanceof TypeError || error.name === "TimeoutError"
        ? "未收到确认，请查看对话后再决定是否重发。" : error.message);
    }
  } finally {
    session.posting = false;
    updateSend();
  }
};

// Derive a compact amplitude envelope from the same PCM sent to the speakers.
// The timeline holds these peaks and chapter markers, not the played audio.
function decode(ctx, bytes, chapter) {
  if (!bytes.byteLength || bytes.byteLength % 8) throw new Error("音频数据不完整");
  const data = new Float32Array(bytes), n = data.length / 2;
  const buffer = ctx.createBuffer(2, n, rate);
  const left = buffer.getChannelData(0), right = buffer.getChannelData(1);
  const peaks = new Float32Array(Math.ceil(n / 960));
  for (let i = 0; i < n; i++) {
    left[i] = data[2 * i];
    right[i] = data[2 * i + 1];
    const index = Math.floor(i / 960);
    peaks[index] = Math.max(peaks[index], Math.abs(left[i]), Math.abs(right[i]));
  }
  return { buffer, chapter, peaks };
}

class Jam {
  constructor() {
    this.ctx = new AudioContext({ sampleRate: rate });
    this.gain = this.ctx.createGain();
    this.gain.gain.value = Number(volume.value) / 100;
    this.gain.connect(this.ctx.destination);
    this.controller = new AbortController();
    this.started = performance.now();
    this.phase = "正在启动";
    this.pending = [];
    this.pendingSeconds = 0;
    this.timeline = [];
    this.end = 0;
    this.gaps = 0;
    this.cues = new Map();
    this.segmentStart = this.previousDuration = 0;
  }

  get remaining() {
    return this.pendingSeconds + Math.max(0, this.end - this.ctx.currentTime);
  }

  get played() {
    // A cue target is a position in the music, not a time since clicking Play.
    // Never count initial buffering, an underrun or a suspended context as music.
    return this.previousDuration + Math.max(0, Math.min(this.ctx.currentTime, this.end) - this.segmentStart);
  }

  updateCues() {
    const played = this.played;
    let bpm, key;
    for (const { item, status } of this.cues.values()) {
      const label = cueStatus(item, played);
      if (status.textContent !== label) status.textContent = label;
      // Targets follow the playhead, even if several changes are already buffered.
      if (item.state === "scheduled" && Number.isFinite(item.target) && item.target <= played) {
        if (Number.isInteger(item.bpm)) bpm = String(item.bpm);
        if (item.key) key = item.key;
      }
    }
    if (bpm && targetBpm.textContent !== bpm) targetBpm.textContent = bpm;
    if (key && targetKey.textContent !== key) targetKey.textContent = key;
  }

  append(block) {
    this.pending.push(block);
    this.pendingSeconds += block.buffer.duration;
    const now = this.ctx.currentTime;
    if (this.end <= now) {
      if (this.pendingSeconds < preroll) return;
      if (this.end) this.gaps++;
      this.previousDuration += this.end - this.segmentStart;
      this.end = this.segmentStart = now + .08;
      this.gain.gain.setValueAtTime(0, now);
      this.gain.gain.setTargetAtTime(Number(volume.value) / 100, this.end, .01);
    }
    // Use a single hardware clock. No timers or ended events between blocks.
    for (const { buffer, chapter, peaks } of this.pending) {
      const source = this.ctx.createBufferSource();
      source.buffer = buffer;
      source.connect(this.gain);
      source.start(this.end);
      const start = this.end;
      this.end += buffer.duration;
      this.timeline.push({ start, end: this.end, chapter, peaks });
    }
    this.pending.length = 0;
    this.pendingSeconds = 0;
    while (this.timeline[0]?.end < now - 2) this.timeline.shift();
  }

  async stream() {
    const signal = this.controller.signal;
    while (!signal.aborted) {
      if (this.remaining > 24) {
        while (!signal.aborted && this.remaining > 18) await wait(400);
      }
      if (signal.aborted) return;
      const res = await request("/next?id=" + encodeURIComponent(this.id), { signal });
      if (res.status === 204) {
        await wait(250);
        continue;
      }
      const bytes = await res.arrayBuffer();
      if (!signal.aborted) this.append(decode(this.ctx, bytes, res.headers.get("X-Chapter") || "1"));
    }
  }

  update() {
    const now = this.ctx.currentTime;
    const block = this.timeline.find(b => b.start <= now && now < b.end);
    const waiting = this.end > 0 && this.end <= now;
    const playing = block && this.ctx.state === "running";
    const elapsed = Math.floor((performance.now() - this.started) / 1000);
    const status = playing ? "播放中" : waiting ? "缓冲耗尽" :
      this.pendingSeconds || this.end ? "缓冲中" : this.phase + (elapsed ? " " + elapsed + "s" : "");
    setState(status, waiting);
    state.title = status + " · 缓冲耗尽 " + (this.gaps + Number(waiting)) + " 次";
    if (block) $("chapter").textContent = block.chapter;
    $("buffer").textContent = this.remaining.toFixed(1);
    this.updateCues();
    if (playing || this.wasPlaying) drawWave(playing ? this.timeline : null, now);
    this.wasPlaying = playing;
  }
}

async function finish(session, error) {
  if (session !== current || session.stopping) return;
  session.stopping = true;
  cue.disabled = send.disabled = true;
  composing = false;
  cancelAnimationFrame(animationFrame);
  session.controller.abort();
  toggle.disabled = true;
  setState("正在停止");
  session.gain.gain.cancelScheduledValues(session.ctx.currentTime);
  session.gain.gain.setTargetAtTime(0, session.ctx.currentTime, .008);
  setTimeout(() => session.ctx.close(), 50);
  try {
    if (session.id) await post("/stop", { id: session.id });
  } catch (e) {
    error ||= new Error("已停止播放，本地生成服务未确认停止。");
  }
  current = null;
  toggle.disabled = false;
  setActive(false);
  $("buffer").textContent = "0.0";
  $("chapter").textContent = "—";
  state.title = "";
  setState(error ? "未能播放" : "就绪", !!error);
  setError(error?.message);
  drawWave();
}

form.onsubmit = async event => {
  event.preventDefault();
  if (current) return finish(current);
  const theme = $("theme").value.trim();
  if (!theme) {
    $("theme").setCustomValidity("请输入音乐主题");
    $("theme").reportValidity();
    return;
  }
  setError();
  let session;
  try {
    const params = { theme, bpm: Number($("bpm").value), key: $("key").value };
    session = current = new Jam();
    setActive(true);
    session.update();
    animationFrame = requestAnimationFrame(animate);
    await session.ctx.resume();
    if (current !== session) return;
    const res = await post("/start", params);
    const { id } = await res.json();
    if (!id) throw new Error("本地服务未返回会话编号");
    if (current !== session) return await post("/stop", { id });
    session.id = id;
    cue.disabled = false;
    updateSend();
    session.phase = "正在生成";
    await session.stream();
  } catch (e) {
    const error = e instanceof TypeError ? new Error("无法连接本地服务，请确认服务已启动。") : e;
    if (session) await finish(session, error);
    else {
      setState("播放不可用", true);
      setError("当前浏览器不支持 Web Audio，请更换浏览器。");
    }
  }
};

window.addEventListener("pagehide", () => {
  if (!current) return;
  if (current.id) {
    const body = new Blob([JSON.stringify({ id: current.id })], { type: "application/json" });
    navigator.sendBeacon("/stop", body);
    current.id = null;
  }
  finish(current);
});

// The resting trace is decorative. During playback it is replaced by the
// envelope around the current position, at one measurement per 20 ms.
function restingTrace(x) {
  const peak = (p, width) => Math.exp(-(((x - p) / width) ** 2));
  return (.04 + .12 * peak(.08, .032) + .69 * peak(.195, .053) + .14 * peak(.29, .04)
    + .34 * peak(.37, .033) + .12 * peak(.45, .033) + 1.01 * peak(.562, .065)
    + .29 * peak(.8, .044) + .48 * peak(.86, .035) + .08 * peak(.91, .06))
    * (.92 + .11 * Math.sin(121 * x - 2) + .08 * Math.sin(79 * x) + .048 * Math.cos(414 * x));
}

function drawWave(timeline, now) {
  const ctx = canvas.getContext("2d");
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const dpr = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  ctx.clearRect(0, 0, w, h);
  const inset = Math.max(9, w * .015);
  const arm = inset * .36;
  ctx.beginPath();
  ctx.strokeStyle = "#bcbcc1";
  ctx.lineWidth = 1.4;
  ctx.lineCap = "round";
  for (const x of [inset, w - inset]) {
    for (const y of [inset, h - inset]) {
      ctx.moveTo(x - arm, y);
      ctx.lineTo(x + arm, y);
      ctx.moveTo(x, y - arm);
      ctx.lineTo(x, y + arm);
    }
  }
  ctx.stroke();
  const count = Math.min(130, Math.floor(w / 5));
  const step = w / (count + 1), mid = h * .485;
  ctx.strokeStyle = "#d2fb00";
  ctx.lineWidth = step * .56;
  ctx.beginPath();
  for (let i = 1; i <= count; i++) {
    const x = i / (count + 1);
    let value;
    if (timeline) {
      const t = now + (x - .5) * 2.6;
      const block = timeline.find(b => b.start <= t && t < b.end);
      value = block ? block.peaks[Math.floor((t - block.start) * 50)] * 1.2 : 0;
    } else value = restingTrace(x);
    const half = Math.max(0, Math.min(1, value) * h * .355 - step * .43);
    const gap = Math.min(step * .42, half);
    ctx.moveTo(x * w, mid - half);
    ctx.lineTo(x * w, mid - gap);
    ctx.moveTo(x * w, mid + gap);
    ctx.lineTo(x * w, mid + half);
  }
  ctx.stroke();
}

const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
let lastPaint = 0, animationFrame;
function animate(time) {
  if (!current || current.stopping) return;
  if (time - lastPaint >= (reducedMotion.matches ? 500 : 40)) {
    current.update();
    lastPaint = time;
  }
  animationFrame = requestAnimationFrame(animate);
}
new ResizeObserver(() => drawWave()).observe(canvas);
checkStatus();
