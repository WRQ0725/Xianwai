"use strict";
const $ = (s) => document.getElementById(s),
  tracks = [new Audio(), new Audio(), new Audio()];
const hints = {
  auto: "自动判断人声或器乐。有音色参考时跟踪指定的器乐声部。",
  melody: "比较音线的走向、重复与休止。主奏轮换时可提供音色参考。",
  violin: "在小提琴音域里跟踪独奏。同类乐器合奏时，优先从本曲选参考。",
  voice: "移除歌曲中的人声，可能同时削弱和声。",
};
let file = null,
  demo = false,
  busy = false,
  data = null,
  active = 1,
  dragging = false,
  resume = false;
let sample = null,
  reuse = "",
  keepStart = null;
let audio = tracks[1],
  serial = 0,
  timer = 0,
  jobs = [];
function tell(t = "") {
  $("notice").hidden = !t;
  $("notice").textContent = t;
}
function fmt(n) {
  n = Math.max(0, Math.floor(n || 0));
  return Math.floor(n / 60) + ":" + String(n % 60).padStart(2, "0");
}
async function api(url, body) {
  const r = await fetch(url, body === undefined ? {} : { method: "POST", body });
  if (!r.ok)
    throw Error((await r.json().catch(() => ({}))).message || "文件无法打开，检查结果目录是否完整。");
  return r.json();
}
function refresh() {
  const kind = $("reference").value;
  $("guidance").hidden = $("mode").value === "voice";
  $("aiChoice").hidden = kind === "guide";
  $("clarityArea").hidden = $("guidance").hidden || kind === "guide" || !$("neural").checked;
  $("clarityValue").value = $("clarity").value + "%";
  $("samples").hidden = kind === "none";
  $("pickRef").hidden = !["file", "guide"].includes(kind);
  $("sampleTimes").hidden = kind === "guide";
  $("pickRef").textContent = sample?.name || "选择参考音频或视频";
  $("refTip").textContent =
    kind === "file"
      ? "选同一演奏者的清晰独奏，建议 5–15 秒，可用不同旋律。"
      : "从输入原曲开头计时，建议选几个清晰独奏音符。";
  if (kind === "guide")
    $("refTip").textContent = "单音轨须与原曲音高、起止和节奏一致，休止处留静音。音色可以不同。";
  $("keepTitle").textContent = $("protect").value.trim()
    ? "保留原声 · 已标记区间"
    : "保留原声 · 独奏休止";
  $("hint").textContent = hints[$("mode").value];
  $("amount").value = $("strength").value + "%";
  $("clean").value = $("noise").value + "%";
  for (const id of ["strength", "noise", "clarity", "volume"])
    $(id).style.setProperty("--pct", $(id).value + "%");
  for (const a of tracks) a.volume = Number($("volume").value) / 100;
  let s = +$("start").value,
    l = +$("seconds").value;
  $("rangeTitle").textContent =
    "处理范围 · " + (s || l ? fmt(s) + " – " + (l ? fmt(s + l) : "末尾") : "全曲");
}
for (const id of ["mode", "noise", "strength", "clarity", "start", "seconds", "volume"])
  $(id).oninput = refresh;
$("neural").onchange = $("reference").onchange = $("protect").oninput = refresh;
$("pickRef").onclick = () => $("sound").click();
$("sound").onchange = (e) => {
  if (e.target.files.length) sample = e.target.files[0];
  e.target.value = "";
  refresh();
};
function clearMark() {
  keepStart = null;
  $("undo").hidden = true;
  $("keep").textContent = "保留起点";
}
$("undo").onclick = clearMark;
$("reset").onclick = () => {
  $("neural").checked = true;
  for (const [k, v] of Object.entries({
    strength: 96,
    noise: 20,
    clarity: 100,
    start: 0,
    seconds: 0,
    mode: "auto",
    reference: "none",
    refStart: 0,
    refSeconds: 10,
    protect: "",
  }))
    $(k).value = v;
  sample = null;
  clearMark();
  tell();
  refresh();
};
function choose(f, isDemo = false) {
  if (busy || (!f && !isDemo)) return;
  file = f;
  demo = isDemo;
  tell();
  reuse = "";
  clearMark();
  $("protect").value = "";
  refresh();
  $("filename").textContent = demo ? "弦乐练习曲 · 示例.wav" : f.name;
  $("filehint").textContent =
    (demo ? "16 秒 · 小提琴" : (f.size / 1048576).toFixed(1) + " MB") + " · 点击更换";
  $("drop").classList.add("chosen");
  $("go").firstChild.nodeValue = demo ? "提取示例伴奏" : "开始提取";
}
$("demo").onclick = () => choose(null, true);
$("drop").onclick = () => {
  if (!busy) $("file").click();
};
$("file").onchange = (e) => {
  choose(e.target.files[0]);
  e.target.value = "";
};
document.ondragover = (e) => {
  e.preventDefault();
  if (!busy) $("drop").classList.add("over");
};
document.ondragleave = () => $("drop").classList.remove("over");
document.ondrop = (e) => {
  e.preventDefault();
  $("drop").classList.remove("over");
  choose(e.dataTransfer.files[0]);
};
$("help").onclick = () => $("manual").showModal();
$("close").onclick = () => $("manual").close();
$("all").onclick = () => api("folder", "").catch((e) => tell(e.message));
$("open").onclick = () => api("folder?id=" + (data?.id || ""), "").catch((e) => tell(e.message));
function useOriginal(reload = false) {
  if (!data || busy) return;
  if (reload || reuse !== data.id) {
    clearMark();
    $("protect").value = "";
    $("start").value = "0";
    $("seconds").value = "0";
    if (data.options.protect?.length) {
      $("protect").value = data.options.protect
        .map(([a, b]) => [
          Math.max(0, a - data.options.start),
          Math.min(data.duration, b - data.options.start),
        ])
        .filter(([a, b]) => a < b)
        .map(([a, b]) => a + "-" + b)
        .join(", ");
    }
    $("keepArea").open = !!$("protect").value;
    $("strength").value = data.options.strength;
    $("noise").value = data.options.noise;
    $("mode").value = data.options.mode;
    $("clarity").value = data.options.clarity ?? 100;
    if (data.options.reference === "mix" && !data.options.start) {
      $("reference").value = "mix";
      $("refStart").value = data.options.refStart;
      $("refSeconds").value = data.options.refSeconds;
    } else if (!["file", "guide"].includes($("reference").value)) $("reference").value = "none";
  }
  file = null;
  demo = false;
  reuse = data.id;
  $("drop").classList.add("chosen");
  $("filename").textContent = data.name;
  $("filehint").textContent = "当前结果的原曲 · " + fmt(data.duration);
  $("go").firstChild.nodeValue = "重新提取";
  tell();
  refresh();
}
$("reuse").onclick = () => useOriginal(true);
$("toRef").onclick = () => seek(data.options.refStart - data.options.start);
$("mark").onclick = () => {
  useOriginal();
  if ($("mode").value === "voice") $("mode").value = "melody";
  $("reference").value = "mix";
  $("refStart").value = audio.currentTime.toFixed(2);
  refresh();
  $("refSeconds").focus();
};
$("keep").onclick = () => {
  useOriginal();
  const t = +audio.currentTime.toFixed(2);
  if (keepStart === null) {
    keepStart = t;
    $("keep").textContent = "保留终点 · 从 " + fmt(t);
    $("undo").hidden = false;
  } else if (t > keepStart) {
    $("protect").value = [$("protect").value.trim(), keepStart + "-" + t].filter(Boolean).join(", ");
    $("keepArea").open = true;
    clearMark();
    refresh();
    paint();
  } else tell("请将试听位置移到标记的起点之后。");
};

function lock(on) {
  busy = on;
  for (const el of document.querySelectorAll(
    ".config input,.config button,.config select,.edits button",
  ))
    el.disabled = on;
  $("cancel").disabled = false;
  $("progress").hidden = !on;
  $("go").hidden = on;
}
async function poll() {
  try {
    const state = await api("state");
    if (state.state === "running") {
      lock(true);
      $("message").textContent = state.message + " · " + state.percent + "%";
      $("progress").value = state.percent;
      timer = setTimeout(poll, 550);
      return;
    }
    lock(false);
    if (state.state === "done") {
      await recent();
      await load(state.id);
      tell();
    }
    if (state.state === "error") tell(state.message);
    if (state.state === "cancelled") tell("已取消，本次临时文件已清理。");
  } catch (e) {
    lock(false);
    tell(e.message);
  }
}
$("go").onclick = async () => {
  if (!demo && !file && !reuse) {
    $("file").click();
    return;
  }
  if (keepStart !== null) {
    tell("请设置保留终点或取消标记。");
    return;
  }
  if (!["start", "seconds"].every((i) => $(i).checkValidity() && $(i).value !== "")) {
    tell("请填写有效的整数秒数。");
    return;
  }
  const query = new URLSearchParams({ demo, name: file?.name || "demo" });
  const kind = $("mode").value === "voice" ? "none" : $("reference").value;
  if ($("neural").checked && kind !== "guide" && $("mode").value !== "voice") {
    query.set("neural", "1");
    query.set("clarity", $("clarity").value);
  }
  const upload = ["file", "guide"].includes(kind);
  if (upload && (!sample?.size || sample.size > 512 * 1024 * 1024)) {
    tell("请选择不超过 512 MB 的参考文件。");
    return;
  }
  if (kind !== "none") {
    for (const key of kind === "guide" ? [] : ["refStart", "refSeconds"]) {
      if (!$(key).checkValidity() || !$(key).value) {
        tell("检查参考起点和时长，参考时长为 1 至 30 秒。");
        return;
      }
      query.set(key, $(key).value);
    }
    query.set("reference", kind);
  }
  if (reuse) query.set("reuse", reuse);
  if ($("protect").value.trim()) query.set("protect", $("protect").value.trim());
  const body = upload ? new Blob([sample, ...(file ? [file] : [])]) : file || "";
  if (upload) query.set("refBytes", sample.size);
  for (const key of ["mode", "strength", "noise", "start", "seconds"]) query.set(key, $(key).value);
  tell();
  audio.pause();
  lock(true);
  $("message").textContent = "正在读取本地文件";
  $("progress").value = 0;
  try {
    await api("process?" + query, body);
    await poll();
  } catch (e) {
    lock(false);
    tell(e.message);
  }
};
$("cancel").onclick = async () => {
  try {
    await api("cancel", "");
    $("message").textContent = "正在停止…";
  } catch (e) {
    tell(e.message);
  }
};
async function recent() {
  jobs = await api("history");
  $("runs").replaceChildren();
  for (const j of jobs.slice(0, 12)) {
    const btn = document.createElement("button");
    btn.className = "history";
    btn.innerHTML =
      '<b>♫</b><strong></strong><span></span><svg viewBox="0 0 24 24"><use href="#arrow"/></svg>';
    btn.querySelector("strong").textContent = j.name;
    btn.querySelector("span").textContent =
      j.when || j.date.replace(/(\d{4})(\d{2})(\d{2})/, "$1 / $2 / $3");
    btn.onclick = () => load(j.id, true).catch((e) => tell(e.message));
    $("runs").append(btn);
  }
}
async function load(id, compare = false) {
  const n = ++serial,
    r = await api("result?id=" + id);
  if (n !== serial) return;
  const same =
    compare &&
    data &&
    data.name === r.name &&
    data.samples === r.samples &&
    data.options.start === r.options.start;
  const position = same && !audio.ended ? audio.currentTime : 0;
  const playing = same && !audio.paused;
  for (const a of tracks) a.pause();
  clearMark();
  data = r;
  active = same ? active : 1;
  audio = tracks[active];
  $("edit").hidden = false;
  $("title").textContent = r.name.replace(/\.[^.]+$/, "");
  $("eyebrow").textContent =
    "对比试听　/　" +
    (r.options.reference ? "指定参考" : r.options.mode === "auto" ? "自动识别" : "指定模式") +
    " · " +
    r.modeName +
    (r.guidance
      ? " · " +
        { file: "参考音色", mix: "本曲参考", auto: "乐句跟踪", guide: "同步旋律" }[r.guidance.source]
      : r.trebleCleanup
        ? " · 1.2 高频优化"
        : r.transitionCleanup
          ? " · 1.1 换音优化"
          : !r.version && r.mode !== "voice"
            ? " · 旧版"
            : "");
  if (r.refinement)
    $("eyebrow").textContent +=
      " · " +
      r.version +
      " " +
      (r.device?.startsWith("CUDA") ? "CUDA" : r.neural?.enabled ? "CUDA + CPU" : "CPU");
  if (r.guidance?.timbreTracking) $("phraseLabel").title = "按音色跨音区跟踪，短音与持续伴奏分别处理";
  else $("phraseLabel").title = "";
  const ai = r.neural;
  if (ai?.enabled) {
    $("eyebrow").textContent += ai.ensembleProtection ? " · AI 高音复查与合奏保护" : " · AI";
  } else if (ai) $("eyebrow").textContent += " · AI 未启用";
  $("eyebrow").title = [
    r.device,
    r.deviceNote,
    ai?.reason,
    ai?.separator,
    ai?.encoder,
    ai?.enabled ? Object.keys(ai.heads).join(" / ") : "",
  ]
    .filter(Boolean)
    .join(" · ");
  const refTime = r.options.refStart - r.options.start;
  $("toRef").hidden = !(r.guidance?.source === "mix" && refTime >= 0 && refTime < r.duration);
  $("phraseLabel").textContent = r.guidance
    ? (r.guidance.source === "mix"
        ? "参考 " + r.options.refStart + " 秒起 " + r.options.refSeconds + " 秒 · "
        : "") +
      r.phrases.length +
      " 个活动段"
    : "";
  if (ai?.enabled)
    $("phraseLabel").textContent +=
      " · " + (ai.reference === "firstPass" ? "首轮参考 " + fmt(ai.autoStart) : "AI 全频分离");
  if (ai?.clarity) $("phraseLabel").title = "伴奏候选 · " + ai.backingHeads.join(" / ");
  if (ai?.ensembleProtection) $("phraseLabel").title += "　跨音区复查 · " + ai.registerHeads.join(" / ");
  if (ai && !ai.enabled) {
    $("phraseLabel").textContent += " · 已改用乐句跟踪";
    $("phraseLabel").title = ai.reason || "AI 未启用";
  }
  if (r.options.protect?.length)
    $("phraseLabel").textContent += " · 保留 " + r.options.protect.length + " 段";
  $("badge").textContent = fmt(r.duration) + "　·　立体声";
  $("duration").textContent = " / " + fmt(r.duration);
  $("detail").textContent =
    "WAV · 44.1 kHz · 24 bit　 强度 " +
    r.options.strength +
    "%　降噪 " +
    r.options.noise +
    "%" +
    (ai?.clarity != null ? "　高频保留 " + ai.clarity + "%" : "");
  $("save").href = "wav?id=" + id + "&track=1&save=1";
  $("save").download = r.name.replace(/\.[^.]+$/, "") + " - 伴奏.wav";
  $("save").classList.remove("disabled");
  $("play").disabled = false;
  $("charttext").textContent = r.pitch.length ? "主旋律音高" : "人声分离";
  if (r.removed < 0.001) $("charttext").textContent = "移除量很小，请检查模式或强度";
  $("chartnote").querySelector("em").hidden = !r.pitch.length;
  tracks.forEach((a, i) => {
    a.preload = "metadata";
    a.src = "wav?id=" + id + "&track=" + i;
    a.load();
  });
  if (position) audio.currentTime = position;
  select(active);
  paint();
  if (playing) play();
}
function select(i) {
  if (!data) return;
  const t = audio.currentTime,
    playing = !audio.paused;
  if (active !== i) {
    audio.pause();
    active = i;
    audio = tracks[i];
    audio.currentTime = Math.min(t, data.duration);
    if (playing) play();
  }
  for (const b of $("tabs").children) {
    const selected = Number(b.dataset.id) === i;
    b.classList.toggle("selected", selected);
    b.setAttribute("aria-pressed", selected);
  }
  paint();
}
for (const b of $("tabs").children) b.onclick = () => select(Number(b.dataset.id));
function play() {
  audio.play().catch((e) => {
    if (e.name !== "AbortError") tell("无法播放音轨，请检查输出文件或音频设备。");
  });
}
function toggle() {
  if (data) {
    if (audio.paused) play();
    else audio.pause();
  }
}
function seek(v) {
  if (data) {
    audio.currentTime = Math.min(data.duration, Math.max(0, v));
    paint();
  }
}
$("play").onclick = toggle;
$("prev").onclick = () => seek(audio.currentTime - 5);
$("next").onclick = () => seek(audio.currentTime + 5);
document.addEventListener("keydown", (e) => {
  if (
    $("manual").open ||
    e.target.matches("input,select,textarea") ||
    e.ctrlKey ||
    e.altKey ||
    e.metaKey
  )
    return;
  if (e.code === "Space") {
    e.preventDefault();
    toggle();
  } else if ("123".includes(e.key) && e.key.length === 1) select(Number(e.key) - 1);
  else if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
    e.preventDefault();
    seek(audio.currentTime + (e.key === "ArrowRight" ? 5 : -5));
  }
});
const wave = $("wave"),
  ctx = wave.getContext("2d");
let raf;
let lastFrame = 0;
function drawLoop(now) {
  if (now === undefined || now - lastFrame >= 33) {
    lastFrame = now || 0;
    paint();
  }
  if (!audio.paused) raf = requestAnimationFrame(drawLoop);
}
for (const a of tracks) {
  for (const type of ["play", "pause", "ended", "seeked", "loadedmetadata"])
    a.addEventListener(type, () => {
      if (a !== audio) return;
      $("play")
        .querySelector("use")
        .setAttribute("href", a.paused ? "#playicon" : "#pauseicon");
      cancelAnimationFrame(raf);
      drawLoop();
    });
}
// The pitch line is static. Rasterize once per song, canvas size and DPI.
let contourCache = null;
function contour(points, w, h, d, dur) {
  if (
    contourCache?.points === points &&
    contourCache.w === w &&
    contourCache.h === h &&
    contourCache.d === d
  )
    return contourCache.layer;
  const layer = document.createElement("canvas");
  layer.width = wave.width;
  layer.height = wave.height;
  const pen = layer.getContext("2d");
  pen.setTransform(d, 0, 0, d, 0, 0);
  pen.strokeStyle = "#ffc57c";
  pen.lineWidth = 1.65;
  let last = null;
  pen.beginPath();
  for (const [sec, f, c] of points) {
    if (!f || c < 0.28) {
      last = null;
      continue;
    }
    const p = (sec / dur) * w,
      y = 152 - Math.log2(f / 80) * 6.4;
    if (last && Math.abs(last[1] - y) < 7) {
      pen.moveTo(...last);
      pen.lineTo(p, y);
    } else {
      pen.moveTo(p, y);
      pen.lineTo(p + 1, y);
    }
    last = [p, y];
  }
  pen.stroke();
  contourCache = { points, w, h, d, layer };
  return layer;
}
function paint() {
  if (!data) return;
  const w = wave.clientWidth,
    h = wave.clientHeight,
    d = window.devicePixelRatio || 1;
  if (wave.width !== Math.round(w * d) || wave.height !== Math.round(h * d)) {
    wave.width = w * d;
    wave.height = h * d;
  }
  ctx.setTransform(d, 0, 0, d, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const t = audio.currentTime || 0,
    dur = data.duration,
    x = (t / dur) * w,
    mid = data.pitch.length ? 61 : 77;
  function shade(a, b, color) {
    ctx.fillStyle = color;
    ctx.fillRect((a * w) / dur, 10, ((b - a) * w) / dur, h - 34);
  }
  const pending = reuse === data.id;
  const opts = data.options;
  if (opts.reference === "mix")
    shade(opts.refStart - opts.start, opts.refStart - opts.start + opts.refSeconds, "#ffc57c1c");
  for (const [a, b] of opts.protect || []) shade(a - opts.start, b - opts.start, "#baf68830");
  if (pending && keepStart !== null) shade(keepStart, t, "#baf68842");
  $("time").textContent = fmt(t);
  wave.setAttribute("aria-valuemax", dur);
  wave.setAttribute("aria-valuenow", t);
  function line(x, y, a, b, color, width = 1) {
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.moveTo(x, y);
    ctx.lineTo(a, b);
    ctx.stroke();
  }
  const ticks = w < 490 ? 4 : 8;
  ctx.font = "11px Consolas,monospace";
  ctx.fillStyle = "#9ab8ac";
  for (let i = 0; i <= ticks; i++) {
    const pos = (i / ticks) * w;
    line(pos, 10, pos, h - 24, "#27453e");
    ctx.textAlign = i === 0 ? "left" : i === ticks ? "right" : "center";
    ctx.fillText(fmt((i * dur) / ticks), pos, h - 6);
  }
  const bars = data.bars[active],
    peak = Math.max(...data.bars[0], 0.005);
  const count = Math.max(1, Math.floor(w / 3));
  for (let i = 0; i < count; i++) {
    let level = 0;
    for (let j = Math.floor((i * bars.length) / count); j < ((i + 1) * bars.length) / count; j++)
      level = Math.max(level, bars[j] || 0);
    const a = Math.max(1, Math.min(1, (level / peak) ** 0.72) * (mid - 9));
    const pos = (i * w) / count + 1;
    line(
      pos,
      mid - a,
      pos,
      mid + a,
      pos <= x ? "#cdf99a" : ["#b8cfca", "#68d6b1", "#b2adeb"][active],
      2,
    );
  }
  if (data.pitch.length) ctx.drawImage(contour(data.pitch, w, h, d, dur), 0, 0, w, h);
  line(Math.max(1, x), 4, Math.max(1, x), h - 22, "#f4fff1", 1.5);
  ctx.fillStyle = "#f4fff1";
  ctx.beginPath();
  ctx.arc(Math.max(2, x), 6, 3.2, 0, 2 * Math.PI);
  ctx.fill();
}
function position(e) {
  const rect = wave.getBoundingClientRect();
  return Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
}
wave.onpointerdown = (e) => {
  if (!data) return;
  dragging = true;
  resume = !audio.paused;
  audio.pause();
  wave.setPointerCapture(e.pointerId);
  seek(position(e) * data.duration);
};
wave.onpointermove = (e) => {
  if (!data) return;
  const t = position(e) * data.duration;
  if (dragging) seek(t);
  const tip = $("hover");
  tip.hidden = false;
  tip.style.left = Math.min(wave.clientWidth - 90, position(e) * wave.clientWidth) + "px";
  const pt = data.pitch[Math.round((t / data.duration) * data.pitch.length)];
  tip.textContent = fmt(t) + (pt && pt[1] && pt[2] > 0.28 ? " · " + Math.round(pt[1]) + " Hz" : "");
};
wave.onpointerleave = () => ($("hover").hidden = true);
wave.onpointerup = wave.onpointercancel = () => {
  if (dragging && resume) play();
  dragging = false;
  $("hover").hidden = true;
};
new ResizeObserver(paint).observe(wave);
async function init() {
  refresh();
  await recent();
  if (jobs.length) await load(jobs[0].id);
  else {
    $("title").textContent = "等待提取";
    $("play").disabled = true;
    $("save").classList.add("disabled");
  }
  if ((await api("state")).state === "running") poll();
  setInterval(() => api("state").catch(() => tell("本地服务已关闭，请重新启动弦外。")), 30000);
}
init().catch((e) => tell(e.message));
