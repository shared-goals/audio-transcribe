// One window: the library, the viewer of a chosen recording, and the two write paths — a live
// session and the import of a finished recording. Every invoke reports into the banner or the
// pane it belongs to, so a backend error never leaves an empty window.
const { invoke } = window.__TAURI__.core;
const convertFileSrc = window.__TAURI__.core.convertFileSrc;
const { listen } = window.__TAURI__.event;

const $ = (id) => document.getElementById(id);
const banner = $("banner");
const player = $("player");
const sessionPlayer = $("session-player");
const replies = $("replies");

const SOURCE = { import: "импорт", live: "сеанс", vault: "Vault" };

/// Both selectors remember the last choice: the operator picks a backend once, not per recording.
function rememberAsr() {
  for (const [id, key] of [["src-asr", "asr.record"], ["imp-asr", "asr.import"]]) {
    const select = $(id);
    const saved = localStorage.getItem(key);
    if (saved && [...select.options].some((option) => option.value === saved)) {
      select.value = saved;
    }
    select.addEventListener("change", () => localStorage.setItem(key, select.value));
  }
}

const impList = $("imp-list");
const impDone = $("imp-done");
const impTabAudio = $("imp-tab-audio");
const impTabDone = $("imp-tab-done");
const impTabNote = $("imp-tab-note");
const deleteButton = $("delete");

// Two strips of bars, one per source: the history reads as speech, not as a single moving pill.
const waves = {
  mic: { canvas: $("wave-mic"), levels: [] },
  system: { canvas: $("wave-system"), levels: [] },
};

function redrawWaves() {
  for (const wave of Object.values(waves)) drawWave(wave);
}

function resetWaves() {
  for (const wave of Object.values(waves)) {
    wave.levels.length = 0;
  }
  redrawWaves();
}

function pushLevel(source, share) {
  const wave = waves[source];
  if (!wave) return;
  wave.levels.push(Math.max(0, Math.min(1, share)));
  if (wave.levels.length > 120) wave.levels.shift();
  drawWave(wave);
}

function drawWave(wave) {
  const canvas = wave.canvas;
  if (!canvas || !canvas.getContext) return;
  const ctx = canvas.getContext("2d");
  const { width, height } = canvas;
  ctx.clearRect(0, 0, width, height);
  const step = 2; // 1 px bar + 1 px gap, the voice-memo proportion
  const bars = Math.floor(width / step);
  const shown = wave.levels.slice(Math.max(0, wave.levels.length - bars));
  const offset = bars - shown.length;
  // Grey with alpha rather than fixed hex: the window follows the system theme, and a light grey
  // line on a light background is the same as no line at all.
  const ink = getComputedStyle(document.body).color || "#888";
  // The baseline is what makes an empty strip read as a strip rather than as a gap.
  ctx.fillStyle = "rgba(127, 127, 127, 0.45)";
  for (let index = 0; index < bars; index += 1) {
    ctx.fillRect(index * step, height / 2, 1, 2);
  }
  shown.forEach((level, index) => {
    const barHeight = Math.max(2, level * (height - 2));
    ctx.fillStyle = index === shown.length - 1 ? ink : "rgba(127, 127, 127, 0.85)";
    ctx.fillRect((offset + index) * step, (height - barHeight) / 2, 1, barHeight);
  });
}

function fmt(seconds) {
  const whole = Math.max(0, Math.floor(Number(seconds) || 0));
  const h = Math.floor(whole / 3600);
  const m = Math.floor((whole % 3600) / 60);
  const r = whole % 60;
  return h > 0
    ? `${h}:${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`
    : `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

function showBanner(text, warn = false) {
  banner.textContent = text;
  banner.classList.toggle("warn", warn);
  banner.hidden = false;
}

function hideBanner() {
  banner.hidden = true;
}

// ---- три области окна ----
let mode = "viewer";

function setMode(next) {
  mode = next;
  document.body.dataset.mode = next;
  $("open-record").classList.toggle("current", next === "record");
  $("open-import").classList.toggle("current", next === "import");
  $("tab-view").hidden = next !== "viewer";
  $("tab-import").hidden = next !== "import";
  $("tab-record").hidden = next !== "record";
  if (next !== "viewer") stopPlayback();
  if (next === "record") redrawWaves();
  if (next === "import") scanRecordings();
}

// ---- боковая панель: библиотека ----
let library = [];
let currentStem = null;

function dateText(entry) {
  return entry.date || "без даты";
}

// `duration` is the library row's own display value, `duration_s` the player's seconds.
function durationText(value) {
  if (value === null || value === undefined || value === "") return "—";
  return typeof value === "number" ? fmt(value) : String(value);
}

function speakersText(value) {
  const count = Array.isArray(value) ? value.length : Number(value);
  return Number.isFinite(count) ? `${count} спик.` : "—";
}

function libraryRow(entry) {
  const li = document.createElement("li");
  li.classList.toggle("active", entry.stem === currentStem);
  const title = document.createElement("div");
  title.textContent = entry.title || entry.stem;
  const meta = document.createElement("div");
  meta.className = "meta";
  const badge = document.createElement("span");
  badge.className = "badge";
  badge.textContent = SOURCE[entry.source] || entry.source || "—";
  meta.append(`${dateText(entry)} · ${durationText(entry.duration)} · ${speakersText(entry.speakers)} `, badge);
  li.append(title, meta);
  if (!entry.has_audio) {
    const note = document.createElement("div");
    note.className = "noaudio";
    note.textContent = "аудио не найдено";
    li.append(note);
  }
  li.addEventListener("click", () => openRecording(entry.stem));
  return li;
}

// The sidebar keeps its own tab per source: a written file and a live session are different work.
let sideTab = "live";
let sideTabChosen = false;
const sideButtons = { live: $("side-sessions"), import: $("side-files"), vault: $("side-vault") };

function setSideTab(next) {
  sideTab = next;
  sideTabChosen = true;
  for (const [source, button] of Object.entries(sideButtons)) {
    button.classList.toggle("current", source === next);
  }
  renderLibrary();
}

function entriesOfSideTab() {
  // A typed filter is a search over everything: a name on another tab must not answer "не найдено".
  const query = $("filter").value.trim();
  if (query) return library;
  return library.filter((entry) => (entry.source || "live") === sideTab);
}

function renderLibrary() {
  const query = $("filter").value.trim().toLowerCase();
  const list = $("meetings");
  list.replaceChildren();
  const ofTab = entriesOfSideTab();
  sideButtons.vault.hidden = !workspace.vault;
  sideButtons.live.textContent = `сеансы ${library.filter((e) => (e.source || "live") === "live").length}`;
  sideButtons.import.textContent = `файлы ${library.filter((e) => e.source === "import").length}`;
  sideButtons.vault.textContent = `Vault ${library.filter((e) => e.source === "vault").length}`;
  const visible = ofTab.filter(
    (entry) => !query || `${entry.title || ""} ${entry.stem}`.toLowerCase().includes(query),
  );
  if (visible.length === 0) {
    const li = document.createElement("li");
    li.className = "meta";
    const empty = { live: "сеансов нет", import: "файлов нет", vault: "встреч Vault нет" }[sideTab];
    li.textContent = query ? "Ничего не найдено" : empty;
    list.append(li);
    return;
  }
  for (const entry of visible) list.append(libraryRow(entry));
}

// The window's own workspace: whether a Vault is configured and where recordings are looked for.
// The folder itself is the backend's answer; the empty fallback only keeps the input usable.
let workspace = { vault: null, recordings_dir: "" };

async function loadWorkspace() {
  try {
    workspace = await invoke("window_info");
  } catch (error) {
    workspace = { vault: null, recordings_dir: "" };
    showBanner(`рабочая папка не прочиталась: ${error}`, true);
  }
  if (workspace.recordings_dir) $("imp-dir").value = workspace.recordings_dir;
}

// `~/.audio-transcribe/imports/<stem>.md` → `<stem>`, so the fresh import opens in the viewer.
function stemOf(path) {
  const name = String(path || "").split("/").pop() || "";
  // Any extension, not just `.md`: the import list hands over audio file names too.
  return name.replace(/\.[^.]+$/, "");
}

// The viewer's empty state: the delete path and an open error both land here.
/// Nothing in the header may describe the previous recording while another one is being
/// transcribed: the operator reads it as the result and thinks the import did nothing.
function showProcessing(name) {
  clearViewer();
  importProgress = null;
  $("title").textContent = `обрабатываю: ${name}`;
  // The progress listener fills this in; until the first report, say only that work started.
  $("meta").textContent = "распознавание началось…";
}

function clearViewer() {
  current = null;
  currentStem = null;
  disarmDelete();
  $("title").textContent = "Выберите запись";
  $("meta").textContent = "";
  $("paths").replaceChildren();
  $("paths").hidden = true;
  $("audio-note").hidden = true;
  $("modes").hidden = true;
  player.removeAttribute("src");
  player.hidden = true;
  deleteButton.hidden = true;
  $("to-vault").hidden = true;
  renderSegments();
}

// One way to say "the previous copy is here", for a redo and a re-import.
function parkedSuffix(parked) {
  return parked?.trash ? ` · старая копия: ${parked.trash}` : "";
}

// One way to say "part of it did not move", for both the delete and the Vault copy.
function failedSuffix(failed) {
  return failed?.length ? ` (не всё: ${failed.join("; ")})` : "";
}

// Two clicks instead of `confirm()`: the Tauri webview does not show JS dialogs, so a modal here
// silently returns false and the button looks dead.
let deleteArmed = false;
let deleteTimer = 0;

function disarmDelete() {
  deleteArmed = false;
  clearTimeout(deleteTimer);
  deleteButton.textContent = "Удалить";
  deleteButton.classList.remove("armed");
}

async function deleteRecording() {
  if (!currentStem) return;
  if (!deleteArmed) {
    // First click arms it for four seconds; the timer puts the button back on its own.
    deleteArmed = true;
    deleteButton.textContent = "Точно удалить?";
    deleteButton.classList.add("armed");
    const entry = current.entry || {};
    $("status").textContent =
      (entry.source || "live") === "live"
        ? "Удалить сеанс? Каталог сеанса уедет целиком, вместе с записью audio.wav."
        : "Удалить транскрипцию? Заметка уедет в ~/.audio-transcribe/trash, аудиофайл останется на месте.";
    deleteTimer = setTimeout(disarmDelete, 4000);
    return;
  }
  disarmDelete();
  try {
    const result = await invoke("delete_recording", { stem: currentStem });
    addLog(`удалено в корзину: ${(result.moved || []).join(", ")}`);
    clearViewer();
    $("status").textContent = `Транскрипция убрана в корзину: ${result.trash}` + failedSuffix(result.failed);
    await loadLibrary();
    if (impTab === "done") renderDone();
  } catch (error) {
    $("status").textContent = `Удалить не удалось: ${error}`;
  }
}

async function sendToVault() {
  if (!currentStem) return;
  try {
    const result = await invoke("send_to_vault", { stem: currentStem });
    $("status").textContent =
      `Скопировано в Vault: ${(result.copied || []).length} файл(ов)` +
      (result.moved?.length ? ", локальная копия убрана" : "") +
      failedSuffix(result.failed);
    addLog(`в Vault: ${(result.copied || []).join(", ")}`);
    // The import copy is gone, so the same stem now resolves to the Vault note: reopen it.
    await loadLibrary();
    await openRecording(currentStem);
  } catch (error) {
    $("status").textContent = `В Vault не отправлено: ${error}`;
  }
}

async function loadLibrary() {
  try {
    library = await invoke("library");
  } catch (error) {
    library = [];
    showBanner(`библиотека не прочиталась: ${error}`, true);
  }
  // Never show an empty tab while another one holds the newest recording — but do not overrule a
  // tab the operator picked by hand.
  if (library.length > 0 && !sideTabChosen && entriesOfSideTab().length === 0) {
    const newest = library[0].source || "live";
    if (newest !== sideTab) {
      sideTab = newest;
      for (const [source, button] of Object.entries(sideButtons)) {
        button.classList.toggle("current", source === sideTab);
      }
    }
  }
  renderLibrary();
}

// ---- просмотр записи ----
let current = null; // {entry, segments, audio_url, duration_s, attribution_version}
let playMode = "segment";
let activeIndex = -1;
let stopAt = null;
let playToken = 0;

function renderHead() {
  const entry = current.entry || {};
  $("title").textContent = entry.title || entry.stem || "запись";
  const recording = durationText(current.duration_s ?? entry.duration);
  // A session clock can overrun its recording; say it here, or the header and the rows look broken.
  const shorter =
    Number.isFinite(current.transcript_end_s) && current.transcript_end_s
      ? `${recording} (транскрипт до ${fmt(current.transcript_end_s)})`
      : recording;
  $("meta").textContent = [
    dateText(entry),
    shorter,
    speakersText(entry.speakers),
    SOURCE[entry.source] || entry.source || "—",
  ].join(" · ");
  // Which file is playing, and which note it belongs to: the list only shows a name.
  const audioPath = current.audio_path;
  const paths = $("paths");
  paths.replaceChildren();
  const addPath = (label, value) => {
    if (!value) return;
    const line = document.createElement("span");
    line.textContent = `${label} ${value}`;
    line.title = value;
    paths.append(line);
  };
  addPath("аудио:", audioPath || "не найдено");
  // A live session is a directory with draft.md inside; a note is a .md file with frontmatter.
  const notePath = current.note_path;
  if (notePath && notePath !== audioPath) {
    const isSession = entry.source === "live";
    addPath(isSession ? "сеанс:" : "заметка:", notePath);
  }
  paths.hidden = paths.children.length === 0;
  // An imported recording reaches the Vault only when the operator says so.
  const inVault = entry.source === "vault";
  $("to-vault").hidden = !workspace.vault || inVault;
  // Deleting a Vault meeting would move the canon out of the Vault: it is refused in Rust too.
  deleteButton.hidden = !currentStem || inVault;
  const hasAudio = Boolean(current.audio_url);
  $("audio-note").hidden = hasAudio;
  $("modes").hidden = !hasAudio;
  player.hidden = !hasAudio;
  if (hasAudio) {
    playedUrl = current.audio_url;
    player.src = current.audio_url;
  } else {
    player.removeAttribute("src");
  }
}

function renderSegments() {
  const segments = current?.segments ?? [];
  const list = $("segments");
  list.replaceChildren();
  $("segments-head").hidden = segments.length === 0;
  const empty = $("empty");
  empty.hidden = segments.length > 0;
  empty.textContent = current ? "В транскрипте нет реплик." : "Выберите запись из списка.";
  for (let index = 0; index < segments.length; index += 1) {
    const segment = segments[index];
    const li = document.createElement("li");
    li.dataset.index = String(index);
    const time = document.createElement("span");
    time.className = "time";
    time.textContent = `${fmt(segment.start)}–${fmt(segment.end)}`;
    const speaker = document.createElement("span");
    speaker.className = "speaker";
    speaker.append(document.createTextNode(segment.label || segment.speaker || "—"));
    if (segment.label && segment.speaker && segment.label !== segment.speaker) {
      const machine = document.createElement("small");
      machine.textContent = ` ${segment.speaker}`;
      speaker.append(machine);
    }
    // A machine label is the only one worth correcting: a named speaker is what the note says.
    const editable = String(segment.speaker || "").startsWith("SPEAKER_");
    speaker.classList.toggle("editable", editable);
    if (editable) speaker.title = "нажмите, чтобы исправить спикера";
    const text = document.createElement("span");
    text.className = "text";
    if (segment.uncertain) {
      const flag = document.createElement("span");
      flag.className = "flags";
      flag.textContent = "⚠";
      flag.title = "границы реплики — эвристика по таймингам слов";
      text.append(flag);
    }
    text.append(document.createTextNode(segment.text || ""));
    // A reply the recording does not reach: the session clock ran past the audio, so there is
    // nothing to seek to. Say it on the row instead of a click that does nothing.
    const playable = segment.playable !== false;
    if (!playable) {
      li.classList.add("no-audio");
      time.title = "этой реплики нет в записи: транскрипт длиннее аудио";
    }
    li.append(time, speaker, text);
    speaker.addEventListener("click", (event) => {
      if (!editable) return;
      event.stopPropagation();
      openCorrection(index);
    });
    li.addEventListener("click", () => {
      if (!playable) {
        $("status").textContent = "Этой реплики нет в записи: транскрипт длиннее аудио.";
        return;
      }
      playSegment(index);
    });
    list.append(li);
  }
}

function markActive(index, scroll = false) {
  if (index === activeIndex) return;
  activeIndex = index;
  for (const element of document.querySelectorAll("#segments li.active")) element.classList.remove("active");
  const row = document.querySelector(`#segments li[data-index="${index}"]`);
  if (!row) return;
  row.classList.add("active");
  if (scroll) row.scrollIntoView({ block: "nearest" });
}

function indexAt(time) {
  const segments = current?.segments ?? [];
  let found = -1;
  for (let index = 0; index < segments.length; index += 1) {
    if (segments[index].start <= time) found = index;
    else break;
  }
  return found;
}

function stopPlayback() {
  stopAt = null;
  player.pause();
  for (const element of document.querySelectorAll("#segments li.playing")) element.classList.remove("playing");
}

function showPlayerError() {
  const error = player.error;
  if (!error) return;
  const codes = {
    1: "воспроизведение прервано",
    2: "ошибка сети",
    3: "ошибка декодирования",
    4: "формат или источник не поддерживается",
  };
  $("status").textContent = `Плеер: ${codes[error.code] || "ошибка"}${error.message ? ` (${error.message})` : ""}.`;
}

player.addEventListener("error", showPlayerError);

// Which file the player holds: a two-track session switches between audio.wav and system.wav.
let playedUrl = null;

async function playSegment(index) {
  const segment = current?.segments?.[index];
  if (!segment) return;
  const url = segment.source === "система" && current.system_url ? current.system_url : current.audio_url;
  if (!url) {
    $("status").textContent = "аудио не найдено: реплику не проиграть.";
    return;
  }
  const token = ++playToken;
  stopPlayback();

  // The backend pads the utterance: play_start/play_end already carry it, so add nothing here.
  const start = segment.play_start ?? segment.start;
  const end = segment.play_end ?? segment.end;
  const apply = () => {
    if (token !== playToken) return;
    stopAt = playMode === "segment" ? end : null;
    markActive(index, true);
    try {
      player.currentTime = start;
    } catch (error) {
      $("status").textContent = `Не удалось перейти к ${Number(start).toFixed(1)} с: ${error.message}`;
      return;
    }
    document.querySelector(`#segments li[data-index="${index}"]`)?.classList.add("playing");
    player.play().catch((error) => {
      $("status").textContent = `Не удалось начать воспроизведение: ${error.message}`;
    });
  };

  if (playedUrl !== url) {
    playedUrl = url;
    player.src = url;
  }
  if (player.readyState >= 1) {
    apply();
    return;
  }
  // `loadedmetadata` may already have fired between opening the recording and the click, so poll
  // as well; otherwise playback silently waits forever.
  let attempts = 0;
  const waitReady = () => {
    if (token !== playToken) return;
    if (player.readyState >= 1) {
      apply();
      return;
    }
    if (attempts++ > 50) {
      $("status").textContent = "Аудио не готово: файл не открывается.";
      return;
    }
    setTimeout(waitReady, 100);
  };
  waitReady();
}

player.addEventListener("timeupdate", () => {
  if (stopAt !== null && player.currentTime >= stopAt) {
    stopPlayback();
    return;
  }
  if (playMode === "continue" && !player.paused) markActive(indexAt(player.currentTime), true);
});

async function openRecording(stem) {
  setMode("viewer");
  disarmDelete();
  stopPlayback();
  playToken += 1;
  activeIndex = -1;
  correcting = -1;
  $("correction").hidden = true;
  $("status").textContent = "Загружаю сегменты…";
  try {
    const opened = await invoke("open", { stem });
    current = { ...opened, segments: opened.segments || [], audio_url: opened.audio_url || null };
    currentStem = stem;
    renderHead();
    renderSegments();
    $("status").textContent =
      `${current.segments.length} реплик. Клик по реплике проигрывает её интервал; ⚠ — границы по таймингам слов.`;
  } catch (error) {
    clearViewer();
    $("title").textContent = "Не удалось открыть запись";
    $("status").textContent = `Ошибка: ${error}`;
  }
  renderLibrary();
}

// ---- правка спикера ----
let actors = [];
let correcting = -1;

function renderCorrection() {
  const segment = current?.segments?.[correcting];
  if (!segment) {
    $("correction").hidden = true;
    return;
  }
  const select = $("correction-speaker");
  select.replaceChildren();
  const placeholder = document.createElement("option");
  placeholder.value = "";
  placeholder.textContent = actors.length ? "— не менять —" : "— карточек спикеров нет —";
  select.append(placeholder);
  for (const actor of actors) {
    const option = document.createElement("option");
    option.value = actor.slug;
    option.textContent = actor.name;
    select.append(option);
  }
  const clusterSize = current.segments.filter((item) => item.speaker === segment.speaker).length;
  $("correction-cluster").checked = false;
  $("correction-cluster-label").title =
    `Переписать все ${clusterSize} реплик кластера ${segment.speaker}`;
  $("correction-cluster-text").textContent = `весь кластер ${segment.speaker} (${clusterSize})`;
  $("correction-target").textContent =
    `Реплика ${correcting + 1} (${fmt(segment.start)}–${fmt(segment.end)}), сейчас ${segment.label || segment.speaker}`;
  $("correction").hidden = false;
}

function openCorrection(index) {
  correcting = index;
  $("status").textContent = "Правка спикера: известный спикер, «весь кластер» или новая метка.";
  renderCorrection();
}

async function submitCorrection(event) {
  event.preventDefault();
  const segment = current?.segments?.[correcting];
  if (!segment) {
    $("status").textContent = "выберите реплику для правки";
    return;
  }
  const free = $("correction-label").value.trim();
  const actor = actors.find((item) => item.slug === $("correction-speaker").value);
  const label = free || (actor ? `[[actors/${actor.slug}|${actor.name}]]` : null);
  if (!label) {
    $("status").textContent = "выберите известного спикера или введите новую метку.";
    return;
  }
  // «весь кластер» carries the segment's own bounds; a single segment carries its position.
  const scope = $("correction-cluster").checked
    ? { kind: "cluster", start: segment.start, end: segment.end }
    : { kind: "segment", index: correcting };
  const button = $("correction-submit");
  button.disabled = true;
  $("status").textContent = "Сохраняю версию…";
  try {
    // The version the window saw goes along, so a stale edit is refused instead of overwriting.
    const result = await invoke("correct", {
      stem: currentStem,
      scope,
      label,
      speaker: segment.speaker || null,
      baseVersion: current.attribution_version ?? null,
    });
    current.segments = result.segments || current.segments;
    current.attribution_version = result.version ?? current.attribution_version;
    $("correction-label").value = "";
    correcting = -1;
    $("correction").hidden = true;
    renderSegments();
    $("status").textContent = `Версия ${result.version ?? "—"} сохранена: ${result.note_path ?? ""}`;
  } catch (error) {
    $("status").textContent = `Правка отклонена: ${error}`;
  } finally {
    button.disabled = false;
  }
}

// ---- импорт готовой записи ----
let picked = null;
let importing = false;
/// When the running import started, so the progress event can say how much is left.
let importStartedAt = 0;
/// The last reported progress, re-rendered by the ticker so the clock keeps moving.
let importProgress = null;

/// One place that formats the running import: stage, share, what is left, what has passed.
function renderImportProgress() {
  if (!importStartedAt) return;
  const elapsed = (Date.now() - importStartedAt) / 1000;
  const line = importProgress
    ? [
        `${importProgress.stage} · ${importProgress.percent} %`,
        importProgress.eta >= 1 ? `осталось ~${fmt(importProgress.eta)}` : null,
        `прошло ${fmt(elapsed)}`,
      ]
        .filter(Boolean)
        .join(" · ")
    : `обрабатываю · прошло ${fmt(elapsed)}`;
  $("imp-hint").textContent = line;
  $("meta").textContent = line;
}
// A system-only session shows a standing banner; it must go when the session ends.
let systemOnlySession = false;
// «аудио в папке» — что можно распознать, «распознанные» — что уже готово.
let impTab = "audio";

function setImportTab(next) {
  impTab = next;
  impTabAudio.classList.toggle("current", next === "audio");
  impTabDone.classList.toggle("current", next === "done");
  impList.hidden = next !== "audio";
  impDone.hidden = next !== "done";
  if (next === "done") renderDone();
  else scanRecordings();
}

function importQuery() {
  return $("imp-filter").value.trim().toLowerCase();
}

function renderDone() {
  impDone.replaceChildren();
  const query = importQuery();
  const done = library.filter(
    (entry) => !query || `${entry.title || ""} ${entry.stem}`.toLowerCase().includes(query),
  );
  impTabNote.textContent = done.length ? `${done.length} записей` : "пока ничего не распознано";
  for (const entry of done) {
    const li = document.createElement("li");
    li.className = "recording";
    // The source is what matters here: an import, a live session and a Vault note look alike.
    const source = SOURCE[entry.source] || entry.source || "";
    li.textContent = `${entry.title || entry.stem} · ${entry.date || ""} ${entry.duration || ""} · ${source}`.trim();
    li.title = entry.note_path;
    li.addEventListener("click", () => openRecording(entry.stem));
    // Redo is its own action: the cached transcript would be reused otherwise. A live session has no
    // note artifact to rewrite — its re-run is `live --file`, not the pipeline — so no button there.
    if (entry.audio_path && entry.source === "import") {
      const again = document.createElement("button");
      again.type = "button";
      again.className = "again";
      again.textContent = "пересобрать";
      again.title = `Пересобрать заново из ${entry.audio_path}`;
      again.addEventListener("click", (event) => {
        event.stopPropagation();
        redoImport(entry);
      });
      li.append(again);
    }
    impDone.append(li);
  }
}

async function scanRecordings() {
  hideBanner();
  impList.replaceChildren();
  if (impTab !== "audio") return;
  const dir = $("imp-dir").value.trim();
  try {
    const files = await invoke("recordings", { dir });
    if (files.length === 0) {
      $("imp-hint").textContent = "в папке нет аудио";
      return;
    }
    const query = importQuery();
    const visible = files.filter((file) => !query || file.name.toLowerCase().includes(query));
    $("imp-hint").textContent = query ? `${visible.length} из ${files.length}` : `${files.length} записей`;
    for (const file of visible) {
      const item = document.createElement("li");
      item.className = "recording";
      // A file that already has a transcript is marked, so nobody runs it twice by accident.
      const known = library.some((entry) => file.name.startsWith(entry.stem));
      item.textContent = `${file.name} · ${file.size_mb} МБ${known ? " · уже распознан" : ""}`;
      item.title = file.path;
      if (picked === file.path) item.classList.add("current");
      item.addEventListener("click", () => {
        picked = file.path;
        for (const other of $("imp-list").children) other.classList.toggle("current", other === item);
        $("imp-hint").textContent = file.name;
      });
      $("imp-list").append(item);
    }
  } catch (error) {
    $("imp-hint").textContent = "";
    showBanner(`папка не прочиталась: ${error}`, true);
  }
}

// Re-run one recording with the cache ignored, then open the fresh transcript.
async function redoImport(entry) {
  if (importing) return;
  importing = true;
  $("imp-stop").hidden = false;
  hideBanner();
  const started = Date.now();
  importStartedAt = started;
  showProcessing(entry.title || entry.stem);
  $("imp-hint").textContent = `пересобираю ${entry.title || entry.stem}`;
  const tick = setInterval(renderImportProgress, 500);
  try {
    // `import_audio` parks the old artifact itself and runs with `force`: the window cannot be the
    // only thing standing between a reviewed note and an in-place overwrite.
    const knownSpeakers = entry.speakers || 0;
    const diarized = knownSpeakers > 0;
    const result = await invoke("import_audio", {
      path: entry.audio_path,
      diarize: diarized,
      speakers: diarized ? knownSpeakers : null,
      force: true,
      asr: $("imp-asr").value,
    });
    $("imp-hint").textContent = `готово за ${fmt((Date.now() - started) / 1000)}`;
    addLog(
      `пересобрано: ${result.note_path}` +
        (result.denoise_chain ? ` · денойз: ${result.denoise_chain}` : "") +
        parkedSuffix(result.parked),
    );
    await loadLibrary();
    await openRecording(stemOf(result.note_path));
    renderDone();
  } catch (error) {
    $("imp-hint").textContent = "";
    clearViewer();
    const stopped = /остановлен/.test(String(error));
    showBanner(stopped ? `пересборка остановлена: ${error}` : `пересборка не удалась: ${error}`, !stopped);
    addLog(stopped ? "пересборка остановлена" : `пересборка не удалась: ${error}`);
    await loadLibrary();
  } finally {
    importing = false;
    importStartedAt = 0;
    $("imp-stop").hidden = true;
    clearInterval(tick);
  }
}


/// Import progress: the run reports the share it has done, the estimate is elapsed / share.
function watchImportProgress() {
  listen("import-progress", (event) => {
    if (!importing || !importStartedAt) return;
    const { fraction, stage, eta_s: eta } = event.payload || {};
    const labels = {
      preprocess: "готовлю запись",
      transcribe: "распознаю",
      diarize: "размечаю спикеров",
      format: "собираю заметку",
    };
    importProgress = {
      stage: labels[stage] || "обрабатываю",
      percent: Math.round((fraction || 0) * 100),
      eta,
    };
    renderImportProgress();
  });
}

async function runImport() {
  if (importing) return;
  if (!picked) {
    showBanner("выберите запись в списке", true);
    return;
  }
  hideBanner();
  importing = true;
  $("imp-run").disabled = true;
  $("imp-stop").hidden = false;

  const started = Date.now();
  importStartedAt = started;
  showProcessing(picked.split("/").pop() || picked);
  const tick = setInterval(renderImportProgress, 500);
  try {
    // A second import of the same recording parks its old artifact inside `import_audio`; the
    // window only reports where it went.
    const result = await invoke("import_audio", {
      path: picked,
      diarize: $("imp-diarize").checked,
      speakers: $("imp-diarize").checked ? Number($("imp-speakers").value) || null : null,
      force: false,
      asr: $("imp-asr").value,
    });
    $("imp-hint").textContent = `готово за ${fmt((Date.now() - started) / 1000)}`;
    addLog(
      `импорт готов: ${result.note_path}` +
        (result.denoise_chain ? ` · денойз: ${result.denoise_chain}` : "") +
        parkedSuffix(result.parked),
    );
    await loadLibrary();
    setSideTab("import");
    // The finished transcript belongs in the viewer, not in a `pre`: same table as any other record.
    await openRecording(stemOf(result.note_path));
  } catch (error) {
    $("imp-hint").textContent = "";
    clearViewer();
    const stopped = /остановлен/.test(String(error));
    // The run's own message carries the trash path when the restore failed, so a stop is reported
    // with that text instead of a promise the window cannot keep.
    showBanner(stopped ? `транскрипция остановлена: ${error}` : `импорт не удался: ${error}`, !stopped);
    addLog(stopped ? "транскрипция остановлена" : `импорт не удался: ${error}`);
    await loadLibrary();
  } finally {
    importing = false;
    importStartedAt = 0;
    $("imp-run").disabled = false;
    $("imp-stop").hidden = true;
    clearInterval(tick);
  }
}

$("imp-stop").addEventListener("click", async (event) => {
  event.stopPropagation();
  $("imp-stop").disabled = true;
  $("imp-hint").textContent = "останавливаю…";
  try {
    await invoke("cancel_import");
  } catch (error) {
    showBanner(`остановка не принята: ${error}`, true);
  } finally {
    $("imp-stop").disabled = false;
  }
});

$("to-vault").addEventListener("click", (event) => {
  event.stopPropagation();
  sendToVault();
});

$("delete").addEventListener("click", (event) => {
  event.stopPropagation();
  deleteRecording();
});

// ---- запись сеанса ----
let recording = false;
// Registered by the core when a finished session kept a separate system track.
let liveSystemUrl = null;
let processing = false;
let startedAt = 0;
let ticker = null;

// Replies as data, so the draft and the canon view render the same list differently.
let rows = [];
let layer = "draft";
let canonBlocks = null;
let sessionDir = "";
let playerSrc = "";
let playing = null;

function paint() {
  $("dot").className = "dot" + (recording ? " live" : processing ? " busy" : "");
  $("hint").textContent = recording ? "запись" : processing ? "обрабатываю, стоп не теряет надиктованное" : "готово";
  $("toggle").textContent = recording ? "Стоп" : processing ? "Стоп" : "Записать";
  $("toggle").classList.toggle("stop", recording);
  $("toggle").disabled = processing && !recording;
}

// Canon replaces replies by timing: a draft reply takes the canon pieces that overlap it and
// keeps its own text only where the canon has nothing to say.
function viewRows() {
  if (layer !== "canon" || !canonBlocks) {
    return rows.map((row) => ({ ...row, canon: false }));
  }
  return rows.map((row) => {
    const from = row.at;
    const to = row.at + Math.max(row.dur, 0.5);
    const hits = canonBlocks.filter((block) => {
      const start = block.at_s ?? 0;
      const end = start + Math.max(block.audio_s ?? 0, 0.5);
      return start < to && end > from;
    });
    if (hits.length === 0) {
      return { ...row, canon: false };
    }
    const last = hits[hits.length - 1];
    return {
      at: hits[0].at_s ?? row.at,
      dur: (last.at_s ?? row.at) + Math.max(last.audio_s ?? 0, 0.5) - (hits[0].at_s ?? row.at),
      text: hits.map((block) => block.text).join(" "),
      source: row.source,
      canon: true,
    };
  });
}

function renderReplies() {
  replies.replaceChildren();
  const ordered = viewRows().sort((left, right) => left.at - right.at);
  for (const row of ordered) {
    const article = document.createElement("article");
    article.className = "reply" + (row.canon ? "" : layer === "canon" ? " draft-only" : "");
    const time = document.createElement("time");
    time.textContent = fmt(row.at);
    const badge = document.createElement("span");
    badge.className = "badge";
    badge.textContent = row.source ?? "микрофон";
    const body = document.createElement("p");
    body.textContent = row.text;
    if (playing && Math.abs(playing.at - row.at) < 0.05) {
      article.classList.add("playing");
    }
    article.title = "нажмите, чтобы послушать реплику";
    article.append(time, badge, body);
    article.addEventListener("click", () => playReply(row));
    replies.append(article);
  }
  replies.scrollTop = replies.scrollHeight;
}

function playReply(row) {
  if (!convertFileSrc) {
    showBanner("прослушивание недоступно: в webview нет convertFileSrc", true);
    return;
  }
  if (!sessionDir) {
    showBanner("нечего играть: запись сеанса ещё не создана", true);
    return;
  }
  // A two-track session keeps the tap in `system.wav`, and its URL only exists once the session
  // stopped; before that a system reply has nothing to seek to.
  const own = row.source === "система" ? liveSystemUrl : null;
  if (row.source === "система" && !own) {
    showBanner("системная реплика прозвучит после остановки: дорожка пишется в system.wav", false);
    return;
  }
  const source = own || convertFileSrc(`${sessionDir}/audio.wav`);
  if (playerSrc !== source) {
    playerSrc = source;
    sessionPlayer.src = source;
  }
  const seek = () => {
    sessionPlayer.currentTime = Math.max(0, row.at);
  };
  // The seek needs metadata: clicking right after the source was set would otherwise play from 0.
  if (sessionPlayer.readyState >= 1) {
    seek();
  } else {
    sessionPlayer.addEventListener("loadedmetadata", seek, { once: true });
  }
  playing = { at: row.at, until: row.at + Math.max(row.dur, 0.5) };
  renderReplies();
  sessionPlayer.play().catch((error) => showBanner(`реплика не играет: ${error}`, true));
}

sessionPlayer.addEventListener("timeupdate", () => {
  if (playing && sessionPlayer.currentTime >= playing.until) {
    sessionPlayer.pause();
    playing = null;
    renderReplies();
  }
});

function setLayer(next) {
  layer = next;
  $("layer-draft").classList.toggle("current", layer === "draft");
  $("layer-canon").classList.toggle("current", layer === "canon");
  renderReplies();
}

function showState(state) {
  recording = state.running;
  processing = state.processing;
  if (state.session_dir) {
    sessionDir = state.session_dir;
  }
  const total = state.speech_s ? state.speech_s.toFixed(1) : "0";
  $("progress").textContent =
    `чанков ${state.chunks} · речи ${total} с · пусто ${state.empty} · выдумано ${state.invented}` +
    (state.rtf ? ` · RTF ${state.rtf.toFixed(3)} · медиана ${(state.median_asr_s ?? 0).toFixed(1)} с` : "");
  paint();
}

function addLog(line) {
  const stamp = new Date().toLocaleTimeString();
  $("log").textContent += `[${stamp}] ${line}\n`;
  $("log").scrollTop = $("log").scrollHeight;
}

listen("state", (event) => showState(event.payload));
listen("language", (event) => {
  const { hint: text } = event.payload;
  if (text) showBanner(text, true);
});
listen("service", (event) => {
  const { state, detail, fallback } = event.payload;
  if (state === "down") {
    showBanner(
      fallback === false
        ? `сервис ASR недоступен (${detail}). Импорт остановлен: выберите «локально: GigaAM-v4» или перезапустите службу на chez.`
        : `сервис ASR недоступен (${detail}). Дальше локальный движок — медленнее, но текст не теряется.`,
    );
  } else if (state === "fallback") {
    showBanner("ASR идёт локальным движком вместо сервиса на chez", true);
  } else if (state === "ok") {
    hideBanner();
  }
});
listen("system", (event) => {
  liveSystemUrl = event.payload?.url ?? null;
});

listen("done", (event) => {
  if (systemOnlySession) {
    systemOnlySession = false;
    hideBanner();
  }
  if (ticker) {
    clearInterval(ticker);
    ticker = null;
  }
  // A system-only session never feeds the chunker, so `speech_s` is zero while the recording is not.
  $("timer").textContent = fmt(
    event.payload.recorded_s || event.payload.speech_s || (Date.now() - startedAt) / 1000,
  );
  showState(event.payload);
  addLog(`готово: чанков ${event.payload.chunks}, RTF ${event.payload.rtf?.toFixed(3) ?? "—"}`);
  if (event.payload.session_dir) {
    addLog(`канон: audio-transcribe finish ${event.payload.session_dir}`);
  }
  // The session is on disk by now; without this the list on the left kept showing the state from
  // before the recording, and the operator had to restart the window to see the result (#56).
  loadLibrary().catch((error) => addLog(`список не обновился: ${error}`));
});
listen("chunk", (event) => {
  const { text, at_s: at, audio_s: dur, source } = event.payload;
  rows.push({ at: at ?? 0, dur: dur ?? 0, text, source: source ?? "микрофон", canon: false });
  renderReplies();
});
listen("level", (event) => {
  const { source, db, pending_s: pending } = event.payload;
  // -60 dB and below is silence, 0 dB is full scale.
  const share = Math.max(0, Math.min(1, ((db ?? -60) + 60) / 60));
  pushLevel(source === "system" ? "system" : "mic", share);
  if (source === "system" || !recording) return;
  $("hint").textContent = pending > 0.2 ? `запись · речи ${pending.toFixed(1)} с` : "запись · тишина";
});
listen("log", (event) => addLog(event.payload));
listen("notice", (event) => showBanner(event.payload?.text ?? "", true));

/// The sources stay live during a session: unticking the microphone stops feeding it to the note,
/// ticking the system track starts feeding it. A source whose capture was never opened in this
/// session cannot be conjured — the backend says so instead of silently doing nothing.
function wireSourceToggles() {
  for (const [id, source] of [["src-mic", "mic"], ["src-system", "system"]]) {
    const box = $(id);
    if (!box) continue;
    box.addEventListener("change", () => {
      if (!recording) return;
      const on = box.checked;
      addLog(`${source}: ${on ? "включаю" : "выключаю"}`);
      invoke("set_source", { source, on })
        .then(() => addLog(`${source}: переключено`))
        .catch((error) => {
          // The tick did not happen: a source this session never opened cannot be switched on,
          // and the box must not keep claiming that it did.
          box.checked = !on;
          showBanner(String(error), true);
        });
    });
  }
}

async function toggleRecording() {
  if (recording) {
    await invoke("stop").catch((error) => showBanner(`стоп не принят: ${error}`, true));
    $("hint").textContent = "дописываю последнее высказывание…";
    return;
  }
  if (processing) return;
  if (!$("src-mic").checked && !$("src-system").checked) {
    showBanner("выберите хотя бы один источник: микрофон или систему", true);
    return;
  }
  // Both modes recognise; the source only decides which frames feed the chunkers.
  const pickedMic = $("src-mic").checked;
  const pickedSystem = $("src-system").checked;
  const systemOnly = !pickedMic && pickedSystem;
  hideBanner();
  rows = [];
  canonBlocks = null;
  $("layer-note").textContent = "";
  setLayer("draft");
  addLog(
    `старт записи: ${[pickedMic ? "микрофон" : "", pickedSystem ? "система" : ""].filter(Boolean).join(" + ")}`,
  );
  systemOnlySession = systemOnly;
  if (systemOnly) {
    showBanner("Пишется и распознаётся только системный звук: реплики приходят из него.");
  }
  recording = true;
  liveSystemUrl = null;
  paint();
  resetWaves();
  startedAt = Date.now();
  $("timer").textContent = "00:00";
  ticker = setInterval(() => {
    $("timer").textContent = fmt((Date.now() - startedAt) / 1000);
  }, 500);
  try {
    await invoke("start", {
      mic: $("src-mic").checked,
      system: $("src-system").checked,
      language: $("src-language").value,
      asr: $("src-asr").value,
    });
  } catch (error) {
    showBanner(`не запустилось: ${error}`, true);
    addLog(`не запустилось: ${error}`);
    recording = false;
    paint();
    clearInterval(ticker);
  }
}

async function toggleLayerCanon() {
  if (!sessionDir) {
    $("layer-note").textContent = "канона нет: сначала запись";
    return;
  }
  try {
    canonBlocks = await invoke("canon", { sessionDir });
    $("layer-note").textContent = `канон: ${canonBlocks.length} кусков`;
    hideBanner();
    setLayer("canon");
  } catch (error) {
    canonBlocks = null;
    setLayer("draft");
    $("layer-note").textContent = `канон не готов: audio-transcribe finish ${sessionDir}`;
    showBanner(`канон не готов: ${error}`, true);
  }
}

// ---- сборка окна ----
async function boot() {
  $("filter").oninput = renderLibrary;
  $("open-record").onclick = () => {
    hideBanner();
    setMode("record");
  };
  $("open-import").onclick = () => {
    hideBanner();
    setMode("import");
  };
  $("imp-scan").onclick = scanRecordings;
  $("imp-run").onclick = runImport;
  sideButtons.live.onclick = () => setSideTab("live");
  sideButtons.import.onclick = () => setSideTab("import");
  sideButtons.vault.onclick = () => setSideTab("vault");
  let impFilterTimer = 0;
  $("imp-filter").oninput = () => {
    clearTimeout(impFilterTimer);
    impFilterTimer = setTimeout(() => {
      if (impTab === "done") renderDone();
      else scanRecordings();
    }, 150);
  };
  impTabAudio.onclick = () => setImportTab("audio");
  impTabDone.onclick = () => setImportTab("done");
  $("toggle").onclick = toggleRecording;
  $("correction").onsubmit = submitCorrection;
  $("layer-draft").onclick = () => {
    $("layer-note").textContent = "";
    hideBanner();
    setLayer("draft");
  };
  $("layer-canon").onclick = toggleLayerCanon;
  for (const input of document.querySelectorAll('input[name="mode"]')) {
    input.onchange = () => {
      playMode = input.value;
      stopPlayback();
      $("status").textContent =
        playMode === "segment"
          ? "Режим: только выбранная реплика."
          : "Режим: воспроизведение продолжается по транскрипту, активная реплика подсвечивается.";
    };
  }
  rememberAsr();
  wireSourceToggles();
  watchImportProgress();
  actors = await invoke("actors").catch(() => []);
  await loadWorkspace();
  setMode("viewer");
  renderSegments();
  await loadLibrary();
  invoke("status")
    .then(showState)
    .catch((error) => showBanner(`статус записи не прочитался: ${error}`, true));
  paint();
}

boot();
