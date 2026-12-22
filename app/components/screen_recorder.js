// Screen recorder for the Smart Desk Focus Assistant dashboard (Streamlit Custom Component v2).
//
// What it does
//   * Records the screen, window or browser tab that YOU choose in the browser's own picker
//     (navigator.mediaDevices.getDisplayMedia + MediaRecorder).  The browser always asks first;
//     nothing is captured without that permission and the browser shows its "sharing" indicator.
//   * Keeps the recording in this browser tab's memory only.  Nothing is uploaded and nothing is
//     written to disk unless you press "Download recording".
//   * Reports honestly whether an audio track was captured.  The voice announcements are played by
//     the computer's speakers, so they are only in the recording if you choose "Entire screen" and tick
//     "Also share system audio" in the picker.
//
// Pure helpers are exported by name so they can be unit-tested with Node (tests/js/*.test.mjs);
// the default export is what Streamlit runs.

// ---------------------------------------------------------------------------------------------
// Pure helpers (no DOM, no browser APIs)
// ---------------------------------------------------------------------------------------------

/** 75 -> "01:15", 3725 -> "1:02:05".  Negative or invalid input counts as zero. */
export function formatDuration(totalSeconds) {
  const s = Math.max(0, Math.floor(Number(totalSeconds) || 0))
  const h = Math.floor(s / 3600)
  const m = Math.floor((s % 3600) / 60)
  const sec = s % 60
  const two = (n) => String(n).padStart(2, "0")
  return h > 0 ? `${h}:${two(m)}:${two(sec)}` : `${two(m)}:${two(sec)}`
}

/** 1536 -> "1.5 KB", 5242880 -> "5.0 MB". */
export function formatBytes(bytes) {
  const b = Math.max(0, Number(bytes) || 0)
  if (b < 1024) return `${b} B`
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`
  if (b < 1024 * 1024 * 1024) return `${(b / (1024 * 1024)).toFixed(1)} MB`
  return `${(b / (1024 * 1024 * 1024)).toFixed(2)} GB`
}

const MIME_CANDIDATES = [
  // MP4 first: it plays everywhere and LinkedIn accepts it directly.
  { mime: "video/mp4;codecs=avc1.42E01E,mp4a.40.2", ext: "mp4" },
  { mime: "video/mp4;codecs=avc1", ext: "mp4" },
  { mime: "video/mp4", ext: "mp4" },
  { mime: "video/webm;codecs=vp9,opus", ext: "webm" },
  { mime: "video/webm;codecs=vp8,opus", ext: "webm" },
  { mime: "video/webm", ext: "webm" },
]

/**
 * Choose the best container the browser can record.
 * @param {(type: string) => boolean} isSupported  e.g. MediaRecorder.isTypeSupported
 * @returns {{mime: string, ext: string} | null}  null when nothing is supported
 */
export function pickMimeType(isSupported) {
  for (const candidate of MIME_CANDIDATES) {
    try {
      if (isSupported(candidate.mime)) return candidate
    } catch (_) {
      /* a throwing probe counts as "not supported" */
    }
  }
  return null
}

/** "smart-desk-focus-2026-12-22_15-30-12.mp4" (local time). */
export function buildFileName(prefix, date, ext) {
  const p = (n) => String(n).padStart(2, "0")
  const stamp = `${date.getFullYear()}-${p(date.getMonth() + 1)}-${p(date.getDate())}_${p(date.getHours())}-${p(date.getMinutes())}-${p(date.getSeconds())}`
  const safePrefix = String(prefix || "recording").replace(/[^A-Za-z0-9_-]+/g, "-")
  return `${safePrefix}-${stamp}.${ext}`
}

/** What to tell the user about audio.  Never claims more than the stream actually contained. */
export function describeAudio(audioTrackCount) {
  if (audioTrackCount > 0) {
    return {
      captured: true,
      text:
        "An audio track was captured (the audio you chose to share). " +
        "Whether the spoken announcements are audible depends on what you shared: check by playing the file.",
    }
  }
  return {
    captured: false,
    text:
      "No audio was captured: this recording is silent. To include the voice announcements, " +
      "start again, choose \u201cEntire screen\u201d and tick \u201cAlso share system audio\u201d.",
  }
}

/** Turn a getDisplayMedia / MediaRecorder error into a sentence a person can act on. */
export function describeCaptureError(error) {
  const name = (error && error.name) || ""
  switch (name) {
    case "NotAllowedError":
      return "Screen sharing was cancelled or blocked, so nothing was recorded. Press Start recording and choose a screen, window or tab."
    case "NotFoundError":
      return "No screen or window is available to record."
    case "NotReadableError":
      return "The browser could not read the screen (another program may be blocking it)."
    case "AbortError":
      return "Screen sharing was interrupted before it started."
    case "NotSupportedError":
    case "TypeError":
      return "This browser cannot record the screen with these settings. Try the latest Chrome or Edge, or use OBS Studio (see the README)."
    case "SecurityError":
      return "The browser blocked screen recording on this page. Open the dashboard at http://localhost:8501 or http://127.0.0.1:8501."
    default:
      return `Screen recording failed${error && error.message ? `: ${error.message}` : "."}`
  }
}

/**
 * Can this browser record the screen at all?
 * @param {{mediaDevices?: any, MediaRecorder?: any, isSecureContext?: boolean}} env
 */
export function supportReport(env) {
  if (env.isSecureContext === false) {
    return { ok: false, reason: "Screen recording needs a secure page. Open the dashboard at http://localhost:8501 or http://127.0.0.1:8501." }
  }
  if (!env.mediaDevices || typeof env.mediaDevices.getDisplayMedia !== "function") {
    return { ok: false, reason: "This browser cannot capture the screen. Use the latest Chrome or Edge on a computer, or OBS Studio (see the README)." }
  }
  if (typeof env.MediaRecorder === "undefined") {
    return { ok: false, reason: "This browser has no MediaRecorder, so it cannot save a recording. Use the latest Chrome or Edge, or OBS Studio." }
  }
  return { ok: true, reason: "" }
}

/** Text for the note under the download button: how to get an MP4 when the browser only offered WebM. */
export function containerNote(ext) {
  return ext === "mp4"
    ? "MP4: ready to upload to LinkedIn."
    : "This browser recorded WebM. It plays in browsers and VLC; for LinkedIn convert it to MP4 with the \u201cConvert to MP4\u201d tool below (needs FFmpeg)."
}

// ---------------------------------------------------------------------------------------------
// The component
// ---------------------------------------------------------------------------------------------

const INSTANCES = new WeakMap() // parentElement -> instance, so reruns never create a second recorder

export default function (component) {
  const { data, parentElement, setStateValue } = component
  let instance = INSTANCES.get(parentElement)
  if (!instance) {
    instance = createInstance(parentElement, setStateValue)
    INSTANCES.set(parentElement, instance)
  }
  instance.configure(data || {})
  return () => {
    instance.dispose()
    INSTANCES.delete(parentElement)
  }
}

function createInstance(root, setStateValue) {
  const $ = (selector) => root.querySelector(selector)
  const el = {
    chip: $("#sdfa-chip"),
    status: $("#sdfa-status"),
    timer: $("#sdfa-timer"),
    start: $("#sdfa-start"),
    stop: $("#sdfa-stop"),
    shot: $("#sdfa-shot"),
    download: $("#sdfa-download"),
    discard: $("#sdfa-discard"),
    message: $("#sdfa-message"),
    audio: $("#sdfa-audio"),
    meta: $("#sdfa-meta"),
    container: $("#sdfa-container"),
  }

  let cfg = { fps: 30, maxMinutes: 10, bitrateMbps: 2.5, filePrefix: "smart-desk-focus", userName: "" }
  const s = {
    phase: "idle", // idle | recording | ready
    stream: null,
    recorder: null,
    chunks: [],
    timerId: null,
    startedAt: 0,
    seconds: 0,
    blob: null,
    blobUrl: null,
    ext: "webm",
    hasAudio: false,
    video: null, // hidden <video> used to grab single frames for screenshots
    disposed: false,
  }

  const env = () => ({
    mediaDevices: navigator.mediaDevices,
    MediaRecorder: typeof MediaRecorder === "undefined" ? undefined : MediaRecorder,
    isSecureContext: window.isSecureContext,
  })

  // ------------------------------------------------------------------ UI
  function say(text, tone) {
    el.message.textContent = text || ""
    el.message.dataset.tone = tone || "info"
  }

  function render() {
    const recording = s.phase === "recording"
    const ready = s.phase === "ready"
    const support = supportReport(env())
    el.chip.dataset.phase = s.phase
    el.status.textContent = recording ? "RECORDING" : ready ? "RECORDING READY" : "NOT RECORDING"
    el.start.disabled = recording || !support.ok
    el.stop.disabled = !recording
    el.shot.disabled = !support.ok
    el.download.hidden = !ready
    el.discard.hidden = !ready
    el.timer.textContent = formatDuration(recording ? (Date.now() - s.startedAt) / 1000 : s.seconds)
    if (!support.ok) say(support.reason, "error")
    el.audio.textContent = ready || recording ? describeAudio(s.hasAudio ? 1 : 0).text : ""
    el.audio.dataset.tone = s.hasAudio ? "ok" : "warn"
    el.audio.hidden = !(ready || recording)
    el.container.textContent = ready ? containerNote(s.ext) : ""
    el.container.hidden = !ready
    el.meta.textContent = ready && s.blob ? `${formatBytes(s.blob.size)}  \u00b7  ${formatDuration(s.seconds)}  \u00b7  .${s.ext}` : ""
    el.meta.hidden = !ready
  }

  function tick() {
    if (s.phase !== "recording") return
    const elapsed = (Date.now() - s.startedAt) / 1000
    el.timer.textContent = formatDuration(elapsed)
    if (elapsed >= cfg.maxMinutes * 60) {
      say(`Stopped automatically after ${cfg.maxMinutes} minutes (the recording is kept in memory).`, "warn")
      stop()
    }
  }

  // ------------------------------------------------------------------ actions
  async function start() {
    if (s.phase === "recording") return
    const support = supportReport(env())
    if (!support.ok) return say(support.reason, "error")
    const choice = pickMimeType((t) => MediaRecorder.isTypeSupported(t))
    if (!choice) return say("This browser cannot record video. Use the latest Chrome or Edge, or OBS Studio.", "error")

    let stream
    try {
      stream = await navigator.mediaDevices.getDisplayMedia({
        video: { frameRate: { ideal: cfg.fps, max: cfg.fps } },
        audio: true,
        systemAudio: "include",
        selfBrowserSurface: "include",
        surfaceSwitching: "include",
      })
    } catch (error) {
      return say(describeCaptureError(error), "warn") // cancelling the picker is normal, not a failure
    }

    discard(true) // a new recording replaces an unsaved one
    s.stream = stream
    s.chunks = []
    s.ext = choice.ext
    s.hasAudio = stream.getAudioTracks().length > 0
    let recorder
    try {
      recorder = new MediaRecorder(stream, { mimeType: choice.mime, videoBitsPerSecond: Math.round(cfg.bitrateMbps * 1e6) })
    } catch (error) {
      stream.getTracks().forEach((t) => t.stop())
      return say(describeCaptureError(error), "error")
    }
    s.recorder = recorder
    recorder.ondataavailable = (event) => {
      if (event.data && event.data.size > 0) s.chunks.push(event.data)
    }
    recorder.onstop = () => finish(choice.mime)
    recorder.onerror = (event) => say(describeCaptureError(event.error), "error")
    stream.getVideoTracks().forEach((track) => track.addEventListener("ended", () => stop())) // "Stop sharing" bar

    bindVideo(stream)
    s.startedAt = Date.now()
    s.seconds = 0
    s.phase = "recording"
    recorder.start(1000)
    s.timerId = window.setInterval(tick, 250)
    say("Recording. Use the browser's \u201cStop sharing\u201d button or Stop recording to finish.", "info")
    setStateValue("status", "recording")
    render()
  }

  function stop() {
    if (s.phase !== "recording") return
    s.seconds = (Date.now() - s.startedAt) / 1000
    window.clearInterval(s.timerId)
    s.timerId = null
    try {
      if (s.recorder && s.recorder.state !== "inactive") s.recorder.stop() // finish() runs from onstop
    } catch (_) {
      finish(s.recorder ? s.recorder.mimeType : "video/webm")
    }
    if (s.stream) s.stream.getTracks().forEach((t) => t.stop())
  }

  function finish(mime) {
    unbindVideo()
    s.stream = null
    const size = s.chunks.reduce((n, c) => n + c.size, 0)
    if (size === 0) {
      s.phase = "idle"
      say("Nothing was recorded (no data arrived from the browser). Try again.", "error")
      setStateValue("status", "idle")
      return render()
    }
    s.blob = new Blob(s.chunks, { type: mime.split(";")[0] })
    s.chunks = []
    s.blobUrl = URL.createObjectURL(s.blob)
    s.phase = "ready"
    el.download.href = s.blobUrl
    el.download.download = buildFileName(cfg.filePrefix, new Date(), s.ext)
    say("Recording finished. It is only in this browser tab until you download it.", "ok")
    setStateValue("status", "ready")
    setStateValue("recording", {
      seconds: Math.round(s.seconds * 10) / 10,
      bytes: s.blob.size,
      mime: s.blob.type,
      ext: s.ext,
      audio_captured: s.hasAudio,
    })
    render()
  }

  function discard(silent) {
    if (s.phase === "recording") return
    if (s.blobUrl) URL.revokeObjectURL(s.blobUrl)
    s.blob = null
    s.blobUrl = null
    s.chunks = []
    s.seconds = 0
    s.phase = "idle"
    el.download.removeAttribute("href")
    if (!silent) {
      say("Recording discarded. Nothing was saved.", "info")
      setStateValue("status", "idle")
      setStateValue("recording", null)
    }
    render()
  }

  // ------------------------------------------------------------------ screenshot
  function bindVideo(stream) {
    s.video = document.createElement("video")
    s.video.muted = true
    s.video.playsInline = true
    s.video.srcObject = stream
    s.video.play().catch(() => {})
  }

  function unbindVideo() {
    if (s.video) {
      s.video.pause()
      s.video.srcObject = null
      s.video = null
    }
  }

  async function grabFrame(video) {
    if (video.readyState < 2 || !video.videoWidth) {
      await new Promise((resolve) => {
        const done = () => resolve()
        video.addEventListener("loadeddata", done, { once: true })
        window.setTimeout(done, 1500)
      })
    }
    if (!video.videoWidth) throw new Error("no video frame arrived")
    const canvas = document.createElement("canvas")
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight
    canvas.getContext("2d").drawImage(video, 0, 0)
    return new Promise((resolve, reject) => canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error("could not encode PNG"))), "image/png"))
  }

  async function screenshot() {
    let temporaryStream = null
    try {
      let video = s.video
      if (!video) {
        // Not recording: ask for a screen, take one picture, stop sharing straight away.
        temporaryStream = await navigator.mediaDevices.getDisplayMedia({ video: true, audio: false })
        video = document.createElement("video")
        video.muted = true
        video.srcObject = temporaryStream
        await video.play()
        await new Promise((resolve) => window.setTimeout(resolve, 400)) // let the first real frame arrive
      }
      const blob = await grabFrame(video)
      const url = URL.createObjectURL(blob)
      const link = document.createElement("a")
      link.href = url
      link.download = buildFileName(`${cfg.filePrefix}-screenshot`, new Date(), "png")
      root.appendChild(link)
      link.click()
      link.remove()
      window.setTimeout(() => URL.revokeObjectURL(url), 10000)
      say(`Screenshot saved as ${link.download} (in your browser's downloads).`, "ok")
    } catch (error) {
      say(describeCaptureError(error), "warn")
    } finally {
      if (temporaryStream) temporaryStream.getTracks().forEach((t) => t.stop())
    }
  }

  // ------------------------------------------------------------------ wiring
  el.start.onclick = () => void start()
  el.stop.onclick = () => stop()
  el.shot.onclick = () => void screenshot()
  el.discard.onclick = () => discard(false)

  const warnBeforeLeaving = (event) => {
    if (s.phase === "recording" || s.phase === "ready") {
      event.preventDefault()
      event.returnValue = ""
    }
  }
  window.addEventListener("beforeunload", warnBeforeLeaving)

  render()

  return {
    configure(data) {
      cfg = {
        fps: Number(data.fps) || cfg.fps,
        maxMinutes: Number(data.max_minutes) || cfg.maxMinutes,
        bitrateMbps: Number(data.bitrate_mbps) || cfg.bitrateMbps,
        filePrefix: data.file_prefix || cfg.filePrefix,
        userName: data.user_name || "",
      }
      render()
    },
    dispose() {
      window.removeEventListener("beforeunload", warnBeforeLeaving)
      if (s.timerId) window.clearInterval(s.timerId)
      try {
        if (s.recorder && s.recorder.state !== "inactive") {
          s.recorder.onstop = null
          s.recorder.stop()
        }
      } catch (_) {
        /* already stopped */
      }
      if (s.stream) s.stream.getTracks().forEach((t) => t.stop())
      unbindVideo()
      if (s.blobUrl) URL.revokeObjectURL(s.blobUrl)
      s.disposed = true
    },
  }
}
