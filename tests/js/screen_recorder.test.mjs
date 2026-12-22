// Unit tests for app/components/screen_recorder.js, run with:  node --test tests/js
// Layer 1: pure helpers.  Layer 2: the component's state machine against a SCRIPTED fake browser
// (fake getDisplayMedia / MediaRecorder).  The real browser is exercised separately (see README, "Testing").
import test from "node:test"
import assert from "node:assert/strict"
import component, {
  buildFileName, containerNote, describeAudio, describeCaptureError, formatBytes, formatDuration, pickMimeType, supportReport,
} from "../../app/components/screen_recorder.js"

// ------------------------------------------------------------------ layer 1: helpers
test("formatDuration", () => {
  assert.equal(formatDuration(0), "00:00")
  assert.equal(formatDuration(75.9), "01:15")
  assert.equal(formatDuration(3725), "1:02:05")
  assert.equal(formatDuration(-5), "00:00")
  assert.equal(formatDuration("abc"), "00:00")
  assert.equal(formatDuration(undefined), "00:00")
})

test("formatBytes", () => {
  assert.equal(formatBytes(0), "0 B")
  assert.equal(formatBytes(1536), "1.5 KB")
  assert.equal(formatBytes(5 * 1024 * 1024), "5.0 MB")
  assert.equal(formatBytes(3 * 1024 ** 3), "3.00 GB")
  assert.equal(formatBytes(-1), "0 B")
})

test("pickMimeType prefers MP4, then WebM, and says null when nothing works", () => {
  assert.equal(pickMimeType(() => true).ext, "mp4")
  assert.equal(pickMimeType((t) => t.startsWith("video/webm")).ext, "webm")
  assert.equal(pickMimeType((t) => t === "video/webm;codecs=vp8,opus").mime, "video/webm;codecs=vp8,opus")
  assert.equal(pickMimeType(() => false), null)
  assert.equal(pickMimeType(() => { throw new Error("boom") }), null, "a throwing probe means unsupported")
})

test("buildFileName is local-time, sortable and file-system safe", () => {
  const name = buildFileName("smart desk/focus", new Date(2026, 11, 22, 5, 3, 9), "mp4")
  assert.equal(name, "smart-desk-focus-2026-12-22_05-03-09.mp4")
  assert.match(buildFileName("", new Date(2026, 0, 1, 0, 0, 0), "png"), /^recording-2026-01-01_00-00-00\.png$/)
})

test("describeAudio never claims audio that was not captured", () => {
  assert.equal(describeAudio(0).captured, false)
  assert.match(describeAudio(0).text, /No audio was captured/)
  assert.match(describeAudio(0).text, /Also share system audio/)
  assert.equal(describeAudio(1).captured, true)
  assert.doesNotMatch(describeAudio(1).text, /No audio/)
})

test("describeCaptureError explains the common failures", () => {
  assert.match(describeCaptureError({ name: "NotAllowedError" }), /cancelled or blocked/)
  assert.match(describeCaptureError({ name: "NotFoundError" }), /No screen/)
  assert.match(describeCaptureError({ name: "SecurityError" }), /localhost/)
  assert.match(describeCaptureError({ name: "NotSupportedError" }), /OBS/)
  assert.match(describeCaptureError({ name: "Weird", message: "x broke" }), /x broke/)
  assert.match(describeCaptureError(undefined), /failed/)
})

test("supportReport", () => {
  const ok = { mediaDevices: { getDisplayMedia() {} }, MediaRecorder: class {}, isSecureContext: true }
  assert.deepEqual(supportReport(ok), { ok: true, reason: "" })
  assert.equal(supportReport({ ...ok, isSecureContext: false }).ok, false)
  assert.match(supportReport({ ...ok, isSecureContext: false }).reason, /localhost/)
  assert.equal(supportReport({ ...ok, mediaDevices: {} }).ok, false)
  assert.equal(supportReport({ ...ok, mediaDevices: undefined }).ok, false)
  assert.equal(supportReport({ ...ok, MediaRecorder: undefined }).ok, false)
})

test("containerNote tells WebM users how to get an MP4", () => {
  assert.match(containerNote("mp4"), /LinkedIn/)
  assert.match(containerNote("webm"), /WebM/)
  assert.match(containerNote("webm"), /Convert to MP4/)
})

// ------------------------------------------------------------------ layer 2: fake browser
const IDS = ["chip", "status", "timer", "start", "stop", "shot", "download", "discard", "message", "audio", "meta", "container"]

function makeElement() {
  return { dataset: {}, hidden: false, disabled: false, textContent: "", onclick: null, href: "", download: "", removeAttribute(name) { this[name] = "" } }
}

function makeRoot() {
  const els = Object.fromEntries(IDS.map((id) => [`#sdfa-${id}`, makeElement()]))
  return { els, querySelector: (selector) => els[selector], appendChild() {} }
}

class FakeTrack {
  constructor(kind) { this.kind = kind; this.stopped = false; this.listeners = {} }
  addEventListener(type, fn) { this.listeners[type] = fn }
  stop() { this.stopped = true }
}

class FakeStream {
  constructor({ audio }) { this.tracks = [new FakeTrack("video"), ...(audio ? [new FakeTrack("audio")] : [])] }
  getTracks() { return this.tracks }
  getVideoTracks() { return this.tracks.filter((t) => t.kind === "video") }
  getAudioTracks() { return this.tracks.filter((t) => t.kind === "audio") }
}

function installBrowser({ audio = false, mp4 = true, deny = null, getDisplayMedia = true, secure = true, emptyRecording = false } = {}) {
  const log = { states: [], urlsCreated: [], urlsRevoked: [], intervals: [], listeners: {}, streams: [] }
  const mediaDevices = getDisplayMedia
    ? {
        async getDisplayMedia() {
          if (deny) throw Object.assign(new Error("denied"), { name: deny })
          const stream = new FakeStream({ audio })
          log.streams.push(stream)
          return stream
        },
      }
    : {}
  class FakeRecorder {
    static isTypeSupported(type) { return mp4 || type.startsWith("video/webm") }
    constructor(stream, options) { this.stream = stream; this.options = options; this.state = "inactive"; this.mimeType = options.mimeType }
    start() { this.state = "recording" }
    stop() {
      this.state = "inactive"
      if (!emptyRecording) this.ondataavailable?.({ data: new Blob([new Uint8Array(2048)], { type: this.mimeType }) })
      queueMicrotask(() => this.onstop?.())
    }
  }
  globalThis.MediaRecorder = FakeRecorder
  Object.defineProperty(globalThis, "navigator", { value: { mediaDevices }, configurable: true, writable: true })
  globalThis.window = {
    isSecureContext: secure,
    setInterval: (fn) => { log.intervals.push(fn); return log.intervals.length },
    clearInterval() {},
    setTimeout: (fn) => { fn(); return 0 },
    addEventListener: (type, fn) => { log.listeners[type] = fn },
    removeEventListener: (type) => { delete log.listeners[type] },
  }
  globalThis.document = { createElement: () => ({ ...makeElement(), pause() {}, play: async () => {}, click() {}, remove() {} }) }
  URL.createObjectURL = (blob) => { log.urlsCreated.push(blob); return `blob:fake/${log.urlsCreated.length}` }
  URL.revokeObjectURL = (url) => { log.urlsRevoked.push(url) }
  return log
}

function mount(log, data = {}) {
  const root = makeRoot()
  const cleanup = component({ data, parentElement: root, setStateValue: (k, v) => log.states.push([k, v]) })
  return { root, e: Object.fromEntries(IDS.map((id) => [id, root.els[`#sdfa-${id}`]])), cleanup }
}

const settle = () => new Promise((resolve) => setImmediate(resolve))

test("a fresh component is idle with only Start and Screenshot enabled", () => {
  const log = installBrowser()
  const { e } = mount(log)
  assert.equal(e.chip.dataset.phase, "idle")
  assert.equal(e.status.textContent, "NOT RECORDING")
  assert.equal(e.start.disabled, false)
  assert.equal(e.stop.disabled, true)
  assert.equal(e.shot.disabled, false)
  assert.equal(e.download.hidden, true)
  assert.equal(e.timer.textContent, "00:00")
})

test("start -> recording -> stop -> a downloadable MP4 with an honest audio note (no audio)", async () => {
  const log = installBrowser({ audio: false, mp4: true })
  const { e } = mount(log, { file_prefix: "demo" })
  await e.start.onclick(); await settle()
  assert.equal(e.chip.dataset.phase, "recording")
  assert.equal(e.status.textContent, "RECORDING")
  assert.equal(e.start.disabled, true)
  assert.equal(e.stop.disabled, false)
  assert.deepEqual(log.states.at(-1), ["status", "recording"])
  assert.match(e.audio.textContent, /No audio was captured/)
  assert.equal(e.audio.dataset.tone, "warn")

  e.stop.onclick(); await settle()
  assert.equal(e.chip.dataset.phase, "ready")
  assert.equal(e.status.textContent, "RECORDING READY")
  assert.equal(e.download.hidden, false)
  assert.match(e.download.download, /^demo-\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}\.mp4$/)
  assert.match(e.download.href, /^blob:/)
  assert.match(e.container.textContent, /LinkedIn/)
  assert.match(e.meta.textContent, /2\.0 KB/)
  const summary = log.states.find(([k, v]) => k === "recording" && v)[1]
  assert.equal(summary.audio_captured, false)
  assert.equal(summary.ext, "mp4")
  assert.equal(summary.bytes, 2048)
  assert.ok(log.streams[0].tracks.every((t) => t.stopped), "every captured track must be stopped when recording ends")
})

test("with an audio track the note says one was captured (and still does not promise the voice is audible)", async () => {
  const log = installBrowser({ audio: true })
  const { e } = mount(log)
  await e.start.onclick(); await settle()
  assert.match(e.audio.textContent, /An audio track was captured/)
  assert.equal(e.audio.dataset.tone, "ok")
  assert.match(e.audio.textContent, /check by playing the file/)
  e.stop.onclick(); await settle()
  assert.equal(log.states.find(([k, v]) => k === "recording" && v)[1].audio_captured, true)
})

test("a browser that only records WebM gets a WebM file and the conversion hint", async () => {
  const log = installBrowser({ mp4: false })
  const { e } = mount(log)
  await e.start.onclick(); await settle()
  e.stop.onclick(); await settle()
  assert.match(e.download.download, /\.webm$/)
  assert.match(e.container.textContent, /Convert to MP4/)
})

test("cancelling the browser's picker records nothing and is not an error", async () => {
  const log = installBrowser({ deny: "NotAllowedError" })
  const { e } = mount(log)
  await e.start.onclick(); await settle()
  assert.equal(e.chip.dataset.phase, "idle")
  assert.equal(e.message.dataset.tone, "warn")
  assert.match(e.message.textContent, /cancelled or blocked/)
  assert.equal(log.states.length, 0, "no state change reaches Python")
  assert.equal(e.start.disabled, false, "the user can simply try again")
})

test("a browser without screen capture disables recording and says why", () => {
  const log = installBrowser({ getDisplayMedia: false })
  const { e } = mount(log)
  assert.equal(e.start.disabled, true)
  assert.equal(e.shot.disabled, true)
  assert.equal(e.message.dataset.tone, "error")
  assert.match(e.message.textContent, /cannot capture the screen/)
})

test("an insecure page is refused with the localhost hint", () => {
  const log = installBrowser({ secure: false })
  const { e } = mount(log)
  assert.equal(e.start.disabled, true)
  assert.match(e.message.textContent, /localhost/)
})

test("the browser's own 'Stop sharing' button ends the recording cleanly", async () => {
  const log = installBrowser()
  const { e } = mount(log)
  await e.start.onclick(); await settle()
  log.streams[0].getVideoTracks()[0].listeners.ended()
  await settle()
  assert.equal(e.chip.dataset.phase, "ready")
})

test("an empty recording is reported, not offered for download", async () => {
  const log = installBrowser({ emptyRecording: true })
  const { e } = mount(log)
  await e.start.onclick(); await settle()
  e.stop.onclick(); await settle()
  assert.equal(e.chip.dataset.phase, "idle")
  assert.equal(e.download.hidden, true)
  assert.match(e.message.textContent, /Nothing was recorded/)
})

test("discard removes the recording and frees its memory", async () => {
  const log = installBrowser()
  const { e } = mount(log)
  await e.start.onclick(); await settle()
  e.stop.onclick(); await settle()
  const url = e.download.href
  e.discard.onclick()
  assert.equal(e.chip.dataset.phase, "idle")
  assert.equal(e.download.hidden, true)
  assert.deepEqual(log.urlsRevoked, [url])
  assert.deepEqual(log.states.at(-1), ["recording", null])
  assert.match(e.message.textContent, /nothing was saved/i)
})

test("a new recording replaces the unsaved one and frees the old file", async () => {
  const log = installBrowser()
  const { e } = mount(log)
  await e.start.onclick(); await settle(); e.stop.onclick(); await settle()
  const first = e.download.href
  await e.start.onclick(); await settle(); e.stop.onclick(); await settle()
  assert.ok(log.urlsRevoked.includes(first))
  assert.notEqual(e.download.href, first)
})

test("it stops by itself at the maximum length", async () => {
  const log = installBrowser()
  const realNow = Date.now
  let now = 1_000_000
  Date.now = () => now
  try {
    const { e } = mount(log, { max_minutes: 1 })
    await e.start.onclick(); await settle()
    now += 59_000; log.intervals[0](); await settle()
    assert.equal(e.chip.dataset.phase, "recording")
    now += 2_000; log.intervals[0](); await settle()
    assert.equal(e.chip.dataset.phase, "ready")
    assert.match(e.message.textContent, /Recording finished|Stopped automatically/)
  } finally {
    Date.now = realNow
  }
})

test("closing the page while a recording is unsaved asks for confirmation", async () => {
  const log = installBrowser()
  const { e } = mount(log)
  const event = () => ({ prevented: false, preventDefault() { this.prevented = true } })
  let ev = event(); log.listeners.beforeunload(ev); assert.equal(ev.prevented, false, "idle: no prompt")
  await e.start.onclick(); await settle()
  ev = event(); log.listeners.beforeunload(ev); assert.equal(ev.prevented, true, "recording: prompt")
  e.stop.onclick(); await settle()
  ev = event(); log.listeners.beforeunload(ev); assert.equal(ev.prevented, true, "unsaved recording: prompt")
})

test("unmounting releases everything", async () => {
  const log = installBrowser()
  const { e, cleanup } = mount(log)
  await e.start.onclick(); await settle()
  cleanup()
  assert.ok(log.streams[0].tracks.every((t) => t.stopped), "tracks stopped")
  assert.equal(log.listeners.beforeunload, undefined, "page listener removed")
})

test("a rerun of the same mounted element does not create a second recorder", async () => {
  const log = installBrowser()
  const root = makeRoot()
  const set = (k, v) => log.states.push([k, v])
  component({ data: {}, parentElement: root, setStateValue: set })
  await root.els["#sdfa-start"].onclick(); await settle()
  component({ data: { fps: 15 }, parentElement: root, setStateValue: set }) // Streamlit reruns with new data
  assert.equal(root.els["#sdfa-chip"].dataset.phase, "recording", "the recording in progress survives a rerun")
  assert.equal(log.streams.length, 1)
})
