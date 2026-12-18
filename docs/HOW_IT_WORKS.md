# How the Smart Desk Focus Assistant works

A guided tour for reading the code, explaining it in an interview, and recording a demo. For install and run commands see the [README](../README.md).

## 1. One frame, end to end

Every frame goes through the same chain, whichever interface is used. Read the code in this order.

```
MonitoringPipeline.step()                              src/core/pipeline.py
 ├─ _wait_for_slot()            sleep so we run at ~15 fps and do not burn CPU
 ├─ Camera.read()               one mirrored BGR frame                      src/utils/camera.py
 ├─ FocusEngine.process()                                                   src/core/focus_engine.py
 │   ├─ FaceTracker.detect()            478 face landmarks or None          src/detection/face_tracking.py
 │   ├─ compute_ear()                   Eye Aspect Ratio of each eye        src/detection/eye_tracking.py
 │   ├─ HeadPoseEstimator.estimate()    yaw / pitch via cv2.solvePnP        src/detection/attention.py
 │   ├─ EyeClosureDetector.update()     open / blink / closed / prolonged
 │   ├─ AttentionTracker.update()       calibrated angles -> facing / looking away / no face
 │   ├─ PhoneMonitor.process()          phone boxes from the shared YOLO model + 3-hit confirmation
 │   ├─ RecognitionEngine.process()     hands + objects + "is it held?"           src/core/recognition.py
 │   │   ├─ HandTracker.detect()            0-2 hands, 21 landmarks each          src/detection/hand_tracking.py
 │   │   ├─ YoloDetector.detect()           the SAME YOLO model as the phone check (throttled, cached per frame)
 │   │   │                                                                        src/detection/yolo_backend.py
 │   │   ├─ associate()                     NONE / NEAR / HELD for each object    src/detection/hand_object.py
 │   │   └─ ObjectTracker.update()          confirm after 2 detection batches, clear after 3 misses
 │   └─ resolve_state()                 one FocusState: PHONE > DROWSY > NO FACE > DISTRACTED > FOCUSED
 ├─ SessionManager.update()     time per state, distraction events         src/core/session_manager.py
 ├─ VoiceAlertManager.notify()  fed by alert_for_state(); cool-down rules decide whether the sentence is queued
 ├─ _announce()                 the voice assistant                         src/core/pipeline.py
 │   ├─ ObjectAnnouncer.propose()   pure: "should something be said now, and what?"   src/alerts/announcer.py
 │   ├─ VoiceAlertManager.say()     queue it on the existing speech thread (False if that thread is busy)
 │   └─ ObjectAnnouncer.commit()    only when say() returned True, so a busy engine never loses a sentence
 └─ draw_overlay()              mesh, hand skeletons, object boxes, status banner   src/utils/drawing.py
        └─► FrameResult(frame, snapshot, stats, fps, last_alert, voice_available, last_announcement)
```

`FocusEngine.process` returns an **immutable** `FocusSnapshot` (it now carries a `RecognitionStatus` too). Nothing in `src/` imports Streamlit; the interfaces are thin:

* `main.py` calls `pipeline.step()` in a `while` loop and shows the frame with `cv2.imshow`.
* The dashboard runs the same loop on a background thread (`VisionWorker`) and only *reads* the result.

### Start-up and shutdown order (`MonitoringPipeline.start / stop`)

1. `FocusEngine.load()` — create the face tracker (downloads the face model on first use), load the one shared YOLO model, and create the hand tracker (downloads the hand model on first use). Phone, hand and object failures are non-fatal: the app continues without that feature and says so.
2. `VoiceAlertManager.start()` — start the speech thread (voice failures are also non-fatal).
3. `Camera.open()` — **last**, so a model problem never switches the camera light on.
4. `stop()` runs in reverse and is safe to call twice: summary written → voice stopped → models closed → **camera released** (the `finally` blocks guarantee the camera is released even if an earlier step raises).

## 2. The dashboard's threading model

Streamlit re-runs the whole script on every widget interaction, so a camera loop cannot live in it (every slider move would interrupt it). Instead:

```
 browser ──widgets──► dashboard.py (Streamlit thread, re-run often)
                         │  worker.start(settings) / stop() / update_settings() / request_recalibration()
                         ▼
                   VisionWorker  ── owns ──►  vision-worker thread: pipeline.start(); loop { apply mailboxes; step(); publish }
                         ▲                                                   │
   @st.fragment(run_every=0.2 s / 1 s)  ◄── worker.read() ── WorkerState ◄───┘   (immutable, replaced under a lock)
```

* **One writer, many readers.** Only the worker writes `WorkerState`; the UI only reads. The state object is frozen, so a reader can never see a half-updated frame.
* **Mailboxes for the other direction.** New settings and the "recalibrate" request are stored under the lock and picked up by the worker before its next frame.
* **`st.cache_resource` singleton.** There is one webcam, so there is one worker per server process, shared by every rerun.
* **Auto-start, once.** The first page load of a server process starts monitoring (`CAMERA_AUTO_START`, on by default). A flag kept next to the worker records that this happened, so after you press *Stop* a reload or a second tab does **not** switch the camera back on. A second browser session while the worker runs just shows the same worker; it never opens a second camera.
* **Fragments.** `live_view` (preview, status) refreshes 5× per second and `session_panel` (statistics, chart) once per second, each rerunning only itself. When the worker changes status (models finished loading, camera failed) the fragment triggers one full-page rerun so the sidebar buttons update.
* **Heartbeat watchdog.** `worker.read()` doubles as a heartbeat. If nothing reads for 3 minutes (tab closed, browser crashed) the worker stops itself and releases the camera. `atexit` covers a normal server shutdown. The timeout is long because browsers throttle timers in hidden tabs.

## 3. The algorithms

**Eye Aspect Ratio.** For each eye six landmarks p1…p6 (corners p1/p4, lids p2,p3 above and p5,p6 below):
`EAR = (|p2−p6| + |p3−p5|) / (2·|p1−p4|)`. An open eye is about 0.25–0.35; a closed eye falls towards 0. It is computed in **pixel** coordinates (MediaPipe's normalised x and y have different scales, which would distort the ratio). The state machine (`EyeClosureDetector`) smooths EAR over 3 frames, uses hysteresis (must rise 0.02 above the threshold to count as open again), classifies a closure shorter than 0.4 s as a **blink**, and flags *prolonged closure* at 1.5 s. When the head is turned, the far eye is foreshortened and its EAR inflates, so below a width ratio of 0.7 only the nearer eye is used.

**Head direction.** Six landmarks (nose tip, chin, outer eye corners, mouth corners) are matched with a generic 3D face model by `cv2.solvePnP` (a pinhole camera is assumed, with the focal length set to the frame width). The rotation matrix is converted to yaw and pitch. A *generic* face is never your face, and a laptop camera sits below eye level, so the raw angles are biased (about −15° pitch in testing). Hence **calibration**: the median pose during the first 3 seconds becomes "zero". Calibration ignores implausible samples and gives up after three times the window rather than learning a bogus baseline. Angles are smoothed with an exponential moving average.

**Attention state machine.** Turned beyond the yaw/pitch limit for ≥ 2 s → looking away; facing the screen for ≥ 0.5 s → focused again (so small movements and glances do nothing); face missing ≥ 1.5 s → no face.

**Phone detection.** YOLOv8n returns boxes for the 80 COCO classes; the app keeps only the class *named* `cell phone` above the confidence threshold. `PhoneConfirmer` requires 3 consecutive positive runs to confirm and 3 negative runs to clear, so single-frame noise cannot trigger an alert. YOLO runs at most every 0.3 s, and its result is reused for the frames in between.

**Hands.** `HandTracker` wraps MediaPipe's `HandLandmarker` (Tasks API, `hand_landmarker.task`, about 7.8 MB, downloaded once) in video mode and returns up to two hands with 21 landmarks each, so hands entering and leaving the picture are simply "0, 1 or 2 hands this frame". It runs every frame by default (`HANDS_FRAME_INTERVAL=1`); `2` halves the hand-model work and is the CPU saver.

**Objects.** The existing YOLOv8n model also names the held-object candidates (30 handheld / desk COCO classes by default; `OBJECTS_CLASSES=all` for every class except `person`). There is **one** model in memory. `YoloDetector` throttles itself and caches its answer for the frame it was given, so the phone check and the object check can both ask for detections in the same frame and only one inference runs. Each consumer filters by its own classes and confidence.

**"Held" is an estimate from geometry.** `associate()` compares the object's box with the hand's landmarks. The hand's size is the longer side of its landmark bounding box.

* `HELD`: at least two fingertips are inside the object box (padded by 8 % of the box's shorter side) **and** the object's longer side is at most 2.2 × the hand size (a monitor behind your hand is not "held").
* `NEAR`: the boxes overlap, or the gap is at most 0.35 × the hand size.
* `NONE`: anything else.

`ObjectTracker` stops one lucky frame from speaking: an object needs 2 consecutive fresh YOLO batches to be confirmed and 3 misses to be cleared, and the reported association is the *weakest* of the recent observations. This is **not** gaze or grip detection. It cannot tell a hand holding a cup from a hand behind a cup.

**"Unknown Object".** Only when a detection's confidence is between 0.25 and 0.45 *and* it is `NEAR` or `HELD` with a hand. Everything below 0.25 is ignored; the app never names an object it is not reasonably sure of, and never claims to recognise things outside the 80 COCO classes.

**Voice assistant.** `ObjectAnnouncer.propose()` is pure. The rules: announce once per appearance (or every `ASSISTANT_REPEAT_AFTER_SECONDS` while it stays in view, if you set that; the default `0` means once); do not repeat the same `label|association` sentence within the cool-down (5 s by default, `ASSISTANT_COOLDOWN_SECONDS`); announce a *different* object, or an upgrade from near to held, straight away (after a 1.5 s minimum gap); a downgrade is silent; with the assistant switched off nothing is marked as announced. Wording follows the evidence: `HELD` → "You are holding a mobile phone.", `NEAR` → "I detected a cup near your hand.", no hand → "I detected a cup.", unknown → "Unknown object detected." The sentence goes through `VoiceAlertManager.say()`, which reuses the single speech thread but has no focus-alert cool-down and is controlled by its own switch (`assistant.voice_enabled`), so the two kinds of speech can be turned off separately.

**Voice alerts.** `AlertCooldown` (pure logic, easy to test) allows an alert type once per 20 s and any alert once per 5 s. One worker thread owns the `pyttsx3` engine (it must be created and used on the same thread; on Windows that thread initialises COM). `notify()` just puts a message in a one-slot queue, so the video loop never waits for speech. Looking away for 20 s escalates to "Please focus on your work."

**Session accounting.** Focus % = FOCUSED time ÷ tracked time. Time before you are first seen focused (camera warm-up, calibration) is not counted, gaps over 1 s (machine slept) are not credited, and a "distraction event" is one *episode* (FOCUSED → anything else), so looking away and then reaching for a phone counts once.

## 4. Design decisions worth being able to explain

| Decision | Reason |
| --- | --- |
| MediaPipe **Tasks** API (`FaceLandmarker`), not `mp.solutions` | The installed MediaPipe 1.4 no longer contains `solutions`. I checked the installed package instead of copying an old tutorial. |
| Detection code never imports Streamlit | Testable without a browser, reusable by the CLI and the dashboard. |
| Injectable clocks and collaborators | All timing logic (blinks, look-away, cool-downs, session stats) is tested with a fake clock in milliseconds, with no sleeping. |
| Frozen dataclasses for settings, snapshots and worker state | Safe to hand between threads; a changed setting is a new validated object (`Settings.updated`). |
| Temporal filtering everywhere | A single frame is never trusted: blinks, glances and one-frame YOLO hits are ignored by design. |
| Calibration instead of a magic "centre" | The generic 3D model is biased; learning your own baseline is more honest than hard-coding one. |
| `view_models.py` separate from `dashboard.py` | Labels, colours and settings mapping are plain functions with unit tests; the Streamlit file only draws. |
| Phone / voice failures are warnings, face-model or camera failures are errors | The app degrades gracefully but never pretends to monitor when it cannot. |
| One shared YOLO model with a per-frame cache | Two consumers (phone alert, object recognition) must not mean two models or two inferences per frame. The throttle is the smallest enabled interval, so the faster feature is never starved. |
| `propose()` / `commit()` split in the announcer | A sentence is only marked as spoken after the speech thread accepted it. If the engine is busy the announcement is retried on the next frame instead of being lost. |
| "near your hand", not "in your hand" | A box that merely touches a hand is not evidence of holding. The wording is only as strong as the evidence. |
| `Unknown Object` only near a hand | A low-confidence guess about the background is noise; a low-confidence object in the hand is worth saying so. |
| Spoken name table (`SPOKEN_NAMES`) | `cell phone` is spoken as "mobile phone". COCO's `bottle` stays "bottle": the model cannot tell water from anything else, so it does not claim to. |
| Auto-start is a setting, not a hidden behaviour | It changes the earlier privacy-first default, so it is documented, can be turned off (`CAMERA_AUTO_START=false`) and does not restart after *Stop*. |

### Problems found while building it, and how they were fixed

1. **Yaw sign.** My first version had the yaw direction (and its documentation) backwards. Fixed the sign and docstrings, and `tests/test_attention.py` now projects a face with a known rotation through `cv2.projectPoints` and checks that the estimator recovers it with the documented sign.
2. **Pitch bias** of the generic model → calibration step.
3. **Calibration could capture a bogus baseline** (a pose far from "looking at the screen" would be learned as "zero") → plausibility limits, a timeout of three calibration windows, a "calibration failed" notice in the UI, and regression tests.
4. **The far eye's EAR inflated when the head turned** (live test at about 45° yaw: far eye 0.4–1.2, near eye 0.29–0.40) → use the nearer eye when one eye is foreshortened (`FORESHORTENING_RATIO` in `eye_tracking.py`), with tests.
5. **YOLO found 0 of 5 phones on a COCO128 sample.** I investigated before tuning: the sample did not resemble a webcam view of a phone held up to the camera, so it was a test-set mismatch rather than a code bug. I raised the defaults (confidence 0.35, image size 480). I could not get suitable webcam-scale phone photos in my environment, so a true-positive detection at webcam scale is **not verified** (see section 5).
6. **High CPU (≈ 140 % of a core)** → OpenMP threads were spin-waiting after every inference; `KMP_BLOCKTIME=0` and `OMP_WAIT_POLICY=PASSIVE` (set in `src/utils/runtime.py` before PyTorch loads) cut it to ≈ 65 % of a core.
7. **Dashboard CPU.** Profiling with `py-spy` showed over half of the Streamlit server's time in `gc.collect()`, which Streamlit runs after every rerun. Fragments rerun several times a second, so `runner.postScriptGC = false` was set. Preview frames are encoded with OpenCV (≈ 1 ms instead of ≈ 13 ms).
8. **The dashboard was reachable from the local network** (Streamlit's default is to listen on all interfaces, which would expose the live preview). Fixed with `server.address = "127.0.0.1"` and a test that guards it.

## 5. What has and has not been verified

| Verified (actually run) | Not verified |
| --- | --- |
| 556 automated tests pass. Injected bugs in the detection logic and in the dashboard (7 + 13 mutations) and, for the hand / object / voice-assistant feature, 36 deliberate rule-breaks (association thresholds, announcer cool-down and gap, voice switch, wording, commit-on-busy, YOLO cache and throttle, auto-start flag, config defaults, key handling) were all caught by the tests. | A true-positive phone detection at normal webcam scale (I could not obtain suitable phone photos in my environment). Try it with your own phone. |
| Hand / object / voice assistant on the real camera with the real models and the real pipeline (nobody holding anything): about 10.7 fps with the hand model on every frame (92 % of one core on the i5-7200U), 0 / 1 / 2 hands tracked as they entered and left the picture, camera re-opened and released after `stop()`. `python main.py --check` passes including the hand-model step. The real dashboard, driven through Streamlit's test runner with the real worker and camera: auto-start, the six recognition tiles, *Stop* releases the camera, a reload after *Stop* does not restart it. | **The eight physical scenarios** (empty hand, hold a phone / bottle / book, show an object without holding it, change objects, cool-down, voice off / on). They need a person and real objects; run `python tests/manual/guided_webcam_check.py`. Until you do, whether *held* is judged correctly with your objects, camera and lighting is unverified. |
| The guided script ran end to end on the real camera with nothing in front of it. It reported *inconclusive* (no hand) and *fail* (no object placed), as it should, and released the camera. | That a pass verdict from the guided script, on your objects, means the feature works for you. Speech from `say()` was only exercised at volume 0 (nothing heard). |
| `python main.py --check` passes: camera (DirectShow, 640×480), face model, YOLO (≈ 65–120 ms/frame, varying between runs), voice. | Voice at normal volume was exercised at volume 0 only (the speech thread and engine work; you should hear it once). |
| Real dashboard end to end through Streamlit's agent API: start → models load (≈ 12 s) → run → stop → camera released, no exceptions or warnings in the console. | Face-dependent behaviour (drowsy, looking away, calibration) was exercised in the unit tests and in a synthetic-frame dashboard run. During the live dashboard run nobody sat in front of the camera, so that run showed `NO FACE`. |
| Dashboard layout checked in a real browser (Edge), using synthetic frames, in the idle, focused, distracted and phone-detected states (the drowsy and no-face displays are covered by the app tests only); memory stable over a 70 s run, binds to `127.0.0.1` only. | macOS / Linux; multiple simultaneous browser tabs (the app is designed for one user and one tab). |

## 6. Questions you may be asked

* **Why not just use `while True` in Streamlit?** The script re-executes on every interaction, so the loop would be killed and the camera reopened. A worker thread decouples capture from rendering.
* **How do you avoid false alerts?** Debouncing and hysteresis in every detector, a calibration step, cool-downs on speech, and explicit tests for blinks, glances and single-frame detections.
* **Is that eye tracking?** No. It is head orientation plus eye openness. Real gaze needs iris landmarks and per-user calibration (listed under future work).
* **What would you change for production?** A better phone model fine-tuned on desk scenes, gaze/pose models, a persistent history, and testing on more cameras and lighting conditions.
* **How is privacy handled?** No frames are written anywhere, the dashboard is bound to localhost, telemetry is off, and only numeric session summaries are logged. The camera now starts automatically (`CAMERA_AUTO_START`, on by default, off with `false`); that is a change from the first version and it is documented in the README.
* **How do you know the hand is holding the object?** I do not know it; I estimate it. Two or more fingertips inside the object's box, and an object no bigger than 2.2 × the hand, confirmed over two detection batches. Anything weaker is spoken as "near your hand" or just "I detected a cup". It is geometry on a 2D image, so a hand behind a cup can look the same as a hand holding it.
* **Why not run YOLO on every frame?** On a 2-core CPU the video loop would stall. YOLO runs at most every 0.3 s by default and is cached for the frames in between; the hand model runs on every frame by default (its median was about 31 ms per call on the i5-7200U in my run), and `HANDS_FRAME_INTERVAL=2` halves that work if you need the CPU back.
* **Does it recognise any object?** No. YOLOv8n knows the 80 COCO classes; of those, 30 handheld and desk items are on by default. Anything it is unsure about is shown as "Unknown Object" only when it is at or near a hand, and everything else is left alone.

## 7. A two-minute demo script for the video

Record your screen with a tool such as OBS or the Windows Game Bar (`Win + G`); the app itself never records. Good front light and the camera at eye level help most.

1. **0:00** Open the dashboard (monitoring starts by itself once the models have loaded; if you set `CAMERA_AUTO_START=false`, press *Start monitoring*). Say what it does and that it is local-only.
2. **0:10** Sit still: calibration, then a green `FOCUSED`. Point at the face mesh and the EAR value.
3. **0:25** Blink (nothing happens), then close your eyes for two seconds → `DROWSY` and the voice reminder.
4. **0:40** Turn your head away for three seconds → `DISTRACTED` and the voice reminder.
5. **0:55** Hold up your phone → red box → `PHONE DETECTED`. *Rehearse this one before recording: I could not test a real phone detection, and a small nano model works best when the phone is large in the frame, held upright and well lit. If it does not trigger reliably, lower "Phone detection confidence" in the sidebar a little (more false positives), or leave this step out rather than faking it.*
6. **1:10** Hold up a book or a bottle in front of the camera, one hand on it: the *Live Hand & Object Recognition* tiles show the hand, the object and `Held`, and you hear "You are holding a book." Put it on the desk next to your hand and you should hear the weaker "near your hand" wording instead. *Rehearse this with your own objects first: I have not been able to run the physical hold-an-object tests myself.* Run `python tests/manual/guided_webcam_check.py` beforehand to see which objects work well on your camera.
7. **1:30** Show the session panel: focus score, distraction causes, time per state. Move a threshold slider to show live tuning.
8. **1:40** State the honest limits (head direction is not gaze; a visible phone is not a used phone; "holding" is an estimate from hand and box positions, not proof) and press *Stop monitoring*.
