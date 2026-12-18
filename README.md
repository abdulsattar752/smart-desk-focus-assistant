# Smart Desk Focus Assistant

A real-time computer-vision assistant that watches your webcam while you work and tells you — on screen and by voice — when your attention drifts: your face leaves the frame, your eyes stay closed, your head turns away, or a phone appears in view.

New: **AI Hand Object Recognition & Voice Assistant.** It tracks your hands, names everyday objects in the camera view (phone, bottle, book, cup, laptop, …), works out whether you are *holding* one, and says so ("You are holding a book.") — without nagging. See [Hand & object recognition](#hand--object-recognition--voice-assistant).

Everything runs **locally on your laptop**: no cloud, no paid API, no video recording.

> **What it is, honestly.** It *estimates* attention from face landmarks and an object detector. It does **not** know where on the screen you are looking (that needs real gaze tracking), and a phone being *visible* does not prove it is being *used*. Likewise "holding" is *estimated* from where your fingertips are in a flat image, and only the 80 object types YOLOv8 was trained on can be named. See [Limitations](#detection-limitations).

---

## Contents

1. [Features](#features) · 2. [Technologies](#technologies) · 3. [How it works](#architecture) · 4. [Install](#installation) · 5. [Run](#running-it) · 6. [Using the webcam](#using-the-webcam) · 7. [Model downloads](#how-the-models-are-loaded-and-downloaded) · 8. [Hand & object recognition + voice assistant](#hand--object-recognition--voice-assistant) · 9. [Configuration](#configuration) · 10. [Tests](#tests) · 11. [Manual webcam tests](#manual-webcam-and-yolo-tests) · 12. [Privacy](#privacy) · 13. [Limitations](#detection-limitations) · 14. [Troubleshooting](#troubleshooting) · 15. [Future improvements](#future-improvements)

More depth (execution flow, call graph, interview talking points): [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

---

## Features

| Detects | How | Reported as |
| --- | --- | --- |
| Face present / absent | MediaPipe Face Landmarker (478 landmarks) | `NO FACE` after a 1.5 s grace period |
| Eyes closed / drowsy | Eye Aspect Ratio (EAR), smoothed, with hysteresis; blinks (< 0.4 s) are ignored | `DROWSY` when closed ≥ 1.5 s |
| Looking away | Head yaw / pitch from `cv2.solvePnP` on six landmarks, calibrated to *your* seating position | `DISTRACTED` after 2 s turned away |
| Phone in view | YOLOv8n "cell phone" class, must be seen in 3 consecutive checks | `PHONE DETECTED` |
| Overall state | Priority: phone > drowsy > no face > distracted > focused | `FOCUSED` / `DISTRACTED` / `DROWSY` / `PHONE DETECTED` / `NO FACE` |
| **Hands** (new) | MediaPipe Hand Landmarker: up to 2 hands, 21 landmarks each, drawn live | hand count, skeleton overlay |
| **Objects** (new) | The same YOLOv8n model names 30 handheld / desk objects (phone, bottle, book, cup, laptop, keyboard, mouse, remote, …) | name + confidence, box on the video |
| **Holding?** (new) | Fingertips inside the object's box, object about hand-sized, short temporal confirmation | `holding` / `near hand` / `seen` |

Also:

* **Voice alerts** (offline, `pyttsx3`): "Please focus on your work.", "You are looking away.", "Please put your phone away.", "Please keep your eyes open." Per-alert cool-down so it never nags; speaking never blocks the video.
* **Voice assistant** (new, same offline voice): "You are holding a mobile phone.", "I detected a cup near your hand.", "Unknown object detected." Once per appearance, 5 s configurable cool-down, announces again when the object changes, own ON/OFF switch.
* **Camera starts automatically** (new): `python main.py` and the dashboard switch the webcam on when they start (`CAMERA_AUTO_START=false` turns the dashboard's auto-start off). The camera is always released on stop or exit.
* **Streamlit dashboard**: dark theme with green accents, live preview with overlay, status tiles, a **Live Hand & Object Recognition** section, session timer, focus score, distraction counter with causes, time-per-state chart, recent events, start/stop, voice / phone / hand / object / voice-assistant toggles, camera choice, threshold sliders, recalibrate button.
* **Command-line mode** with an OpenCV window (`python main.py`) and a one-command self-test (`python main.py --check`).
* Handles a missing webcam, a busy camera and model-loading failures with readable messages (a missing hand or YOLO model only switches that feature off).

## Technologies

Python 3 · OpenCV · MediaPipe Face Landmarker and Hand Landmarker (Tasks API) · NumPy · YOLOv8 via Ultralytics (PyTorch, CPU) · pyttsx3 · Streamlit · pytest.

## Architecture

Detection logic knows nothing about the user interface, and both interfaces share the same pipeline.

```
                    ┌────────────────────────── src/core/pipeline.py ───────────────────────────────┐
 webcam ──► Camera ─┤► FocusEngine ─► SessionManager ─► VoiceAlertManager ─► draw_overlay ───────────┤──► FrameResult
 (ONE camera,       │   │   (core/focus_engine.py)                │ say(text)        ▲ hands, boxes     │
  utils/camera.py)  │   │                          ObjectAnnouncer ┘ (alerts/announcer.py)             │
                    └───┼───────────────────────────────────────────▲──────────────────────────────────┘
                        │ per frame                                  │ RecognitionStatus
        ┌───────────────┼─────────────────────────┬─────────────────┴──────────────────────┐
        ▼               ▼                         ▼                                          ▼
 FaceTracker      HeadPoseEstimator ──► AttentionTracker        PhoneMonitor          RecognitionEngine (core/recognition.py)
 (landmarks)      EAR ──► EyeClosureDetector    (needs 3 hits)   │                      ├─ HandTracker (MediaPipe, every frame)
                        └──────── resolve_state() ──► FocusState │                      ├─ ObjectTracker (2 runs to confirm)
                                                                 └──► ONE shared YoloDetector ◄─ associate() hand ↔ box
                                                                      (detection/yolo_backend.py: one inference per frame,
                                                                       throttled to every 0.3 s, per-frame cache)

 python main.py                       streamlit run app/dashboard.py
 └─ OpenCV window, calls               └─ VisionWorker thread owns the pipeline (producer)
    pipeline.step() in a loop             └─ Streamlit fragments only read its latest state (consumers)
```

| Folder / file | Responsibility |
| --- | --- |
| [src/detection/](src/detection/) | `face_tracking.py` (MediaPipe), `eye_tracking.py` (EAR, closure state machine), `attention.py` (head pose, calibration, looking-away state machine), `phone_detection.py` (phone consumer of YOLO + temporal confirmation), **`yolo_backend.py`** (the one shared YOLOv8 model), **`hand_tracking.py`** (MediaPipe hands), **`hand_object.py`** (hand ↔ object geometry), **`object_catalog.py`** (class lists, spoken names) |
| [src/core/](src/core/) | `focus_engine.py` (combines detectors into one state), **`recognition.py`** (hands + objects + temporal confirmation), `session_manager.py` (duration, focus %, events), `pipeline.py` (camera → engine → voice → overlay), `worker.py` (background thread for the dashboard) |
| [src/alerts/](src/alerts/) | `voice_alert.py` (cool-down logic and one non-blocking speech thread), **`announcer.py`** (what the voice assistant says and when) |
| [src/utils/](src/utils/) | `config.py` (validated settings), `camera.py`, `drawing.py`, `logger.py`, `runtime.py`, `diagnostics.py`, **`model_download.py`** (atomic one-time model download) |
| [app/](app/) | `dashboard.py` (Streamlit page) and `view_models.py` (labels, colours, settings mapping — no Streamlit, so it is unit-tested) |
| [tests/](tests/) | 556 automated tests, plus [tests/manual/guided_webcam_check.py](tests/manual/guided_webcam_check.py) (needs a camera and you) |
| `models/`, `logs/` | Downloaded model files; log files (text and numbers only) |

**Threads.** `main.py`: the main thread runs the pipeline; one extra thread speaks. Dashboard: one *vision-worker* thread runs the pipeline, one thread speaks, Streamlit's own threads only read the latest immutable result. State crosses threads through a lock, never through shared mutable objects. Both the focus alerts and the voice assistant speak through the **same** speech thread, so they can never talk over each other.

---

## Installation

Tested on **Windows 10, Python 3.12**. (macOS/Linux have not been tested; the code is portable but the camera backend and the text-to-speech engine differ there.)

All commands are run from the project folder (the one containing `main.py`).

```powershell
# 1. Create and activate a virtual environment (skip if .venv already exists)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
#    If PowerShell blocks the script:  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# 2. Install the dependencies (about 1 GB, mostly PyTorch)
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Check that everything works (camera, models, voice)
python main.py --check
```

Git Bash / macOS / Linux: activate with `source .venv/Scripts/activate` (Git Bash on Windows) or `source .venv/bin/activate`.

### Dependencies

| Package | Why | Tested version |
| --- | --- | --- |
| `mediapipe` | Face Landmarker and Hand Landmarker. Version 1.x only has the *Tasks* API, which this project uses (the old `mp.solutions` API no longer exists). It also installs `opencv-contrib-python`. | 1.4.0 |
| `opencv-python` | Webcam capture, `solvePnP`, drawing. | 5.1.0.95 |
| `numpy` | Landmark math. | 2.5.5 |
| `ultralytics` | YOLOv8 for phone detection and object recognition (installs PyTorch, CPU build on Windows). | 8.4.246 |
| `pyttsx3` | Offline voice (Windows SAPI5; uses `comtypes`/`pywin32`). | 2.99 |
| `streamlit` | Dashboard (uses `st.grid`, `st.skeleton`, `st.echarts_chart`, fragments). | 1.68.0 |
| `pytest` | Tests. | 9.2.0 |

`pip install -r requirements.txt` into an empty environment resolves to exactly these versions (checked with `pip install --dry-run`). Having both `opencv-python` and `opencv-contrib-python` installed is expected: MediaPipe requires the second, Ultralytics the first, and both are the same version.

---

## Running it

### Dashboard (recommended for demos)

```powershell
streamlit run app/dashboard.py
```

Run it **from the project folder** (so the theme in `.streamlit/config.toml` is picked up). The browser opens at <http://localhost:8501>. If Streamlit shows a first-run prompt asking for an email address, press Enter to skip it.

1. **The camera starts by itself** the first time the page opens after the server started (about 10–15 s while the models load, then the live view appears). If you prefer to start it yourself, set `CAMERA_AUTO_START=false` in `.env`; the **Start monitoring** button then works as before.
2. Look at your screen naturally for ~3 seconds: the app learns your "facing the screen" head position (*calibration*).
3. Watch the status banner, tiles, the **Live Hand & Object Recognition** section and the session statistics. Tune thresholds under **Detection thresholds**.
4. Press **Stop monitoring** to release the camera. After a manual Stop, reloading the page or opening a second tab does **not** switch the camera back on (auto-start happens once per server run). If you simply close the tab, monitoring stops itself after 3 minutes without a browser; Stop is immediate.

Sidebar controls: Start/Stop · Recalibrate head position · Voice alerts · Phone detection · **Hand tracking · Object recognition · Voice assistant** · Camera index (locked while running) · eleven threshold sliders (three new: *Object name confidence*, *Object check interval*, *Announcement cool-down*) · Reset to defaults.

The **Live Hand & Object Recognition** section shows six tiles — hand detection status, number of hands, detected object name, object confidence, hand-object link (*Holding* / *Near your hand* / *Not near a hand*) and the voice assistant ON/OFF state — plus the last voice announcement and how long ago it was spoken.

### Command-line window

```powershell
python main.py                 # live webcam window: focus monitoring + hand/object recognition + voice
python main.py --check         # self-test of camera, face model, hand model, YOLO and voice
python main.py --no-phone      # lighter on the CPU
python main.py --no-hands --no-objects   # focus monitoring only (the original behaviour)
python main.py --no-voice --no-landmarks --camera 1   # --no-voice silences the alerts AND the assistant
```

Keys in the window: `q` / `Esc` quit · `c` recalibrate · `v` focus-alert voice on/off · `a` voice assistant on/off · `h` hand tracking on/off · `o` object recognition on/off · `p` phone detection on/off · `l` face mesh on/off.

---

## Using the webcam

* The app uses your **default webcam (index 0)** with the DirectShow backend on Windows (falling back to MSMF). Use `--camera 1` or the dashboard's *Camera index* for an external camera.
* Only one program can use the camera at a time: close Teams/Zoom/browser tabs that are using it.
* Windows must allow camera access for desktop apps: *Settings → Privacy & security → Camera*.
* Sit about an arm's length from the screen, face the camera, and make sure your face is lit from the front. A window behind you makes the face dark and detection worse.
* Opening a camera takes 2–5 seconds on many laptops; this is the driver, not the app.

## How the models are loaded and downloaded

Three small model files (about 18 MB in total) are fetched **once**, on first use, into `models/`:

| File | Size | Source | Used for |
| --- | --- | --- | --- |
| `face_landmarker.task` | 3.7 MB | Google's MediaPipe model bucket (`storage.googleapis.com/mediapipe-models/face_landmarker/...`; URL in `.env.example`) | face landmarks |
| `hand_landmarker.task` | 7.8 MB | the same bucket (`.../hand_landmarker/hand_landmarker/float16/1/...`; `HANDS_MODEL_URL`) | hand tracking |
| `yolov8n.pt` | 6.5 MB | Ultralytics' GitHub release assets (fetched through Ultralytics' own downloader) | phone detection and object recognition |

* The two MediaPipe models are downloaded to a temporary `.part` file and renamed when complete, so an interrupted download never leaves a corrupt model behind. The YOLO file is fetched by Ultralytics' own downloader.
* After the first run everything works **offline**.
* If the machine is offline on the very first run the app tells you which file is missing and where it comes from; download it manually and put it in `models/`. If only the hand model fails, the app **keeps running without hand tracking**; if the YOLO model fails it keeps running without phone detection *and* object recognition. Each case shows a warning, and the face and focus monitoring is unaffected.
* **YOLOv8n** is the "nano" model: the smallest and fastest on a CPU. It knows 80 everyday object classes (COCO). **One** YOLO model serves both phone detection (class `cell phone`, id 67) and object recognition (30 handheld / desk classes by default), with a single inference per frame. It runs at most every 0.3 s, not on every frame. A phone is only reported after it was seen 3 checks in a row, an object after 2, so one lucky detection cannot trigger an alert.
* **Ultralytics analytics:** on first use the app switches off Ultralytics' optional analytics/sync feature (`settings.update({"sync": False})`, stored in `%APPDATA%\Ultralytics\settings.json`). To undo: `yolo settings sync=True`.

## Hand & object recognition + voice assistant

**What happens on every frame** (one webcam, one pipeline; nothing here opens a second camera):

1. `Camera.read()` gives one frame. The face, hands, objects and phone all read **that** frame.
2. `HandTracker` (MediaPipe) finds up to two hands and their 21 landmarks. A frame without a hand just returns "no hands"; hands entering and leaving the picture need no special handling.
3. `YoloDetector` (the single shared YOLOv8n) runs **at most every 0.3 s** (`OBJECTS_INFERENCE_INTERVAL_SECONDS`). Frames in between reuse the last result, so the video stays responsive. If a frame is asked twice (phone detection and object recognition) the result is cached: one inference per frame at most.
4. For each box of a known class, `associate()` compares it with each hand:
   * **Holding** = at least two fingertips lie inside the object's box *and* the object is about hand-sized (its longer side is at most 2.2 × the hand's size, so a hand resting on a keyboard or laptop is **not** "holding" it).
   * **Near your hand** = the boxes touch or are within 0.35 × the hand size of each other.
   * **Not near a hand** = anything else.
5. `ObjectTracker` waits until the same object was seen in 2 consecutive YOLO runs before reporting it, forgets it after 3 misses, and reports the *weakest* association of the last two runs (one lucky "holding" frame is not enough).
6. `ObjectAnnouncer` decides whether to speak, and `VoiceAlertManager.say()` hands the sentence to the existing background speech thread — the webcam loop never waits for speech.
7. The overlay draws the hand skeletons and the object boxes (green = holding, amber = near the hand, light blue = seen on its own, gray = unknown or still being confirmed); the dashboard shows the numbers.

**What the assistant says**

| Situation | Sentence |
| --- | --- |
| Holding a phone | "You are holding a mobile phone." |
| Holding a bottle / book / cup | "You are holding a bottle." / "…a book." / "…a cup." |
| Object close to the hand, but not enough evidence | "I detected a cup near your hand." |
| Object in view, no hand near it | "I detected a cup." |
| Low-confidence object in or near your hand | "Unknown object detected." |

"You are holding …" is only ever said for the *holding* case; otherwise the sentence says only what was detected.

**When it speaks (and when it does not)**

* An object that stays in view is announced **once**, not every frame.
* The same sentence is not repeated within the **cool-down** (5 s by default, `ASSISTANT_COOLDOWN_SECONDS` or the dashboard slider). If you hide the object and show it again sooner, the announcement waits until the cool-down is over.
* A **different object** — or stronger evidence about the same one (near → holding) — is announced straight away (after a 1.5 s minimum pause between any two sentences).
* "Holding" slipping back to "near" is silent. A hand with no object is silent.
* The **voice assistant has its own switch** (dashboard toggle, `a` key, `ASSISTANT_VOICE_ENABLED`), separate from the focus-alert voice. While it is off nothing is marked as announced, so switching it on announces what is in your hand at that moment.
* If the speech engine is busy, the sentence is *retried* on the next frame instead of being lost (and the cool-down only starts once it was really queued).

**What it can and cannot name.** YOLOv8 knows 80 everyday COCO classes and nothing else. By default 30 handheld / desk classes are used (phone, bottle, book, cup, laptop, keyboard, mouse, remote, scissors, clock, vase, glass, bowl, toothbrush, cutlery, fruit, umbrella, bags, …); set `OBJECTS_CLASSES=all` for every class except `person`, or list your own. Large furniture is excluded by default because it would be announced all day.

* **"Unknown Object"**: when the model is only moderately sure (confidence between `OBJECTS_CANDIDATE_CONFIDENCE` 0.25 and `OBJECTS_KNOWN_CONFIDENCE` 0.45) *and* the object is in or near a hand, the label is "Unknown Object" and no name is guessed. Objects the model was never trained on (a stapler, a specific gadget) usually produce *no* detection at all, or a wrong name with low confidence; the app cannot know the difference between "never heard of it" and "a bad view of a cup".
* **"Bottle", not "water bottle".** The model cannot tell a water bottle from a shampoo bottle, so it says "bottle". Change the wording in `SPOKEN_NAMES` in [src/detection/object_catalog.py](src/detection/object_catalog.py) if you prefer. A phone is spoken as "mobile phone", a mouse as "computer mouse", a remote as "remote control".
* **Phone consistency.** If phone detection is on, a phone the phone detector would flag (confidence ≥ `PHONE_CONFIDENCE`) is also named by the recogniser, so the two never disagree.

**Keeping it fast.** YOLO is the expensive part, so it runs on a timer, not on every frame. Raise `OBJECTS_INFERENCE_INTERVAL_SECONDS` (or the *Object check interval* slider) to use less CPU; phone detection **shares** that model, and the *faster* of the phone interval and the object interval wins while object recognition is on. The hand model runs on every frame by default; `HANDS_FRAME_INTERVAL=2` runs it on every second frame (half as many hand-model calls, a slightly less smooth skeleton). Measured once on the i5-7200U described under [limitations](#detection-limitations): with hand tracking every frame the pipeline ran at about 10.7 fps (cap 15) using about 92 % of one core; the hand model took a median 31 ms per call. With `HANDS_FRAME_INTERVAL=2` in a different scene (no hand in view): 12.1 fps, 74 %. The scenes differed, so read these as rough orders of magnitude.

## Configuration

Defaults live in [src/utils/config.py](src/utils/config.py) (every value is validated). To change them permanently copy [.env.example](.env.example) to `.env` and edit it; real environment variables override `.env`. A test keeps `.env.example` in sync with the code. Most thresholds can also be changed live in the dashboard.

| Setting | Default | Meaning |
| --- | --- | --- |
| `EYES_EAR_THRESHOLD` | 0.21 | EAR below this = eye closed |
| `EYES_PROLONGED_CLOSURE_SECONDS` | 1.5 | closed this long = drowsy (blinks < 0.4 s are ignored) |
| `ATTENTION_YAW_THRESHOLD_DEG` / `PITCH` | 30 / 25 | head turn / tilt tolerated |
| `ATTENTION_LOOK_AWAY_SECONDS` | 2.0 | looking away this long = distracted |
| `PHONE_CONFIDENCE` | 0.35 | minimum YOLO confidence |
| `ALERTS_COOLDOWN_SECONDS` | 20 | minimum gap between the same alert |
| `CAMERA_AUTO_START` | true | the dashboard switches the camera on when it first opens (`main.py` always starts at once) |
| `HANDS_ENABLED` / `HANDS_MAX_HANDS` | true / 2 | hand tracking on/off; 1 or 2 hands |
| `HANDS_FRAME_INTERVAL` | 1 | run the hand model on every Nth frame (2 saves CPU) |
| `OBJECTS_ENABLED` | true | object recognition on/off |
| `OBJECTS_CLASSES` | 30 handheld classes | comma-separated COCO names, or `all` |
| `OBJECTS_KNOWN_CONFIDENCE` / `OBJECTS_CANDIDATE_CONFIDENCE` | 0.45 / 0.25 | show the name from here up / "Unknown Object" between the two (near a hand only) |
| `OBJECTS_INFERENCE_INTERVAL_SECONDS` | 0.3 | how often YOLO looks for objects |
| `OBJECTS_CONFIRM_DETECTIONS` / `OBJECTS_CLEAR_DETECTIONS` | 2 / 3 | consecutive YOLO runs to confirm / forget an object |
| `OBJECTS_HELD_MIN_FINGERTIPS` / `OBJECTS_HAND_MARGIN` | 2 / 0.35 | fingertips inside the box to count as holding / size of the "near" zone (× hand size) |
| `ASSISTANT_VOICE_ENABLED` | true | the voice assistant on/off |
| `ASSISTANT_COOLDOWN_SECONDS` | 5 | the same sentence is not repeated within this time |
| `ASSISTANT_MIN_GAP_SECONDS` | 1.5 | minimum pause between two announcements |
| `ASSISTANT_REPEAT_AFTER_SECONDS` | 0 | 0 = once per appearance; > 0 repeats while the object stays |
| `ASSISTANT_ANNOUNCE_UNKNOWN` | true | say "Unknown object detected." |

---

## Tests

```powershell
python -m pytest
```

556 tests (about 40 s) run without a camera, browser or network:

* EAR calculation, eye-closure and blink detection, head-pose estimation, attention state transitions, phone confirmation, **alert cool-down logic**, configuration, session statistics, the focus engine, the pipeline and the worker thread.
* **Hand & object recognition:** the hand/object geometry (holding / near / none, the oversize rule), temporal confirmation, the "Unknown Object" rule, **every voice-assistant rule** (once per appearance, 5 s cool-down, change announced immediately, voice off/on, speech engine busy), the shared YOLO model's per-frame cache and throttle, model download and failure handling, the overlay drawing, auto-start, the new command-line flags and keys.
* The dashboard is tested with Streamlit's `AppTest` against a fake worker (every focus state renders, the recognition section, buttons call the right worker methods, settings reach the worker, auto-start happens once) and its presentation logic is tested directly.
* A few tests use the real MediaPipe hand model on a blank frame (skipped automatically if `models/hand_landmarker.task` is not downloaded yet).

These tests use **scripted stand-ins** (fake YOLO boxes, synthetic hand landmarks, a fake speech engine) so every rule can be checked exactly. They show the logic is right; they say **nothing** about how well the models recognise *your* phone or *your* hand on *your* camera. That is what the manual checks below are for.

## Manual webcam and YOLO tests

**0. Guided hand / object / voice test (needs you, a camera and a few objects).**

```powershell
python tests/manual/guided_webcam_check.py            # all eight scenarios, with a live preview window
python tests/manual/guided_webcam_check.py --only 2,3 # just some of them
python tests/manual/guided_webcam_check.py --mute      # silent (speech volume 0), same checks
```

It runs the real pipeline (real camera, MediaPipe, YOLO, voice) and walks you through eight scenarios: **(1)** empty hand, **(2)** holding a mobile phone, **(3)** a water bottle, **(4)** a book, **(5)** an object shown but not held, **(6)** changing objects, **(7)** the voice cool-down, **(8)** voice off, then on again. Per scenario it prints what it *measured* (frames, hands seen, objects reported, hand link, every sentence spoken with its time) and a verdict by the rule printed with it: `PASS`, `FAIL`, or `INCONCLUSIVE` when the situation the scenario needs did not happen (for example no hand in view). A `FAIL` is a real observation — "recognised, but judged near, not held" tells you what to adjust (lighting, hand position, `OBJECTS_HELD_MIN_FINGERTIPS`). No image or video is saved; only numbers and sentences are printed (and written to a file if you pass `--report`).

**1. Self-test.** `python main.py --check` should print PASS for Python/OS, Packages, Camera, Face model (it reports how many of 15 frames contained a face — sit in front of the camera), **Hand model** (ms per frame and how many frames had a hand — hold a hand up to see it), YOLO (shows ms per frame) and Voice, then "All critical checks passed."

**2. Live behaviour** (`python main.py`, or the dashboard). Sit in front of the camera and try each of these:

| Do this | Expect |
| --- | --- |
| Look at the screen for 3 s | calibration message, then `FOCUSED` (green) |
| Blink normally | blink counter increases; state stays `FOCUSED` |
| Close your eyes for 2+ s | `DROWSY`, voice: "Please keep your eyes open." |
| Turn your head left for 3+ s | `DISTRACTED`, voice: "You are looking away." (a 1 s glance does nothing) |
| Hold a phone in front of the camera for 1–2 s | red box with confidence, then `PHONE DETECTED`, voice: "Please put your phone away." |
| Show your empty hand | sky-blue hand skeleton, `hands 1`, no object, no voice |
| Hold a book / bottle / cup in your hand | green box labelled "Book <confidence> - holding", voice: "You are holding a book." (once) |
| Put the object on the desk, hands away | sky-blue box, voice: "I detected a book." (never "holding") |
| Swap to another object | the new object is announced at once |
| Leave the frame | `NO FACE` after about 1.5 s (no voice alert) |
| Press `c` / *Recalibrate* while looking at the screen | head angles re-zero |

**3. Tuning the phone detector.** Hold the phone 30–60 cm from the camera with the screen facing the lens, in good light. If it is missed, lower `PHONE_CONFIDENCE` to 0.25 or raise `PHONE_IMAGE_SIZE` to 640 (slower). If non-phones are flagged, raise the confidence. To test the detector on a single photo:

```powershell
python -c "import cv2; from src.detection.phone_detection import PhoneDetector; from src.utils.config import PhoneConfig; print(PhoneDetector(PhoneConfig(confidence=0.25)).detect(cv2.imread('photo.jpg')))"
```

---

## Privacy

* **No video or photos are recorded or saved.** Frames exist only in memory. The dashboard sends each preview frame to your own browser as an in-memory JPEG and replaces it on the next refresh.
* **The camera now switches on by itself** (a deliberate change from "only after you press Start"): `python main.py` opens it immediately, and the dashboard opens it the first time the page loads after the server started. It stays on this computer and is never recorded, and Stop releases it. If you want the old behaviour, set `CAMERA_AUTO_START=false` in `.env`.
* Hand and object recognition add **no** new data storage: hand landmarks, object boxes and spoken sentences exist only in memory (the sentence text is in `logs/app.log` as "Voice announcement queued: …"; the log has no images).
* Files written to disk: `logs/app.log` (text events such as "Session started"), `logs/sessions.jsonl` (one line of numbers per finished session: duration, focus %, event counts) and the three model files. Switch off the summaries with `SESSION_SAVE_SUMMARIES=false`.
* No account, API key, paid service or cloud call. Apart from the one-time model downloads I found no network use; I did not audit third-party libraries with a packet capture. Streamlit's anonymous usage statistics are switched off in `.streamlit/config.toml`.
* The dashboard is served to **this computer only** (`server.address = "127.0.0.1"` in `.streamlit/config.toml`). Streamlit's own default is to listen on every network interface, which would let other devices on your Wi-Fi see the live preview, so do not remove that setting or run with `--server.address 0.0.0.0` on a shared network.

## Detection limitations

These are properties of the method, not bugs to be fixed by tuning:

* **Head direction is not gaze.** The app knows which way your *head* points, not where your *eyes* look. Reading a book beside the keyboard with your head facing the screen counts as focused; looking at a second monitor counts as looking away. The head angles come from a generic 3D face model, so absolute angles are approximate (that is why there is a calibration step).
* **Eyes closed ≠ asleep.** EAR can be fooled by glasses glare, very narrow eyes, strong side light or looking far downward at a keyboard. A large head turn makes the far eye look "wider"; the app uses the nearer eye in that case. Adjust the EAR threshold for your face.
* **Phone visible ≠ phone in use.** A phone lying on the desk in view will trigger `PHONE DETECTED`. A phone held low, mostly hidden by a hand, or seen edge-on is often missed. YOLOv8n is small and fast, not the most accurate. I could verify the phone code path and false-positive behaviour on a public test set, but I could not verify a true positive at typical webcam scale, so **test it with your own phone** (see above).
* **"Holding" is an estimate from a flat image.** The app sees where your fingertips are *in the picture*, not in 3D. A hand hovering in front of an object can read as holding it; fingers curled behind a bottle, or an object mostly hidden by the hand, can make it read as only "near" or be missed. Two or more fingertips inside the object's box and a hand-sized object are required, which removes most false claims but not all.
* **Only 80 kinds of object can be named** (YOLOv8's COCO classes), and a *water bottle* is just a "bottle". Small, partly hidden, reflective or unusual objects are often missed or named wrongly; "Unknown Object" is shown only when the model is unsure *and* the object is in or near your hand. It is never shown for things the model simply does not detect.
* **No gestures.** The hands are tracked (landmarks) but gestures (thumbs-up, pointing, …) are not classified.
* **One person, one camera.** If several faces appear, the largest is used. Up to two hands are tracked, whoever they belong to.
* **The physical hold-an-object tests were not run by me** (they need a person with real objects). I checked the logic with scripted tests, and ran the real pipeline on the real camera with the real hand and YOLO models (start-up, frame rate, CPU, hands entering and leaving the picture, camera release) — but with nobody holding a phone, bottle or book. Run the guided check above to see how it behaves with your objects.
* **Lighting and angle matter.** Dark rooms, backlighting and extreme camera angles reduce accuracy.
* **Not a safety device.** Do not use it to monitor drivers or operators of machinery.
* **Preview rate.** Detection runs at about 12–15 frames per second; the dashboard preview refreshes about 5 times per second (Streamlit is not a video player). The OpenCV window is smoother.
* Performance numbers measured on an Intel i5-7200U (2 cores), no GPU: about 12 s from pressing Start to the first frame the first time; focus monitoring with phone detection uses roughly 65 % of one core at 15 fps; YOLO inference takes about 65–120 ms. **With hand tracking on every frame** a measured run reached about 10.7 fps and about 92 % of one core (hand model: median 31 ms per frame); see [Keeping it fast](#hand--object-recognition--voice-assistant) for the knobs. Newer laptops will do better.

## Troubleshooting

| Problem | What to try |
| --- | --- |
| "Could not open camera" | Close other apps using the webcam; allow camera access for desktop apps in Windows privacy settings; try `--camera 1`; run `python main.py --check`. |
| Dashboard shows "Starting…" for a long time | The first start downloads ~18 MB of models and needs internet. Look at the terminal for the error. |
| The camera switched on without me pressing Start | That is `CAMERA_AUTO_START` (default on). Set `CAMERA_AUTO_START=false` in `.env` and restart the dashboard. |
| "Hand tracking is disabled: Could not download the hand model…" | Offline on the first run. Download `hand_landmarker.task` (URL in `.env.example`) into `models/`. Everything else keeps working. |
| Hand skeleton jumps / low frame rate | `HANDS_FRAME_INTERVAL=2`, or `python main.py --no-hands`; also `OBJECTS_INFERENCE_INTERVAL_SECONDS=0.5`. |
| An object is never recognised | Only the 80 COCO classes can be named (see `OBJECTS_CLASSES`). Better light, the object 30–60 cm from the camera, not covered by your fingers; lower `OBJECTS_KNOWN_CONFIDENCE` (slider *Object name confidence*) to 0.35. |
| It says "near your hand" but I am holding it | Fewer than two fingertips are visible inside the object's box (fingers behind it, hand covering it). Hold it so your fingertips are visible, or set `OBJECTS_HELD_MIN_FINGERTIPS=1`. |
| It announces too often / not at all | Raise `ASSISTANT_COOLDOWN_SECONDS`; check the *Voice assistant* toggle (separate from *Voice alerts*) and the system volume. |
| Lots of `INFO: [environment.cc...]` lines at start-up | Harmless native logging from MediaPipe's runtime. It cannot be silenced from Python. |
| No voice | `python main.py --check` shows the voice result. Check the system volume and that Windows has a speech voice installed (*Settings → Time & language → Speech*). The app keeps working without voice. |
| Always `DISTRACTED` / wrong head angles | Press *Recalibrate* (or `c`) while looking straight at the screen. Make sure only you are in front of the camera when monitoring starts. Raise the yaw/pitch limits for an off-centre camera. |
| Closed eyes missed, or normal eyes flagged as closed | Raise the EAR threshold (missed) or lower it (false alarms; common with glasses). |
| Phone not detected | Better light, phone closer, screen towards the camera; lower the confidence slider to 0.25. |
| High CPU / fan noise | `python main.py --no-phone`, or in `.env`: `CAMERA_TARGET_FPS=10`, `PHONE_IMAGE_SIZE=320`, `PHONE_INFERENCE_INTERVAL_SECONDS=0.5`. |
| Dashboard is light-coloured / theme missing | Start Streamlit from the project folder so it finds `.streamlit/config.toml`. |
| Port 8501 in use | `streamlit run app/dashboard.py --server.port 8502` |
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again. |
| `ModuleNotFoundError: No module named 'src'` | Run commands from the project folder. |
| `cv2` import errors after upgrading packages | `opencv-python` and `opencv-contrib-python` must be installed at the same version: reinstall both together. |

## Future improvements

* **Real gaze estimation** from the iris landmarks MediaPipe already returns, plus an on-screen calibration routine.
* **Phone *use* instead of presence**: the hand/object link now exists, so combine "holding a phone" with head pitch ("looking down at a phone").
* **Hand gestures** (thumbs-up, pointing, a "stop" palm) on top of the existing hand landmarks, e.g. with MediaPipe's gesture recognizer.
* **Your own objects**: fine-tune YOLO (or use an open-vocabulary detector) so "water bottle" and your own desk items can be named, replacing "Unknown Object".
* **A better phone model**: YOLOv8s/m, or fine-tune on webcam-view phone images for the small, partly hidden phones the nano model misses.
* **History page** in the dashboard that charts `logs/sessions.jsonl` over days.
* **Wellbeing features**: blink-rate fatigue estimate, 20-20-20 eye-break reminders, posture detection with a pose model.
* **Per-user profiles** (EAR and head-pose baselines) and customisable alert messages or languages.
* **Cross-platform testing and packaging** as a single-click desktop app with a system-tray icon.
