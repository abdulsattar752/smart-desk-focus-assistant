# Smart Desk Focus Assistant

```text
 ____   __  __     _     ____   _____     ____   _____  ____   _  __
/ ___| |  \/  |   / \   |  _ \ |_   _|   |  _ \ | ____|/ ___| | |/ /
\___ \ | |\/| |  / _ \  | |_) |  | |     | | | ||  _|  \___ \ | ' /
 ___) || |  | | / ___ \ |  _ <   | |     | |_| || |___  ___) || . \
|____/ |_|  |_|/_/   \_\|_| \_\  |_|     |____/ |_____||____/ |_|\_\
FOCUS//ASSISTANT  ::  runs on this computer  ::  no cloud  ::  no uploads
```

*Prepared by **Abdul Sattar** · AI Full-Stack Engineer → Applied AI / LLM Engineer*

A real-time computer-vision assistant that watches your webcam while you work and tells you — on screen and by voice — when your attention drifts: your face leaves the frame, your eyes stay closed, your head turns away, or a phone appears in view.

New: **AI Hand Object Recognition & Voice Assistant.** It tracks your hands, names everyday objects in the camera view (phone, bottle, book, cup, laptop, …), works out whether you are *holding* one, and says so ("You are holding a book.") — without nagging. See [Hand & object recognition](#hand--object-recognition--voice-assistant).

New in the **advanced upgrade**: a second, *open-vocabulary* model that tries to name objects YOLO does not know (and honestly says "I cannot identify it" when it cannot), a voice that addresses you by name, a redesigned **nine-section dashboard**, a **voice chat** (ask a question out loud or by typing and the assistant answers in words and in its voice), a **browser screen recorder**, and an automatic **gallery of detection pictures**. See [Open-vocabulary recognition](#open-vocabulary-recognition-any-object), [Talking to the assistant](#talking-to-the-assistant), [Screen recording](#screen-recording) and [Detection images](#detection-images-gallery).

Everything runs **locally on your laptop**: no cloud, no paid API, no video recording. (The only network use is the one-time download of model files.)

> **What it is, honestly.** It *estimates* attention from face landmarks and an object detector. It does **not** know where on the screen you are looking (that needs real gaze tracking), and a phone being *visible* does not prove it is being *used*. Likewise "holding" is *estimated* from where your fingertips are in a flat image. YOLOv8 names 80 kinds of object reliably; the open-vocabulary model reaches further but is **much less reliable** (see its measured accuracy below), so its names are marked as guesses unless it is clearly sure, and an object it cannot name is reported as *unknown*, never given an invented name. See [Limitations](#detection-limitations).

---

## Contents

1. [Features](#features) · 2. [Technologies](#technologies) · 3. [How it works](#architecture) · 4. [Install](#installation) · 5. [Run](#running-it) · 6. [Using the webcam](#using-the-webcam) · 7. [Model downloads](#how-the-models-are-loaded-and-downloaded) · 8. [Hand & object recognition + voice assistant](#hand--object-recognition--voice-assistant) · 9. [Open-vocabulary recognition](#open-vocabulary-recognition-any-object) · 10. [Personalised voice](#personalised-voice) · 11. [Talking to the assistant](#talking-to-the-assistant) · 12. [Screen recording](#screen-recording) · 13. [Detection images](#detection-images-gallery) · 14. [Configuration](#configuration) · 15. [Tests](#tests) · 16. [Manual webcam tests](#manual-webcam-and-yolo-tests) · 17. [Privacy](#privacy) · 18. [Limitations](#detection-limitations) · 19. [Troubleshooting](#troubleshooting) · 20. [Future improvements](#future-improvements)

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
| **Other objects** (upgrade) | OWL-ViT open-vocabulary model in a separate background process, asked about the area around your hand about once a second; a name is used only if it clearly beats the alternatives | a name, a name marked "?", or `UNKNOWN OBJECT` |

Also:

* **Voice alerts** (offline, `pyttsx3`): "Please focus on your work.", "You are looking away.", "Please put your phone away.", "Please keep your eyes open." Per-alert cool-down so it never nags; speaking never blocks the video.
* **Voice assistant** (new, same offline voice): "You are holding a mobile phone.", "I detected a cup near your hand.", "Unknown object detected." Once per appearance, 5 s configurable cool-down, announces again when the object changes, own ON/OFF switch.
* **Camera starts automatically** (new): `python main.py` and the dashboard switch the webcam on when they start (`CAMERA_AUTO_START=false` turns the dashboard's auto-start off). The camera is always released on stop or exit.
* **Streamlit dashboard** in a *hacker-terminal* look (near-black, neon green and cyan, monospace, with optional animation) and **nine sections**: Live AI Vision, Hand & Object Recognition, Focus Monitoring, Voice Assistant, Talk to the Assistant, Screen Recording, Detection History, Captured Images Gallery and Settings. See [Running it](#running-it).
* **Personalised voice**: "Abdul Sattar, you are holding a mobile phone." The name, speech rate and volume are settings; a **Test voice** button speaks a sample.
* **Talk to the assistant**: press *Ask by voice*, say a question in English (or type it) and get the answer as text and in the voice. Questions about your focus, the session, distractions, what it sees and the time are answered exactly from the live numbers; other questions go to a local AI model (Ollama) if you have it installed. Push-to-talk only, nothing is recorded, nothing leaves this computer. See [Talking to the assistant](#talking-to-the-assistant).
* **Screen recorder** in the browser (start / stop, timer, download, screenshot) and a **gallery** of the pictures taken when an object appears in your hand (download one or all as a ZIP, delete one or all).
* **Command-line mode** with an OpenCV window (`python main.py`) and a one-command self-test (`python main.py --check`).
* Handles a missing webcam, a busy camera and model-loading failures with readable messages (a missing hand or YOLO model only switches that feature off).

## Technologies

Python 3 · OpenCV · MediaPipe Face Landmarker and Hand Landmarker (Tasks API) · NumPy · YOLOv8 via Ultralytics (PyTorch, CPU) · OWL-ViT via Hugging Face Transformers (open-vocabulary detection) · pyttsx3 · Streamlit (with a custom component for screen recording, using the browser's `getDisplayMedia` and `MediaRecorder`) · pytest (and Node.js for the recorder's JavaScript tests, optional).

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
| `transformers` | OWL-ViT, the open-vocabulary model (runs in a separate process; uses the PyTorch that Ultralytics installs), and Whisper, the speech-to-text model of *Talk to the Assistant* (loaded on the first voice question). Optional: with `OPENVOCAB_ENABLED=false` and no voice question it is never imported. | 5.27.1 |
| `pyttsx3` | Offline voice (Windows SAPI5; uses `comtypes`/`pywin32`). | 2.99 |
| `imageio-ffmpeg` | Ships an FFmpeg build, used only by *Make a shareable MP4* in the dashboard. Optional: an FFmpeg already on `PATH` is used first, and nothing else needs it. | 0.8.2 |
| `sounddevice` | Reads the microphone for *Talk to the Assistant*, only while you press *Ask by voice*. | 0.5.6 |
| `streamlit` | Dashboard (uses `st.grid`, `st.skeleton`, `st.echarts_chart`, fragments). | 1.68.0 |
| `pytest` | Tests. | 9.2.0 |

`pip install -r requirements.txt` into an empty environment resolves to exactly these versions (checked with `pip install --dry-run`). Having both `opencv-python` and `opencv-contrib-python` installed is expected: MediaPipe requires the second, Ultralytics the first, and both are the same version.

---

## Running it

### Dashboard (recommended for demos)

**Easiest on Windows:** double-click **`run_dashboard.bat`** in the project folder. It uses the project's own Python (`.venv`), starts the dashboard, and the browser opens by itself once it is ready. Close its window (or press Ctrl+C in it) to stop.

Or from a terminal:

```powershell
streamlit run app/dashboard.py
```

Run it **from the project folder** (so the theme in `.streamlit/config.toml` is picked up). The browser opens at <http://localhost:8501>. If Streamlit shows a first-run prompt asking for an email address, press Enter to skip it.

1. **The camera starts by itself** the first time the page opens after the server started (about 10–15 s while the models load, then the live view appears). If you prefer to start it yourself, set `CAMERA_AUTO_START=false` in `.env`; the **Start monitoring** button then works as before.
2. Look at your screen naturally for ~3 seconds: the app learns your "facing the screen" head position (*calibration*).
3. Watch the status banner, tiles, the **Live Hand & Object Recognition** section and the session statistics. Tune thresholds under **Detection thresholds**.
4. Press **Stop monitoring** to release the camera. After a manual Stop, reloading the page or opening a second tab does **not** switch the camera back on (auto-start happens once per server run). If you simply close the tab, monitoring stops itself after 3 minutes without a browser; Stop is immediate.

The page opens with a header that greets you for the time of day by name — **"Good morning / Good afternoon / Good evening, Abdul Sattar"** (before 05:00 and after 22:00 it says "Hello" and reminds you to rest your eyes) — with the date, what is switched on (camera, picture saving, voice), and a "Prepared by Abdul Sattar" card. The name comes from `ASSISTANT_USER_NAME` or the *Your name* field in Voice Assistant; the greeting uses this computer's clock. The page has **nine sections**, each with a one-line description; the sidebar links jump to each:

| # | Section | What is in it |
| --- | --- | --- |
| 1 | **Live AI Vision** | the camera preview with the overlay, the AI status badges (face, hands, objects, *open vocabulary*, voice), detection activity and the last picture saved |
| 2 | **Hand & Object Recognition** | the status badges `HAND DETECTED` · `OBJECT DETECTED` · `OBJECT IN HAND` · `OBJECT NOT ASSOCIATED WITH HAND` · `UNKNOWN OBJECT`, six tiles (hand status, hands, object name, confidence, hand link, voice) and an honest note on what can be named |
| 3 | **Focus Monitoring** | the focus state banner and tiles, session timer, focus score, distraction causes, time-per-state chart, recent events |
| 4 | **Voice Assistant** | on/off, your name, speech rate and volume, **Test voice**, cool-down, the last sentence spoken |
| 5 | **Talk to the Assistant** | *Ask by voice* and a typed-question box, the conversation (each answer says whether it came from the live numbers or from the local AI model), what the assistant is doing (loading, listening, thinking, speaking), Cancel, Clear conversation, a *Speak the answers* switch, and whether the local AI model (Ollama) is reachable |
| 6 | **Screen Recording** | start / stop, timer, download, screenshot; **Make a shareable MP4** (turns the download into a file WhatsApp, Google Drive and social apps accept); notes on audio, MP4 vs WebM and OBS Studio; a camera-snapshot PNG download |
| 7 | **Detection History** | one row per saved detection (time, name, confidence, status, hand link) |
| 8 | **Captured Images Gallery** | download or delete one picture, download all as a ZIP, delete all |
| 9 | **Settings** | switches (phone, hands, objects, *open vocabulary*, automatic picture saving), threshold sliders, reset to defaults, and "how the numbers are measured" with the privacy notes |

Sidebar: logo · Start / Stop · Recalibrate · Camera index (locked while running) · **Animated effects** switch · section links · privacy notes. If you started the dashboard **before** this upgrade, stop it (Ctrl+C in its terminal) and run `streamlit run app/dashboard.py` again: a running server keeps the old code in memory.

### Look and feel (hacker-terminal brand)

The dashboard is dressed as a terminal: near-black page, phosphor-green text, neon-green (`#00ff41`) accents, cyan links, a monospace font and sharp corners, with a reticle logo in the sidebar and a `>` prompt before each section heading.

* **Colours and font** are Streamlit theme settings in `.streamlit/config.toml`, so every widget follows them. Edit that one file to re-brand the page. `tests/test_streamlit_config.py` checks the contrast (body text 18.9 : 1, neon green 15 : 1, cyan links 13.5 : 1, the white label on a primary button 4.6 : 1) and that no web font is used.
* **Effects** are two small CSS files, [`app/hacker.css`](app/hacker.css) (glow, faint scan-lines, the terminal prompts, a falling-code texture behind the welcome panel) and [`app/hacker_motion.css`](app/hacker_motion.css) (the title's blinking caret and brief glitch, the greeting typing itself out, the falling code, a scrolling ticker of facts about the app, a light that slides along each section rule). [`app/branding.py`](app/branding.py) injects them.
* **Animation is optional.** The **Animated effects** switch in the sidebar turns all motion off (the still look stays), and the page also stays still when your system's *reduce motion* setting is on. The caret blinks once a second and the title glitch lasts about 0.4 s once every 7 s; nothing else blinks.
* **The camera picture is not touched by any effect.** The scan-lines are drawn over the page but the preview image sits above them; in a browser test with and without the scan-lines, the preview region was identical pixel for pixel.
* **The video overlay wears the same palette.** The boxes, labels and hand skeletons use the theme's neon green, amber, orange, red, cyan and violet (a test keeps the two in step), and four viewfinder corner brackets on the picture take the colour of the current focus state (green focused, amber distracted, orange drowsy, red phone, grey no face).
* **The terminal gets the same logo.** `python main.py` (and `--check`) print the ASCII banner above when they run in an interactive window, in green and cyan. It is plain ASCII, it is never printed into a pipe, a log file or a test capture, and `NO_COLOR=1` turns the colour off.
* **Nothing is loaded from the internet.** The font is the one built into Streamlit, the falling-code texture is generated as an inline SVG, and the tab icon is a local file. (A `:material/...:` tab icon would be fetched from a Google server; this one is not.) In a headless-Edge check of the dashboard, the only requests were to `127.0.0.1`.
* The ticker only states things that are true of the app (it runs locally, no cloud, the camera video is never recorded or sent anywhere, attention is estimated and not eye-gaze tracking); it is decoration around the page, not a detection result, and nothing animates over the camera picture.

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
* **Picture quality.** Most webcams leave an indoor picture dark and dull, and this one is only 720p at best. Switched on by default, **Improve picture** (Settings → Picture) meters the middle of every frame, lifts a dark picture toward `PICTURE_BRIGHTNESS` (and takes part of the grey haze that lifting adds back off the blacks), gently reduces a strong yellow or blue cast and adds a little colour. Before the lift it also averages the grain of a dark room away in the parts of the picture that are not moving (`PICTURE_DENOISE`; a part that moves is never smoothed, so nothing smears), and the picture shown in the dashboard is shrunk to at most 960 px wide and sharpened a little (`PICTURE_SHARPEN`, display only). It runs *before* the detectors, so landmarks, boxes and the saved gallery pictures all use the improved picture. It does not change skin tone on purpose: the whole middle of the picture is metered, not the face, and small colour casts are left to the camera so faces are not turned grey. **It cannot add detail the sensor never captured.** Digital brightening also lifts the noise, and the grain averaging only reduces that, so a lamp in front of you is still the best fix. Measured on the same recorded HD frames of a dim room (shown at 640 px wide): frame-to-frame flicker of the grain halved, the grain left in each frame fell by about a fifth, edge detail rose about 5% from the picture work and about 14% once the preview sharpening is added, and the lifted blacks came down a few levels while the brightness stayed within 4% of before. Those are numbers from one webcam in one room; they are not a promise for yours. Measured on the project's test machine: about 3 ms per 640×480 frame (7 ms at 1280×720; the grain averaging adds about 4 ms at 1280×720), and on that machine's dim desk the middle of the picture went from about 46 to about 93 (out of 255). The dashboard says "Picture auto-adjusted…" under the preview when it is working.
* **HD by default.** The camera is opened at 1280×720 and asked for Motion-JPEG, because over USB 2 the raw format only reaches about 10 fps in HD. Measured on the project's test webcam with the same display width, a 1280×720 picture has about 47% more fine edge detail than 640×480 (the extra pixels are real, not stretched), and on the same recorded frames the face finder found a face in 53% of them against 40% at 640×480. The price is time: about 4 to 20 ms more per analysed frame (the test machine varies a lot from run to run). The whole pipeline, with the picture clean-up on, ran at about 12 frames per second at 1280×720 on the test machine (13 with the clean-up off) against the 15 frames per second cap; the dashboard preview is shrunk to 960 px before it is encoded. On a slow computer, or with a camera that has no HD mode, set `CAMERA_WIDTH=640` and `CAMERA_HEIGHT=480` in `.env`; nothing else changes (the drawn labels and boxes scale with the picture size).
* Opening a camera takes 2–5 seconds on many laptops; this is the driver, not the app.

## How the models are loaded and downloaded

Three small model files (about 18 MB in total) are fetched **once**, on first use, into `models/`. The optional open-vocabulary model is much larger (about 600 MB) and is fetched once, in the background, the first time the app runs with it switched on (see below):

| File | Size | Source | Used for |
| --- | --- | --- | --- |
| `face_landmarker.task` | 3.7 MB | Google's MediaPipe model bucket (`storage.googleapis.com/mediapipe-models/face_landmarker/...`; URL in `.env.example`) | face landmarks |
| `hand_landmarker.task` | 7.8 MB | the same bucket (`.../hand_landmarker/hand_landmarker/float16/1/...`; `HANDS_MODEL_URL`) | hand tracking |
| `yolov8n.pt` | 6.5 MB | Ultralytics' GitHub release assets (fetched through Ultralytics' own downloader) | phone detection and object recognition |
| `models/huggingface/…owlvit-base-patch32` | about 600 MB | Hugging Face (`google/owlvit-base-patch32`, Apache-2.0, `safetensors` weights, no remote code is run) | the open-vocabulary tier |
| `models/huggingface/…whisper-base.en` | about 280 MB | Hugging Face (`openai/whisper-base.en`, `safetensors` weights, no remote code is run) | speech to text for *Talk to the Assistant*; fetched once, on the first voice question (forbid it with `CHAT_WHISPER_AUTO_DOWNLOAD=false`) |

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
7. The overlay draws the hand skeletons and the object boxes (green = holding, amber = near the hand, cyan = seen on its own, gray = unknown or still being confirmed); the dashboard shows the numbers.

**What the assistant says**

| Situation | Sentence |
| --- | --- |
| Holding a phone | "You are holding a mobile phone." |
| Holding a bottle / book / cup | "You are holding a bottle." / "…a book." / "…a cup." |
| Object close to the hand, but not enough evidence | "I detected a cup near your hand." |
| Object in view, no hand near it | "I detected a cup." |
| Nothing can be named, but something is in your hand | "I can see an object in your hand, but I cannot identify it confidently." |

Every sentence starts with your name ("Abdul Sattar, …"; see [Personalised voice](#personalised-voice)); a name that is only a guess is spoken as "this appears to be …". "You are holding …" is only ever said for the *holding* case; otherwise the sentence says only what was detected.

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

## Open-vocabulary recognition (any object)

YOLOv8 can only name its 80 classes. To reach further, a second model, **OWL-ViT** (Google, Apache-2.0), is asked "which of these names fits this picture?" for about **120 everyday names** (wallet, pen, charger, power bank, stapler, keys, ... see [src/detection/vocabulary.py](src/detection/vocabulary.py); add your own with `OPENVOCAB_EXTRA_LABELS`). It is a *tier behind YOLO*, not a replacement:

1. YOLO runs as before (fast, every 0.3 s). A confident YOLO name for a held object is used as it is.
2. If a hand is visible, the model is idle and YOLO is not already sure, about once a second the **area around the hand** (the hand plus 60 % of its size on every side, never the whole room) is cut out and sent to a **separate, low-priority process** running OWL-ViT. A slow answer therefore cannot slow the camera loop; the answer is picked up on a later frame.
3. The raw scores are **not probabilities** (a mouse can score 0.64 as "mobile phone"), so a name is only used when it passes four rules: its score is at least `OPENVOCAB_NAME_CONFIDENCE` (0.45); it beats the best *different* name by `OPENVOCAB_MARGIN` (0.08); it was not won by a **negative name** (the hand, fingers, a person, a face or an arm are in the vocabulary so the model can say "that is just your hand"); and the same name came back in 2 results in a row. Names that are near-synonyms (book / notebook, glass / mug) do not count against each other, but a close rival inside such a group makes the answer a **guess**.
4. Only objects *in or near* the hand are kept; things in the background are dropped. Evidence expires when the hand leaves (2 s) or no new result arrives (12 s).
5. **What is said:** a sure name (score 0.60 or more, no close rival) is spoken as a fact: "Abdul Sattar, you are holding a wallet." A weaker name is a marked guess: "…this appears to be a wallet." (shown as "Wallet?" on screen). When nothing can be named: "Abdul Sattar, I can see an object in your hand, but I cannot identify it confidently." A name is **never invented**.

The model loads in the background (the dashboard shows *Open vocabulary: loading / downloading / ready*), so the rest of the app works from the first second. If it cannot start, the badge says *unavailable* with the reason and everything else keeps running. The process only exists while hand tracking, object recognition and the open-vocabulary switch are all on; it also ends by itself if the app crashes.

**Measured on this project's test machine** (Intel i5-7200U, 2 cores, no GPU, 15.6 GB RAM, nothing else running; one run of each, so treat them as rough):

| What | Result |
| --- | --- |
| First start (download ≈ 600 MB + load) | about 167 s; later starts load from the local copy |
| Memory of the model process | about 1.0 GB (the app itself about 0.45 GB) |
| One answer | median 3.2 s, 90 % within 4.6 s (2 CPU threads, below-normal priority) |
| Camera pipeline with the model idle vs kept busy back to back | **12.2 vs 12.1 frames per second**, median 68 ms per frame in both; the app's own CPU use rose from about 82 % to 109 % of one core. No hand was in view, so the engine's own request handling is not included |
| YOLO inference while the model is busy (measured separately) | 65 ms → 107 ms median |

**How accurate is it?** On **30 public photos** (3 each of: mobile phone, water bottle, beer glass, ballpoint pen, keyboard, computer mouse, remote control, laptop, wallet, candle; ImageNet-derived, whole photos rather than hand crops) with the rules above:

* 17 of 30 photos got a name; **14 of those 17 were right (82 %)**, 3 were wrong (a mouse called a keyboard, a wallet called a camera, a wallet called a tissue box).
* 13 photos got a *sure* name; 12 were right (92 %). The wrong sure name was the mouse.
* 13 photos got no name (they would be reported as "unknown" or ignored); 4 of them had no usable box at all (a keyboard or laptop filling the whole photo is a likely reason; I did not investigate).
* **Wallets: 0 of 3.** Water bottles, glasses and laptops were weak; pens, phones, remotes and candles were good.

This is a small, easy-for-the-model proxy (clean, centred photos). **Your webcam, your hand and your desk will do worse in some cases and better in others, so treat the names as helpful guesses**, which is why uncertain ones are marked. The thresholds were *not* tuned on these 30 photos. Other models I looked at: **Florence-2** (image captioning) was far too slow on this CPU (more than 36 minutes for 30 photos without finishing), so a captioning fallback was **not** added; **CLIP** and **Grounding DINO** were not evaluated (my CLIP test crashed on the newer `transformers` API and I did not re-run it).

## Personalised voice

The assistant addresses you by name (`ASSISTANT_USER_NAME`, default "Abdul Sattar"; the dashboard field changes it live; empty means no name). It uses the offline Windows voice through `pyttsx3`: no internet, no account.

| Situation | Sentence |
| --- | --- |
| Monitoring starts (the **spoken welcome**) | "Good afternoon, Abdul Sattar. Welcome. Are you ready to focus? Hold something in your hand and I will tell you what it is." ("Good morning" 05:00–11:59, "Good afternoon" 12:00–16:59, "Good evening" 17:00–21:59, otherwise "Hello"; the last sentence is left out when hand tracking or object recognition is off) |
| First object announced, if there was no welcome | "Hello Abdul Sattar, you are holding a mobile phone." |
| Sure name, in your hand | "Abdul Sattar, you are holding a bottle." |
| Name is a guess | "Abdul Sattar, this appears to be a wallet." |
| Close to the hand | "Abdul Sattar, I detected a cup near your hand." (a guess: "I think I see a cup near your hand.") |
| Object seen, no hand near it | "Abdul Sattar, I detected a book." |
| Nothing can be named | "Abdul Sattar, I can see an object in your hand, but I cannot identify it confidently." |

The welcome is said once each time monitoring starts, before any object is named (so the first object sentence does not say "Hello" again). The welcome itself is **spoken only: it does not listen for an answer** to "Are you ready to focus?". To talk to the assistant, use [Talk to the Assistant](#talking-to-the-assistant), where you press a button first. Switch it off with *Spoken welcome* in Voice Assistant or `ASSISTANT_WELCOME_ENABLED=false`; it is also skipped when the voice assistant is off or no speech engine exists.

*Speech rate* (`ALERTS_SPEECH_RATE`, words per minute) and *volume* (`ALERTS_VOLUME`) are sliders in the Voice Assistant section; **Test voice** speaks a sample sentence with the current name and settings (it uses the running app's speech engine, or a temporary one if monitoring is stopped). Speaking never blocks the camera loop; the cool-down rules described above still apply.

## Talking to the assistant

The **Talk to the Assistant** section (5 of 9) lets you ask a question and get the answer as text *and* in the assistant's voice, the way you would talk to an AI chatbot, but on this computer.

1. Press **Ask by voice** and say your question in English, for example "What do you see?". It listens until you stop talking (at most about 12 seconds; it gives up after 6 seconds of silence). Or type the question and press **Ask**.
2. The page shows what it is doing (*preparing the speech model* → *listening* → *understanding* → *thinking* → *speaking*) and the words it heard. **Cancel** stops listening; **Clear conversation** forgets the chat; **Speak the answers** turns the voice off if you only want text.
3. The first voice question loads the speech model (about 13 s on the test machine) and, on a fresh install, downloads it once (about 280 MB). Afterwards a question takes about 2 to 3 seconds to understand.

### Two kinds of answers (each answer says which one it is)

* **Exact answers, worked out from the numbers on the page** (no AI model needed, instant): *what do you see / what am I holding*, *am I focused*, *how long have I been focused*, *how many times was I distracted*, *how long is this session*, *what time / date is it*, *what is my name*, *who are you*, *what can you do*, thank you, goodbye, hello. These never invent a number: if the camera is off it says so instead of guessing.
* **Open questions** ("give me a tip for studying", "what is the capital of France") go to a **local AI model** through [Ollama](https://ollama.com), which is free and runs on this computer. It is optional: install Ollama, run `ollama pull llama3.2` once, and the page's last line under the buttons turns to "Ollama is running with llama3.2:3b". If Ollama is not running, the assistant says so honestly and keeps answering the exact questions. The model only receives **text facts** (your focus state, session numbers, the object name) plus up to four earlier turns, never a picture or sound; the address must be this computer, otherwise the setting is refused. Its answers can be wrong and are labelled as written by the model.

### What it will not do

* **It does not claim to know where you look.** Attention is estimated from head direction; asked "where am I looking?" it says your head is turned towards or away from the screen, and the model is told never to claim more.
* **It is push-to-talk, never always listening.** The microphone opens only while you press *Ask by voice*, and it is never open while the assistant speaks. While a question is being answered the camera's own spoken reminders wait (they are not lost), so the two voices never overlap and the microphone never hears the app.
* **English only.** The speech model is `whisper-base.en`; `CHAT_WHISPER_MODEL=openai/whisper-tiny.en` is about twice as fast and a little less accurate.

### Setting it up

`pip install -r requirements.txt` installs everything (`sounddevice` for the microphone, `transformers` for the speech model). Windows must allow desktop apps to use the microphone (*Settings → Privacy → Microphone*). If the wrong microphone is used, list them with `.\.venv\Scripts\python.exe -m sounddevice` and set `CHAT_MIC_INDEX` to the number in front of the right one. All options are in the [configuration table](#configuration) and [.env.example](.env.example); `CHAT_ENABLED=false` removes the feature.

### What I verified, and what I could not

* **Verified:** the exact-answer rules, the model client against a fake Ollama server that behaves like the real one, the microphone listener (start and end of speech, with scripted loudness), the speech-to-text chain on four generated spoken questions (all four read back correctly with the production listener and the real Whisper model, offline), the chat service, the dashboard section (33 tests, 4 of them against the real service the page builds) and the camera pipeline's voice hold. With the **real `llama3.2:3b`** model through the production code: the first answer took 22.7 s (the model loads into memory), then 2.8 to 4.6 s per answer on this CPU, and "where exactly am I looking?" got "I don't have information about your current screen focus." Running it for real found a bug the fake server hid (a plain model name was sent where Ollama needed the installed tag); it is fixed and tested. The real default microphone opens at 16 kHz and a quiet room measured about 0.002 in loudness.
* **Not verified:** a complete spoken question **in your voice through your microphone**. I cannot speak to it, and I never recorded or listened to anyone's real speech, so I do not know how loud you are at your desk; if it says it heard nothing, the message gives the loudest level it measured, which tells you whether the microphone is muted or too far away. I also did not see the page with your camera running, and the quality of Whisper on accents other than the generated test voice is unknown.

## Screen recording

The **Screen Recording** section records with *your browser* (the Screen Capture API and `MediaRecorder`); the Python app never sees the video unless *you* pick the downloaded file in **Make a shareable MP4** (below), which hands it to this computer's own server only for the conversion.

1. Press **Start recording**. Your browser asks what to share (this tab, a window or the entire screen) and shows its own "sharing" indicator. Choose **this browser tab** to record just the dashboard.
2. A timer runs while it records; press **Stop**. The panel shows the duration, size, file type and **whether audio was captured**, and offers **Download recording**. **Screenshot** saves a PNG of whatever you are sharing (to your browser's downloads) while you are sharing; a separate **Download camera snapshot (PNG)** button offers the current camera frame.
3. The recording stays in the browser tab's memory until you download it and stops by itself after 30 minutes. It is never uploaded or written to the project folder by the recorder.

Honest limits: the voice comes out of your speakers, not out of the browser, so it is **only** in the file if you choose *Entire screen* and tick *Also share system audio* (the panel says what was really captured and never claims audio that is missing). Chrome and Edge record **MP4** when the browser supports it and **WebM** otherwise, and **neither is made for sharing** (next section). For long sessions or audio, use **OBS Studio** (instructions are in the dashboard). Recording works in Chromium-based browsers. I checked what Edge's `MediaRecorder` produces for every format the recorder can choose (see below), but I could not press the real screen-share prompt (a person has to), so please try one real recording.

### Sharing a recording (WhatsApp, Google Drive, Instagram, YouTube ...)

A recording straight from the browser often will not upload. Measured on real Edge files: the **MP4 is "fragmented"** (many small pieces instead of one index), uses the non-standard full-range pixel format `yuvj420p` and a variable frame rate, and the **WebM** has no duration in its header and may have an odd width or height. Players cope; the upload forms of WhatsApp and cloud drives often refuse the file ("format not supported", "can't process").

The **Make a shareable MP4** panel (open by default, right under the recorder) fixes that on this computer, nothing is uploaded: choose the file you downloaded (WebM, MP4, MKV or MOV), pick a size and press **Make shareable MP4**, then **Download MP4**.

* The result is the plain shape every service accepts: **H.264 (High profile), `yuv420p` in the normal limited range tagged BT.709, a constant 30 frames per second, square pixels with an even width and height, AAC stereo sound when there is sound, and the index at the front of the file**; metadata is stripped.
* **Standard** keeps up to 1920 pixels wide (CRF 23). **Small file** is at most 1280 pixels wide and about 1.5 Mbit/s (CRF 28), for short clips in chat or e-mail. WhatsApp compresses videos you send as *Video* anyway; to keep the quality, send the file as a *Document*.
* FFmpeg comes with the project: `pip install -r requirements.txt` installs `imageio-ffmpeg` (about 39 MB download, 105 MB on disk), which contains an FFmpeg build. An FFmpeg on your `PATH` is used first if you have one. Without any FFmpeg the panel says how to get it.
* Uploads up to 950 MB are accepted (`maxUploadSize` in `.streamlit/config.toml`; Streamlit's own default of 200 MB is smaller than a long recording). A 30-minute recording at the recorder's bit rate is about 560 MB.
* **Measured here** (i5-7200U, no GPU): the real Edge recordings of every format the app can choose (MP4 and WebM, VP8 and VP9) all converted; the outputs were checked with FFmpeg (structure `ftyp moov mdat`, not fragmented, `h264 (High)`, `yuv420p(tv, bt709)`, 30 fps, square pixels), their colours matched the originals within 3 levels out of 255, real Edge opened and seeked every output with a proper duration, and the same steps through the dashboard in a real browser (upload, convert, download) gave the same file. Speed: a 20-second 1080p clip with sound took 12.5 s on *Standard* and 6.8 s on *Small file* (1.6x and 2.9x real time; that clip is a deliberately busy test pattern, so ordinary screen recordings should be faster).
* **Not verified:** that WhatsApp, Google Drive or any social app accepts the file. I have no accounts to test with and did not upload anything anywhere. The file matches the published requirements of those services (H.264/AAC in a standard MP4), but if one of them still refuses it, tell me which one and the error message.

## Detection images (gallery)

When a **new** object appears in or near your hand, the app saves one small JPEG: a **crop around the hand and the object**, not the whole camera frame (so your face is normally not in it), with its name, time, confidence and whether it was in your hand. The same object is not saved again for 10 seconds, at most 200 pictures are kept (the oldest are deleted first), and they live in the git-ignored `activity/` folder next to a `detections.jsonl` text file. The **Captured Images** section shows them with download and delete buttons, a ZIP of all of them, and **Delete all** (with a confirmation); **Detection History** is the same data as a table.

**This is on by default** (you asked for automatic saving). To turn it off use the *Automatic capture* switch in Settings, or `ACTIVITY_ENABLED=false`. `ACTIVITY_ONLY_IN_HAND=false` also saves objects seen on their own; `ACTIVITY_FULL_FRAME=true` saves the whole frame instead of the crop.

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
| `PICTURE_ENABLED` | true | automatic brightness and colour clean-up of the camera picture |
| `PICTURE_BRIGHTNESS` / `PICTURE_COLOR` | 0.44 / 1.12 | target brightness of the middle of the picture (0.25–0.70) / colour strength (1.0 = unchanged) |
| `PICTURE_WHITE_BALANCE` | true | reduce a strong colour cast (small ones are left alone) |
| `PICTURE_DENOISE` | 0.6 | grain reduction in the parts of the picture that are not moving (0–0.9; 0 = off) |
| `PICTURE_SHARPEN` | 0.5 | crispness of the picture shown in the dashboard (0–1.5; detection and saved pictures are not affected) |
| `CAMERA_WIDTH` / `CAMERA_HEIGHT` | 1280 / 720 | camera picture size; 640 / 480 is faster on a slow computer (HD is requested as Motion-JPEG) |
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
| `ASSISTANT_ANNOUNCE_UNKNOWN` | true | say that an object cannot be identified |
| `ASSISTANT_USER_NAME` | Abdul Sattar | the name the assistant uses (empty = none) |
| `ASSISTANT_WELCOME_ENABLED` | true | a spoken "Good afternoon, <name>. Welcome. ..." each time monitoring starts |
| `ALERTS_SPEECH_RATE` / `ALERTS_VOLUME` | 170 / 1.0 | words per minute / 0.0 – 1.0 |
| `OBJECTS_SURE_CONFIDENCE` | 0.60 | a name below this is spoken as a guess ("this appears to be") |
| `OPENVOCAB_ENABLED` | true | the open-vocabulary tier on/off (off = YOLO only; nothing is downloaded or started) |
| `OPENVOCAB_AUTO_DOWNLOAD` | true | false = never download; use the model only if it is already on this computer |
| `OPENVOCAB_MODEL` | `google/owlvit-base-patch32` | Hugging Face id or a local folder |
| `OPENVOCAB_INTERVAL_SECONDS` | 1 | minimum pause between two requests (each takes ≈ 3 s on this CPU) |
| `OPENVOCAB_NAME_CONFIDENCE` / `OPENVOCAB_MARGIN` | 0.45 / 0.08 | minimum score of a name / how far it must beat the runner-up |
| `OPENVOCAB_CANDIDATE_CONFIDENCE` | 0.20 | a weaker hit in the hand is shown as "unknown object" |
| `OPENVOCAB_THREADS` | 2 | CPU threads for the model process |
| `OPENVOCAB_EXTRA_LABELS` | (empty) | extra names, e.g. `stapler, lanyard` |
| `CHAT_ENABLED` | true | the *Talk to the Assistant* section (nothing listens until you press the button) |
| `CHAT_SPEAK_REPLIES` | true | say the answer aloud as well as showing it (the *Speak the answers* switch) |
| `CHAT_LLM_ENABLED` | true | open questions go to the local AI model when Ollama is running (false = exact answers only) |
| `CHAT_LLM_URL` | `http://127.0.0.1:11434` | the model server; it **must be this computer** (`127.0.0.1`, `localhost` or `::1`), anything else is refused |
| `CHAT_LLM_MODEL` | `llama3.2` | a model you pulled with Ollama; a plain name uses whichever tag is installed (`llama3.2:1b` answers faster) |
| `CHAT_LLM_TIMEOUT_SECONDS` / `CHAT_LLM_MAX_WORDS` | 90 / 40 | how long to wait for a model answer / how long a spoken answer may be |
| `CHAT_WHISPER_MODEL` | `openai/whisper-base.en` | speech to text (`openai/whisper-tiny.en` is about twice as fast, a little less accurate) |
| `CHAT_WHISPER_AUTO_DOWNLOAD` / `CHAT_WHISPER_DIR` | true / `models/huggingface` | fetch the speech model once (about 280 MB) / where it is kept (git-ignored) |
| `CHAT_MIC_INDEX` | -1 | -1 = the system default microphone, otherwise a device number from `python -m sounddevice` |
| `CHAT_WAIT_FOR_SPEECH_SECONDS` / `CHAT_MAX_SPEECH_SECONDS` / `CHAT_END_OF_SPEECH_SECONDS` | 6 / 12 / 1.0 | give up after this much silence / stop listening after this long / a pause this long means you finished |
| `ACTIVITY_ENABLED` | true | save a crop when a new object appears in the hand |
| `ACTIVITY_FOLDER` / `ACTIVITY_MAX_IMAGES` | `activity` / 200 | where, and how many pictures are kept |
| `ACTIVITY_CAPTURE_COOLDOWN_SECONDS` | 10 | the same object is not saved again within this time |

More `OPENVOCAB_*` and `ACTIVITY_*` options (confirmation counts, crop padding, JPEG quality, full-frame saving) are documented line by line in [.env.example](.env.example).

---

## Tests

```powershell
python -m pytest
```

About 1,420 tests (about 4½ minutes) run without a camera, microphone, browser or network. (One of them runs 23 JavaScript tests of the screen recorder with Node.js; it is skipped when Node is not installed.)

* EAR calculation, eye-closure and blink detection, head-pose estimation, attention state transitions, phone confirmation, **alert cool-down logic**, configuration, session statistics, the focus engine, the pipeline and the worker thread.
* **Hand & object recognition:** the hand/object geometry (holding / near / none, the oversize rule), temporal confirmation, the "Unknown Object" rule, **every voice-assistant rule** (once per appearance, 5 s cool-down, change announced immediately, voice off/on, speech engine busy), the shared YOLO model's per-frame cache and throttle, model download and failure handling, the overlay drawing, auto-start, the new command-line flags and keys.
* The dashboard is tested with Streamlit's `AppTest` against a fake worker (every focus state renders, the recognition section, buttons call the right worker methods, settings reach the worker, auto-start happens once) and its presentation logic is tested directly.
* **Open vocabulary:** the selection rules (scores, negative names, margins, similar names), the framed message protocol, the model-process client (states, restarts, timeouts, no orphaned processes: it ran a real child process with a *fake* model), how the engine merges YOLO and open-vocabulary answers, and the new dashboard badge, note and switch. **No test downloads or runs the real model**; it was verified separately (see above).
* **Talking to the assistant:** every exact-answer rule and its wording (it must never invent a number or claim to know where you look), the fake-Ollama HTTP client (a server that answers like the real one, including the 404 for a model that is not installed; no proxy; loopback-only addresses), the microphone listener's start/end-of-speech logic, the speech-text cleaning, the chat service's turn flow, the camera pipeline's voice hold, and the dashboard section against a fake service.
* **Dashboard sections, voice, gallery, recorder:** the nine sections, callbacks of the gallery buttons (download / delete / ZIP), the personalised sentences, and the recorder component's HTML/JS/Python contract with a scripted fake browser.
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

**0b. Ten-object test (needs you, a camera and ten objects).**

```powershell
python tests/manual/ten_object_check.py                   # all ten objects, with a live preview window
python tests/manual/ten_object_check.py --only 1,5,10     # just some of them
python tests/manual/ten_object_check.py --yolo-only       # without the open-vocabulary model, to compare
```

You hold, in turn: **(1)** a mobile phone, **(2)** a water bottle, **(3)** a glass or cup, **(4)** a book, **(5)** a pen, **(6)** a keyboard, **(7)** a computer mouse, **(8)** a remote control, **(9)** a charger or cable and **(10)** an *unfamiliar* object. For each it prints what was reported (name, hand link, which model, certain or a guess) and every sentence spoken, then a verdict by the printed rules: `PASS` (right name, spoken), `MISS` (an honest "cannot identify" or no name), `WRONG` (a different name, or one spoken as a fact), `REVIEW` (object 10: a confident name for something you chose because it is unfamiliar; if the name is wrong it counts as WRONG) or `INCONCLUSIVE`. For object 10 the **correct** result is *not* to invent a name. It waits for the model to be ready first. **I have not run this one: it needs a person with real objects.** Only its judging rules and recording loop are tested here, with synthetic observations.

**0c. Screen recording in a real browser (needs you).** Open the dashboard in Chrome or Edge, press **Start recording** in *Screen Recording*, choose *this tab*, wait 10 seconds, press **Stop**, then **Download**, and play the file. Repeat once choosing *Entire screen* with *Also share system audio* ticked and check that the speech is in the file when the assistant speaks (use **Test voice**). The panel should report the file type and whether audio was captured; compare it with what you hear.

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
* Hand and object recognition keep hand landmarks, object boxes and spoken sentences only in memory (the sentence text is in `logs/app.log` as "Voice announcement queued: …"; the log has no images). The open-vocabulary process receives a picture of the area around your hand through a local pipe and keeps nothing.
* **One exception, on by default: detection pictures.** When a new object appears in or near your hand a small JPEG crop (hand and object, not the whole frame) is saved in the local, git-ignored `activity/` folder, with its name, time and confidence in `activity/detections.jsonl`. Delete one or all pictures in the dashboard (or delete the folder), or turn it off with `ACTIVITY_ENABLED=false`. Nothing is uploaded.
* **Talking to the assistant:** the microphone is opened only while you press *Ask by voice* (about 12 seconds at most) and is never open while the assistant speaks. The sound is kept in memory, turned into text on this computer by the Whisper model, and thrown away: it is not written to disk, not logged and not sent anywhere. The conversation is kept in memory only (gone when you press *Clear conversation* or stop the app). What you *said* is never logged; the *answers* are logged like every other spoken sentence ("Voice announcement queued: …" in `logs/app.log`). A model answer is made by Ollama on this computer from text facts only; `CHAT_LLM_URL` is refused unless it points at this computer. The one network use is the one-time speech-model download.
* **Screen recordings** are made by your browser and held in the tab until you download them; the app never receives them, except a file you choose yourself in *Make a shareable MP4*: it goes to this computer's own server, is converted in a temporary folder that is deleted straight afterwards, and is not kept. Files in `recordings/`, `captures/`, `screenshots/` and any `*.mp4`/`*.webm` are git-ignored so a personal video cannot be committed by accident.
* Files written to disk: `logs/app.log` (text events such as "Session started"), `logs/openvocab.log` (the model process's own messages), `logs/sessions.jsonl` (one line of numbers per finished session: duration, focus %, event counts), the model files in `models/`, and the detection pictures above. Switch off the summaries with `SESSION_SAVE_SUMMARIES=false`.
* No account, API key, paid service or cloud call. Apart from the one-time model downloads (MediaPipe, Ultralytics and, for the open-vocabulary tier, Hugging Face) I found no network use; I did not audit third-party libraries with a packet capture. Streamlit's anonymous usage statistics are switched off in `.streamlit/config.toml`, and the dashboard page uses no web font, remote image or icon from a CDN (see [Look and feel](#look-and-feel-hacker-terminal-brand)).
* The dashboard is served to **this computer only** (`server.address = "127.0.0.1"` in `.streamlit/config.toml`). Streamlit's own default is to listen on every network interface, which would let other devices on your Wi-Fi see the live preview, so do not remove that setting or run with `--server.address 0.0.0.0` on a shared network.

## Detection limitations

These are properties of the method, not bugs to be fixed by tuning:

* **Head direction is not gaze.** The app knows which way your *head* points, not where your *eyes* look. Reading a book beside the keyboard with your head facing the screen counts as focused; looking at a second monitor counts as looking away. The head angles come from a generic 3D face model, so absolute angles are approximate (that is why there is a calibration step).
* **Eyes closed ≠ asleep.** EAR can be fooled by glasses glare, very narrow eyes, strong side light or looking far downward at a keyboard. A large head turn makes the far eye look "wider"; the app uses the nearer eye in that case. Adjust the EAR threshold for your face.
* **Phone visible ≠ phone in use.** A phone lying on the desk in view will trigger `PHONE DETECTED`. A phone held low, mostly hidden by a hand, or seen edge-on is often missed. YOLOv8n is small and fast, not the most accurate. I could verify the phone code path and false-positive behaviour on a public test set, but I could not verify a true positive at typical webcam scale, so **test it with your own phone** (see above).
* **"Holding" is an estimate from a flat image.** The app sees where your fingertips are *in the picture*, not in 3D. A hand hovering in front of an object can read as holding it; fingers curled behind a bottle, or an object mostly hidden by the hand, can make it read as only "near" or be missed. Two or more fingertips inside the object's box and a hand-sized object are required, which removes most false claims but not all.
* **YOLO names only 80 kinds of object**, and a *water bottle* is just a "bottle". The open-vocabulary tier can name about 120 everyday things, including a water bottle, but it is **far less reliable** than YOLO: on 30 test photos 14 of its 17 names were right and wallets were never recognised (see [measured accuracy](#open-vocabulary-recognition-any-object)). Small, partly hidden, reflective or unusual objects are often missed or named wrongly. "Unknown Object" is shown only when something is in or near your hand and no model could name it; for an object no model detects at all, the app says nothing. It can only *name* things in its vocabulary (extend it with `OPENVOCAB_EXTRA_LABELS`). It does not recognise "any" object.
* **Cost of the open-vocabulary tier:** about 1 GB of extra memory, a one-time ≈ 600 MB download, and a name takes several seconds to appear (one answer takes about 3 s on this CPU). If that is too much, switch it off in Settings or with `OPENVOCAB_ENABLED=false`.
* **Talking to the assistant: English only, a few seconds per answer.** The speech model is `whisper-base.en` (it will mis-hear some words, names and accents); an open question takes about 3 to 5 seconds on the test CPU once the local model is loaded (about 23 s the first time) and needs Ollama; without it only the exact questions are answered. The local model sees text facts only, can be wrong, and is labelled as such. I could not test it with a real human voice (see [Talking to the assistant](#talking-to-the-assistant)).
* **No gestures.** The hands are tracked (landmarks) but gestures (thumbs-up, pointing, …) are not classified.
* **One person, one camera.** If several faces appear, the largest is used. Up to two hands are tracked, whoever they belong to.
* **The physical hold-an-object tests were not run by me** (they need a person with real objects): neither the eight-scenario check nor the ten-object check. I checked the logic with scripted tests, ran the real pipeline on the real camera with the real hand, YOLO and open-vocabulary models (start-up, frame rate, CPU, memory, camera release) — but with nobody holding anything — and ran the open-vocabulary model on 30 public photos. Run the guided checks above to see how it behaves with your objects. The screen recorder was tested only against a scripted fake browser, not in Chrome or Edge.
* **Lighting and angle matter.** Dark rooms, backlighting and extreme camera angles reduce accuracy.
* **Not a safety device.** Do not use it to monitor drivers or operators of machinery.
* **Preview rate.** Detection runs at about 12–15 frames per second; the dashboard preview refreshes about 5 times per second (Streamlit is not a video player). The OpenCV window is smoother.
* Performance numbers measured on an Intel i5-7200U (2 cores), no GPU: about 12 s from pressing Start to the first frame the first time; focus monitoring with phone detection uses roughly 65 % of one core at 15 fps; YOLO inference takes about 65–120 ms. **With hand tracking on every frame** a measured run reached about 10.7 fps and about 92 % of one core (hand model: median 31 ms per frame); see [Keeping it fast](#hand--object-recognition--voice-assistant) for the knobs. Newer laptops will do better.

## Troubleshooting

| Problem | What to try |
| --- | --- |
| "Could not open camera" | Close other apps using the webcam; allow camera access for desktop apps in Windows privacy settings; try `--camera 1`; run `python main.py --check`. |
| Dashboard shows "Starting…" for a long time | The first start downloads ~18 MB of models and needs internet. Look at the terminal for the error. |
| *Ask by voice* says "I did not hear anything" | The message includes the loudest sound it measured. Under about 0.02 means the microphone is muted, far away or the wrong one: check *Windows Settings → Privacy → Microphone → Let desktop apps access your microphone*, the default input device, and `CHAT_MIC_INDEX` (list devices with `.\.venv\Scripts\python.exe -m sounddevice`). |
| The first voice question takes a long time | The speech model (about 280 MB) is downloaded once and then loaded (about 13 s). The page says which. Offline? Put the model in `models/huggingface` first or set `CHAT_WHISPER_AUTO_DOWNLOAD=false` and use typed questions. |
| "Open questions need the free Ollama app" | Install [Ollama](https://ollama.com), run `ollama pull llama3.2`, leave it running. The built-in answers (focus, session, time, what it sees) work without it. |
| WhatsApp / Google Drive / Instagram will not take my screen recording | Use **Make a shareable MP4** in the Screen Recording section (see [Sharing a recording](#sharing-a-recording-whatsapp-google-drive-instagram-youtube-)). Browser recordings are WebM or "fragmented" MP4 files that those services often refuse. For a short clip pick *Small file*. If the converted file is still refused, note the service and its message. |
| "FFmpeg is not installed" in that panel | Run `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` (adds `imageio-ffmpeg`), or `winget install Gyan.FFmpeg`, then restart the dashboard. |
| The camera switched on without me pressing Start | That is `CAMERA_AUTO_START` (default on). Set `CAMERA_AUTO_START=false` in `.env` and restart the dashboard. |
| "Hand tracking is disabled: Could not download the hand model…" | Offline on the first run. Download `hand_landmarker.task` (URL in `.env.example`) into `models/`. Everything else keeps working. |
| Hand skeleton jumps / low frame rate | `HANDS_FRAME_INTERVAL=2`, or `python main.py --no-hands`; also `OBJECTS_INFERENCE_INTERVAL_SECONDS=0.5`. |
| An object is never recognised | Only the 80 COCO classes can be named (see `OBJECTS_CLASSES`). Better light, the object 30–60 cm from the camera, not covered by your fingers; lower `OBJECTS_KNOWN_CONFIDENCE` (slider *Object name confidence*) to 0.35. |
| It says "near your hand" but I am holding it | Fewer than two fingertips are visible inside the object's box (fingers behind it, hand covering it). Hold it so your fingertips are visible, or set `OBJECTS_HELD_MIN_FINGERTIPS=1`. |
| It announces too often / not at all | Raise `ASSISTANT_COOLDOWN_SECONDS`; check the *Voice assistant* toggle (separate from *Voice alerts*) and the system volume. |
| "Open vocabulary: downloading" for a long time | The first start downloads ≈ 600 MB from Hugging Face (about 3 minutes on a fast connection). It happens in the background; the rest of the app works meanwhile. Offline? Set `OPENVOCAB_ENABLED=false`. |
| "Open vocabulary: unavailable" | The reason is shown next to the badge and in `logs/openvocab.log`. Common: no internet on the first run (the model is not downloaded yet), or not enough free memory (it needs about 1 GB). Everything else keeps working. |
| The computer is slow with the dashboard open | Switch off *Open vocabulary* in Settings (frees ≈ 1 GB), or raise `OBJECTS_INFERENCE_INTERVAL_SECONDS`, or use `HANDS_FRAME_INTERVAL=2`. |
| Recording does not start / no audio in the file | Use Chrome or Edge. Pick *Entire screen* and tick *Also share system audio* if you need the voice in the file; otherwise use OBS Studio. |
| I changed the code or pulled an update but the dashboard looks the same, or it shows `ImportError` / `AttributeError` | Stop the dashboard (Ctrl+C) and start it again: a running Streamlit server keeps old code and old settings in memory. A server that was started with the current code notices when the project's `.py` files change afterwards and shows a "still running old code" message with the restart steps instead of a traceback. |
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
* **Better open-vocabulary recognition**: a faster or more accurate model (the one used here takes about 3 s per answer on a CPU and mislabels some objects), calibrated scores, and fine-tuning on your own desk items. A captioning fallback for objects outside the vocabulary was evaluated (Florence-2) and was too slow on a CPU.
* **A better phone model**: YOLOv8s/m, or fine-tune on webcam-view phone images for the small, partly hidden phones the nano model misses.
* **History page** in the dashboard that charts `logs/sessions.jsonl` over days.
* **Wellbeing features**: blink-rate fatigue estimate, 20-20-20 eye-break reminders, posture detection with a pose model.
* **Per-user profiles** (EAR and head-pose baselines) and customisable alert messages or languages.
* **Cross-platform testing and packaging** as a single-click desktop app with a system-tray icon.
