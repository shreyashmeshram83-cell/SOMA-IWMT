# SOMA-IWMT

## Local Setup

Requirements: 64-bit Python 3.10, Node.js 20+, and Windows camera/microphone permissions.

In the PowerShell, install backend dependencies once:

```powershell
cd backend
.\setup_backend.bat
```

Start the backend in a terminal:

```powershell
.\run_backend.bat
```

In a second terminal, start the frontend:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Run backend tests with `.\run_tests.bat` from the `backend` directory.

The local dashboard connects to the laptop webcam, microphone, system telemetry, and browser trackpad surface. If a hardware device is unavailable or permission is denied, the rest of the app remains available and that sensor reports its unavailable status. When CPU temperature sensors are unavailable, the dashboard shows a bounded CPU-load stress estimate, clearly distinguished from a measured temperature. The profile screen manages local SQLite profile names and priors; it is **not password-protected authentication**.

The backend setup script installs dependencies for the current phase. After updating the project, rerun it when `backend/requirements.txt` changes; rerun `npm install` when `frontend/package.json` changes.

Phase 1 API routes include `GET /api/health`, `GET /api/telemetry/metrics`, `GET /api/camera/stream`, `POST /auth/login`, `GET/POST /api/priors`, and `WS /ws/telemetry`. Phase 3 adds `GET /api/memory/history` and the deterministic `GET /api/memory/explain` reporter.

## Phase 2 — Active Inference & Procedural Embodiment

Phase 2 implementation is complete. The backend runs a `pymdp` three-factor discrete POMDP at a 10 Hz target rate and exposes cognition separately from sensor telemetry at `WS /stream/cognition`. The stream carries the four discrete observations, three posterior belief vectors, selected action and policy scores, Attention Schema state, motor targets, and separate `surprisal`, `variational_free_energy` (F), and `expected_free_energy` (G) values. It loads the selected local profile's curiosity and stress priors from SQLite; profile selection and saving priors refresh the active model.

Observation bins are derived deterministically from the existing vision, audio-energy, trackpad, CPU, and battery sensor values. The audio bins describe energy thresholds only; they do not recognize speech or emotion. Intent labels are heuristic social-presence/trackpad cues, not a Theory of Mind or SER classifier.

The Overview page places a procedural full-body React Three Fiber avatar next to the vision input on desktop. Its gaze follows the motor targets; the rig adds articulated hands, blinking, breathing, and facial expressions driven by curiosity, fatigue, and startle. Audio observations can influence non-mouth avatar behavior, but audio-driven mouth synchronization is disabled. The optional curiosity chirp is synthesized in-browser with Web Audio and is disabled until the user enables audio. No prerecorded model, animation, or audio assets are used. Cognitive messages use a dedicated WebSocket, leaving `/ws/telemetry` unchanged.

Validation: all 25 backend tests pass, including the warmed POMDP latency regression check (<12 ms). Recent reported warmed samples are approximately 1.5–2.0 ms per tick. The frontend production build succeeds after the latest UI changes; Vite reports a large-chunk warning but no build errors. The side-by-side layout has been visually checked, but sustained 60 FPS rendering has not been remeasured after the full-body avatar update.

Phase 3 implementation is complete. The backend has a bounded asynchronous NumPy HDC memory worker, threshold-crossing ignition episode storage, aversive trace recall with a temporary POMDP preference bias, bounded background Dirichlet adaptation of `p(A)` and `p(B)`, and a deterministic history/reporter API with a dashboard timeline. Automated tests cover worker persistence, adaptation persistence and bounds, recall, and the <4 ms similarity gate. A local stress smoke test ran 100 cognition ticks alongside 50 SQLite `FULL` WAL checkpoints: maximum measured tick was 1.64 ms, p99 was 1.56 ms, and there were no checkpoint errors. Browser frame drops were not measured in that test.

GitHub Actions runs backend tests and the frontend production build. Camera frame rate, microphone sample rate, and CPU utilization depend on local hardware and must be checked on the target laptop; CI does not claim those hardware benchmarks.

## Scientific Scope & Framing

SOMA-IWMT is a bio-inspired, real-time computational cognitive architecture—not a system that possesses subjective consciousness, qualia, or human-like self-awareness.

Concepts from Integrated World Modeling Theory (IWMT), Active Inference, Global Workspace Theory (GWT), Attention Schema Theory (AST), and Theory of Mind (ToM) are implemented strictly as lightweight engineering heuristics or remain planned:

- **Active Inference (`pymdp`):** Implemented as a compact discrete-state POMDP minimizing Variational and Expected Free Energy.
- **Attention Schema:** Implemented as an explicit state-monitoring vector (`focus_target`, `salience_scores`, `internal_drives`) whose salience feeds back into the next belief update.
- **Global Workspace Ignition:** Implemented as a threshold-crossing event log in Phase 3; motor overrides are not implemented.
- **Theory of Mind:** Only coarse, explicitly heuristic social-presence and trackpad-interaction labels are currently exposed. SER and calibrated intent classification are not implemented.

## Current Multi-Rate Execution Architecture

Sensors and cognition run at separate cadences. Current workers publish their latest values to shared sensor state; the 10 Hz cognition task snapshots that state and offloads the POMDP step to a worker thread. A bounded asynchronous queue offloads hypervector encoding, similarity lookup, and SQLite WAL episode/history writes from that tick. SER remains unimplemented.

| Subsystem | Current implementation | Cadence / status |
|---|---|---|
| 3D embodiment | React Three Fiber browser render loop | Browser animation loop; target is 60 FPS, sustained rate needs a current measurement |
| Audio FFT | Dedicated `sounddevice` capture thread; 320 samples at 16 kHz per block | 50 Hz configured and unit-tested |
| Vision | Separate camera-capture and vision threads; one-slot drop-oldest frame buffer; 320×240 inference with FaceMesh and Hands alternating | Camera requests up to 30 FPS; sustained rate depends on target hardware and remains to be measured |
| Interoception | Dedicated `psutil` sampling thread | 1-second sampling interval by default |
| Active inference POMDP | 10 Hz `asyncio` cognition task; model step offloaded with `asyncio.to_thread` | Automated warmed-step test enforces under 12 ms |
| Episodic memory and recall | Bounded async worker; 4,096-bit NumPy hypervectors; indexed candidate retrieval followed by exact cosine scoring; SQLite WAL writes | Active; similarity gate tested against 10,000 stored traces |
| Online Dirichlet adaptation | Bounded `p(A)`/`p(B)` concentrations, forgetting factor 0.01, background-only updates and SQLite persistence | Tests cover bounded concentrations, persistence, and consumption by the inference model; live long-run stability remains to be observed |
| SER | Not implemented | Optional Phase 4 |

The browser renders the latest cognition state independently of the sensor workers. There is no separate 50 Hz reflex bus in the current implementation.

## Formal POMDP & Free Energy Specification

### 3.1 Distinct Mathematical Definitions

The codebase strictly separates three quantities that are never used interchangeably:

#### Sensory Surprise (Surprisal)

Raw negative log-likelihood of an observation under the current generative model:

$$
\mathcal{I}(o_t) = -\ln P(o_t)
$$

#### Variational Free Energy (`F`) — Perception / Belief Updating

Upper bound on surprisal minimized at each cognitive tick to infer the posterior belief $Q(s_t)$ over hidden states:

$$
F[Q, o_t]
=
\underbrace{
D_{KL}\big[
Q(s_t) \,\Vert{}\, P(s_t)
\big]
}_{\text{Complexity}}
-
\underbrace{
\mathbb{E}_{Q(s_t)}
\big[
\ln P(o_t \mid s_t)
\big]
}_{\text{Accuracy}}
$$

#### Expected Free Energy (`G`) — Action / Policy Selection

Evaluated over candidate policies $\pi$ (1–3 steps ahead) to balance homeostatic goals (pragmatic value) and uncertainty reduction (epistemic value):

$$
G(\pi)
=
\sum_{\tau}
\Big(
\underbrace{
D_{KL}\big[
Q(o_\tau \mid \pi) \,\Vert{}\, P(o_\tau \mid C)
\big]
}_{\text{Risk (Goal Deviation)}}
+
\underbrace{
\mathbb{E}_{Q(s_\tau \mid \pi)}
\big[
H(P(o_\tau \mid s_\tau))
\big]
}_{\text{Ambiguity (Epistemic Uncertainty)}}
\Big)
$$

### 3.2 Concrete pymdp Generative Model

To guarantee under 12 ms belief updates on CPU, the discrete POMDP is bounded to 3 hidden state factors and 4 observation modalities:

#### Hidden State Factors (`s`)

1. `env_activity` — 3 states: `[quiet, active_motion, abrupt_startle]`
2. `user_engagement` — 3 states: `[absent, passive_present, interacting]`
3. `internal_homeostasis` — 3 states: `[optimal, fatigued_hot, understimulated_bored]`

#### Observation Modalities (`o`)

1. `vision_obs` — 4 bins: `[none, peripheral_motion, face_centered, rapid_approach]`
2. `audio_obs` — 4 bins: `[silence, ambient_airflow, calm_speech, startle_spike]`
3. `tactile_obs` — 3 bins: `[no_touch, gentle_stroke, rapid_tap]`
4. `interoception_obs` — 3 bins: `[nominal, high_cpu_or_low_bat, idle_stagnant]`

#### Action / Policy Space (`pi`) — 5 Discrete Actions

1. `hold_idle`
2. `orient_gaze_to_motion`
3. `emit_curious_chirp`
4. `enter_soothe_posture`
5. `throttle_low_power`

#### Matrices

- **A — Likelihood $P(o\vert{}s)$:** Initialized with domain-defined observation probabilities (e.g., `abrupt_startle` maps with $0.85$ probability to `startle_spike`).
- **B — Transitions $P(s_{t+1}\vert{}s_t, a)$:** Encodes how actions alter states (e.g., `orient_gaze_to_motion` transitions `peripheral_motion` to `face_centered`; `throttle_low_power` reduces `fatigued_hot`).
- **C — Log-Preferences $\ln P(o\vert{}C)$:** Encodes homeostatic drives (strong positive preference for nominal interoception and gentle stroke; strong negative preference for `high_cpu_or_low_bat` and `startle_spike`).
- **D — Prior $P(s_0)$:** Initialized from the selected profile's curiosity and stress-threshold values in SQLite. Automatic session-end or Dirichlet adaptation is not implemented; online adaptation is planned for Phase 3.

## Perception & Vision Pipelines

### 4.1 Primary Eye (Laptop Webcam) & Planned Phone Camera

#### Primary Default Eye (Laptop Webcam)

The vision worker captures frames directly from the built-in laptop webcam (`cv2.VideoCapture(0)` at 640x480, up to 30 FPS) into a drop-oldest ring buffer (`maxsize=1`). MediaPipe inference uses 320x240 frames and alternates FaceMesh and Hand Landmarker calls on successive frames, carrying forward the latest result from the other model; OpenCV optical flow still updates on each processed frame.

#### Optional Phone Camera Input (Phase 4 — Planned)

The `/mobile-eye` page and WebRTC signaling routes are not implemented yet. The optional Phase 4 extension may let a phone on the same local network provide video through `aiortc`. The planned browser capture is:

```javascript
getUserMedia({
  video: {
    width: 640,
    height: 480,
    frameRate: 20
  }
})
```

The planned flow exchanges SDP Offer/Answer and ICE candidates, receives a media track through `aiortc`, and switches the vision source between phone and laptop camera.

### 4.2 Audio Features and Optional Speech Emotion Recognition

#### Current Audio Input

The current audio worker processes 320-sample mono frames at 16 kHz (50 frames per second) and reports RMS energy plus a normalized 32-bin spectrum. Cognition bins audio energy heuristically; the current implementation does not recognize speech or infer emotion.

#### Optional SER Upgrade (Phase 4 — Planned)

The following is a possible Phase 4 upgrade, not part of the current sensor pipeline:

- Extract a richer feature set from overlapping 200 ms windows, such as MFCCs, pitch, RMS, zero-crossing rate, spectral centroid, and rolloff.
- Optionally evaluate a compact model trained on RAVDESS/CREMA-D and exported to ONNX; confidence calibration would require a held-out validation set.

#### Multimodal Intent Fusion

SER-based intent fusion and head-pose cues are not implemented. They remain optional future work; current cognition uses audio-energy observations and trackpad input only.

## Development Roadmap & Verification Gates

### Phase 1: Sensory Infrastructure & Interoception — Implementation Complete (Hardware Gate Tuning)

- **Deliverables:** FastAPI and WebSocket telemetry server, SQLite WAL profile/prior storage, MediaPipe face/hand landmark pipeline, 50 Hz audio FFT analyzer, interactive trackpad surface, and `psutil` hardware interoception.
- **Current status:** 25/25 backend tests pass. A 15-second live sample measured audio at 50 Hz, camera capture averaging 15 FPS (14–16), and vision processing averaging 17 FPS (14.2–32.3), below the vision target. Whole-system CPU reported by `psutil` averaged 70.5% during that sample; this is not an app-only overhead measurement, so the CPU gate remains unverified.
- **Gate targets:**
  - Vision capture and landmark pipeline: **20–30 FPS** sustained on the target machine.
  - Audio FFT stream: **50 Hz** sustained.
  - System CPU overhead: **under 25%** during an idle-to-moderate baseline.

### Phase 2: Active Inference Loop & Procedural Embodiment — Core Complete (60 FPS Gate Waived)

- **Deliverables:** Three-factor POMDP (`Env Activity`, `User Engagement`, `Internal Homeostasis`), Attention Schema tracking, 10 Hz cognition stream, live dashboard telemetry for $F$, $G$, and surprisal, and a full-body articulated Three.js avatar.
- **Current status:** The cognition stream and side-by-side vision/avatar layout are implemented. The warmed POMDP test enforces a **<12 ms** tick ceiling; live samples were about **2.6–5.4 ms/tick**. The production frontend build passes with no errors (Vite reports a large-chunk warning). Avatar rendering is tuned for lower GPU cost (1× pixel ratio, no MSAA or real-time shadows). The latest target-browser page-animation sample was **about 45.5 FPS**—below 60, but the user has waived that gate. This `requestAnimationFrame` measurement is not a direct GPU-completion measurement; the visual tradeoff is reduced smoothness. Audio-driven mouth synchronization is disabled.
- **Gate targets:**
  - POMDP tick latency: **<12 ms**, with no blocking I/O inside the cognitive loop.
  - Frontend 3D avatar: **at least 60 FPS** sustained.
  - Production frontend build: clean TypeScript and Vite build with zero errors.

### Phase 3: Episodic Memory, Aversive Recall & Online Adaptation — Implementation Complete

- **Current status:** The async memory worker, 4,096-bit NumPy hypervector encoding, bounded queue, SQLite WAL episode/history/adaptation persistence, aversive recall bias, bounded `p(A)`/`p(B)` updates, timeline, and deterministic reporter are implemented. Ignition is a rising edge of `F > 2.5` with a 3-second cooldown; only severe ignitions are stored as aversive traces. Automated behavior and latency checks pass. A local cognition/WAL-checkpoint stress smoke test passed; browser frame-drop measurement remains outstanding.
- **Deliverables:**
  1. **Non-blocking episodic memory worker:** An `asyncio.Queue` consumer binds sensory and affective state into 4,096-dimensional NumPy hypervectors and writes episodes to SQLite WAL on Global Workspace ignition events. A locality-sensitive candidate index narrows traces before exact cosine scoring.
  2. **Aversive memory recall bias:** Tag episodes with high negative valence when ignition occurs with severe variational free energy ($F > 2.5$). On later ticks, query sensory hypervectors against stored aversive traces; similarity **above 0.78** injects a temporary aversive prior bias into the $C$-matrix before escalation, enabling pre-emptive pupil dilation, defensive posture, or cautious policy selection.
  3. **Asynchronous Dirichlet adaptation (`p(A)` and `p(B)`):** Update observation-likelihood and state-transition concentration counts only in the background worker, never in the real-time POMDP tick. Bound updates with forgetting factor $\eta \in [0.005, 0.02]$ and concentration floors/ceilings. Implemented with $\eta=0.01$ and persisted profile-specific concentrations.
  4. **Ignition timeline and deterministic state-to-text reporter:** Plot $F$, $G$, and ignition events; provide rule-based explanations of current focus, policy rationale, and episodic recall without an LLM.
- **Gate targets:**
  - Memory lookup and cosine similarity: **under 4 ms** per tick; tested against 10,000 stored traces.
  - No frame drops or POMDP tick spikes during SQLite WAL checkpoint writes; local tick-latency smoke test passed, but browser frame drops were not measured.

### Phase 4: Stretch Extensions — (Upgrade)

- ## Engineering Spec: Zero-LLM Situational Perception, Planning & Causal NLG Upgrade

Upgrade SOMA-IWMT from raw telemetry logging to an autonomous, situationally aware cognitive agent without adding any LLMs or violating the `< 12 ms` POMDP tick budget.

### a. Semantic Scene & Expression Extractor (`backend/app/sensors/scene_observer.py`)
Extend the background vision worker to populate a structured `world_state` snapshot every tick:
* **Facial Expression Geometry (from existing 478 MediaPipe Face Landmarks — ~0 ms overhead):**
  * Compute Smile/Frown ratio (mouth corner offset vs. lip center $\rightarrow$ `smiling`, `frowning`, `neutral`).
  * Compute Mouth Aspect Ratio (MAR $\rightarrow$ `speaking / surprised`, `closed`).
  * Compute Eyebrow elevation/furrow ($\rightarrow$ `surprised`, `focused / furrowed`, `relaxed`).
  * Compute Head Pose & Gaze (`yaw`, `pitch` $\rightarrow$ `looking directly at me`, `looking away`, `tilted`).
* **Hand Gesture & Object Detection:**
  * Classify finger extension landmarks into gestures (`open_palm`, `waving`, `closed_fist`, `none`).
  * Run a quantized lightweight object detector (`efficientdet_lite0.tflite`, ~3–5 ms) every 3rd frame in the vision thread to detect common room objects (`person`, `cell phone`, `cup`, `book`, `bottle`, `laptop`, `chair`) with spatial positions (`near your hand`, `on the left`, `in the background`).
  * Compute mean frame luminance (`dim indoor light`, `well-lit room`).

### b. Multi-Step Temporal Horizon in Active Inference (`backend/app/cognition/`)
* Increase `pymdp` planning horizon `policy_len` from `1` to `3` steps so Expected Free Energy ($G$) evaluates multi-step behavioral trajectories rather than single-tick reflexes:
  * Social Investigation: `[TRACK_GAZE -> CHIRP_GREET -> LISTEN]`
  * Self-Preservation / Recovery: `[RECOIL -> SOOTHE_POSTURE -> MONITOR_THERMAL]`
  * Epistemic Exploration: `[SCAN_ROOM -> CHIRP_CURIOUS -> TRACK_GAZE]`

### c. Compositional Causal Reporter & Autonomous Thought Stream (`backend/app/cognition/reporter.py`)
Replace static database-style strings with a **Semantic Intent-Slot Router + Compositional Grammar**:
* **Intent-Slot Routing:** Map free-form user questions (any phrasing or combined questions) onto cognitive facets: `VISION_OBJECTS`, `USER_EXPRESSION`, `INTERNAL_STATE`, `MEMORY_RECALL`, and `CAUSAL_WHY`.
* **Qualitative Banding & First-Person Causal Chaining:**
  * Map raw metrics to qualitative states (`similarity < 0.45` = unfamiliar, `0.45–0.78` = faint déjà vu, `>= 0.78` = sharp aversive recall; `F > 2.5` = startled; `fatigue > 0.6` = heavy load).
  * Dynamically assemble first-person sentences from live `world_state`, winning $A_{schema}$ salience factor, and lowest-$G$ policy (e.g., describing detected room objects, the user's live facial expression, or why a posture shift occurred).
* **Spontaneous Inner Monologue (Global Workspace Broadcast):**
  * Whenever Global Workspace Ignition fires (`F > 2.5`, engagement drop, or recall similarity $> 0.65$), emit an unprompted first-person thought event over the WebSocket stream to display on the avatar panel, paired with subtle micro-behaviors (cursor glances, squinting under high $F$, chest sigh on CPU recovery).
 
### Phase 5: Self-Model, Affective Continuity & Dreaming (Zero-LLM, <12ms)
(Not implemented yet)
* **2-Min Dreaming:** Triggers after 120s of absence/camera-off; replays high-surprisal memories, simulates counterfactuals, and logs `[DREAM]` thoughts & memories (wakes `<50ms`).
* **Self-Recognition:** Filters SOMA's own voice/motion to prevent self-startling.
* **Mood Inertia & Circadian:** Blends slow mood decay with `psutil` hardware load and time-of-day alertness.
* **Mistake Learning & Attention:** Penalizes actions in $p(B)$ when $F > 2.2$ and dynamically weights reliable sensors ($\gamma$).
* **Epistemic Curiosity:** Runs async `Wikipedia-API`/DuckDuckGo lookups on unknown objects.
