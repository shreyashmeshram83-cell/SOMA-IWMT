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

Validation: all 59 backend tests pass, including the warmed POMDP latency regression check (<12 ms). Recent reported warmed samples are approximately 1.5–2.0 ms per tick. The frontend production build succeeds after the latest UI changes; Vite reports a large-chunk warning but no build errors. The side-by-side layout has been visually checked, but sustained 60 FPS rendering has not been remeasured after the full-body avatar update.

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
- **D — Prior $P(s_0)$:** Initialized from the selected profile's curiosity and stress-threshold values in SQLite. Online Dirichlet adaptation of `p(A)` and `p(B)` is implemented in the Phase 3/5 background memory worker.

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
- **Current status:** FastAPI and WebSocket telemetry server, SQLite WAL profile/prior storage, MediaPipe face/hand landmark pipeline, 50 Hz audio FFT analyzer, interactive trackpad surface, and `psutil` hardware interoception are implemented. A 15-second live sample measured audio at 50 Hz, camera capture averaging 15 FPS (14–16), and vision processing averaging 17 FPS (14.2–32.3), below the vision target. Whole-system CPU reported by `psutil` averaged 70.5% during that sample; this is not an app-only overhead measurement, so the CPU gate remains unverified.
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

### Phase 4: Situational Perception, Planning & Causal Reporter — Implementation Complete

- **Current status:** Implemented and added to the live dashboard. The vision worker refines 478-point face geometry, derives observation labels for mouth, brows, head direction, hand gestures, hand position, and luminance, and exposes a timestamped `world_state`. The optional EfficientDet Lite0 model runs every third processed vision frame; when a hand is visible, alternating detector calls use a zoomed hand crop instead of a full-scene pass to improve small-item visibility without adding a second detector pass. Detection includes the model's COCO categories, uses a 0.30 confidence threshold, and explicitly reports unavailable or failed inference. Queries such as “what am I holding?” are routed to live visual evidence; saved answer corrections no longer override live vision answers. Three-step `pymdp` policy trajectories are active with a fixed bounded candidate set. Cognition WebSocket payloads include policy trajectories and evidence-based decision notes.
- **Honesty boundary:** Facial geometry is not a calibrated emotion or intent classifier. The pretrained detector recognizes COCO categories only; it has no dedicated charger or charging-cable category and cannot reliably name objects outside its training labels. Hand overlap is a visual heuristic, not proof of physical possession. The reporter states uncertainty when no confident object/hand match exists. Multi-step plans map to existing hold, gaze, chirp, soothe, and throttle behaviors; the labels do not claim physical recoil or room scanning before corresponding actuators exist. Reporter statements are template-composed from live observations and model scores, not LLM reasoning.
- **Validation status:** One full run passed all 43 backend tests, including hand-crop detection, held-object reporting, stale-correction bypass, geometry degradation, and three-step payload tests. Repeated full runs intermittently failed separate timing-sensitive WebSocket and 10,000-trace p95 checks; each passed when rerun alone, so those latency gates are not yet stable. The frontend production build passed before this backend-only change. The installed model loaded and returned a valid no-detection result on a blank-frame smoke test. Earlier live browser verification detected `person in the background (0.90)` at 12.8 FPS; performance has not been remeasured after the hand-crop scheduling change. Target-laptop object-detection CPU and live browser frame-drop measurement remain open hardware gates.
- **Decision notes and chat:** The Overview shows up to 20 concise notes grounded in free-energy, recall similarity, engagement belief changes, attention cues, and the selected policy. Repeated notes are suppressed while the same trigger, focus, and action remain active. These are inspectable summaries of model signals, not subjective thoughts or hidden chain-of-thought. A dedicated Chat page reuses the deterministic `/api/memory/explain` reporter for multi-question sessions; the transcript is browser-session state and clears on refresh or profile switch. It is not a general-purpose LLM chatbot.
- **Explicit learning:** `POST /api/learning/correction` stores user-provided answer corrections and optional source/corrected object labels locally. Corrections are reused by the deterministic reporter, and learned object labels override displayed detector labels in the UI. Training or replacing the underlying EfficientDet weights still requires a validated labeled dataset and model evaluation; local corrections improve matching/routing but do not silently retrain the neural detector.
- **Persistent graph memory:** A local SQLite graph now records profile-specific `time`, `lighting`, `gesture`, `expression`, `gaze`, `object`, `action`, and `state` nodes with weighted `co_occurs_with` and `seen_during` edges. It provides graph-supported context inference and counterfactual evidence routing; it does not claim missing sensors are observed facts. Unknown/neutral labels are excluded from inference, and relational claims are reported only when graph edges exist.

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
  * Run EfficientDet Lite0 every 3rd processed frame to detect its supported COCO object categories with spatial positions (`in your hand`, `near your hand`, `on the left`, `in the background`). Alternate hand-focused crops with full-scene passes when a hand is visible. The pretrained model does not include dedicated charger or charging-cable categories; adding those requires a separately validated model/dataset.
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

## Phase 5: Autonomous Self-Model, Affective Continuity & Offline Dreaming (Zero-LLM)

**Goal:** Elevate SOMA-IWMT into a self-modeling, temporally continuous mechanical entity with corollary self-awareness, emotional inertia, mistake correction, epistemic curiosity, and visible offline dream consolidation—strictly preserving `< 12 ms` POMDP latency and Zero-LLM execution.

### 1. Offline "Dreaming" & Memory Consolidation Engine (`backend/app/cognition/dreamer.py`)
* **Trigger Condition:** Activates automatically when `person_present == False` OR camera feed is disabled/occluded continuously for **`120 seconds` (2 minutes)**.
* **What SOMA Dreams About (Generative Replay & Counterfactual Recombination):**
  1. **Episodic Replay:** Samples high-surprisal (`F > 2.5`) episodes from SQLite WAL (encoded as 4,096-bit NumPy hypervectors) and re-evaluates saved policy scores offline.
  2. **Counterfactual Re-Simulation:** Tests alternative policies (`policy_len = 3`) against past mistake episodes (`post_action_F > 2.2`) to discover lower-Free-Energy responses for future encounters.
  3. **Symbolic Graph Stitching:** Merges recurring daytime objects, gestures, and time-of-day patterns into strengthened Phase 4 relational triples and prunes low-value noise traces.
* **Live UI Visibility (Thoughts Log + Memory Log):**
  * Every `15–20 seconds` during dream mode, broadcasts a `[DREAM]` entry to the **Thoughts Log** (e.g., *"No one is in the room—replaying earlier high-surprise motion and simulating a calmer tracking response..."* or *"Consolidating 4 daytime interactions into long-term routines..."*).
  * Persists a consolidated `[DREAM_SYNTHESIS]` summary entry into the **Memory Log** with replayed episode count, Free Energy reduction delta ($\Delta F$), and updated policy weights.
  * **Instant Wake-Up:** Immediately exits dream state (`< 50 ms`) the moment a face/hand enters the camera frame, audio spikes, or trackpad input resumes.

### 2. Self-Recognition & Corollary Discharge (`self_filter.py`)
* Correlates SOMA's own WebAudio formant output and procedural avatar motion against incoming microphone FFT and camera motion vectors.
* Tags self-caused acoustic/visual feedback as `SELF_GENERATED` so SOMA never startles at its own voice or screen reflection.

### 3. Affective Inertia & Circadian Rhythm (`affect_state.py`)
* **Mood Momentum:** Adds a slow-decaying Core Affect layer (valence + arousal with a 5–10 minute half-life) beneath fast tick emotions so startle or excitement fades naturally instead of snapping abruptly.
* **Circadian & Metabolic Coupling:** Blends `psutil` hardware load (CPU, thermal, battery) with time-of-day alertness curves to drive natural daytime curiosity and late-night drowsiness.

### 4. Dynamic Precision-Weighting & Mistake Correction (`pB` / `A` Online Updates)
* **Selective Attention Gatekeeper:** Dynamically scales sensory precision ($\gamma$) based on signal-to-noise reliability (e.g., shifting weight to audio when room luminance drops).
* **Prediction-Error Learning:** Logs `(context_hypervector, chosen_action, post_action_F)` and applies a bounded Dirichlet penalty to state-action transitions in $p(B)$ whenever `post_action_F > 2.2`.

### 5. Epistemic Curiosity & Zero-LLM Knowledge Lookup (`curiosity_worker.py`)
* When an unfamiliar object or recurring high-$G$ state persists, triggers a non-blocking background query via `Wikipedia-API` / DuckDuckGo Instant Answer (`2.0s` timeout), binds the summary into 4,096-D memory, and narrates the discovery in first person.

### 6. Self-Model, Affective Continuity & Dreaming (Zero-LLM, <12ms)

* 2-Min Dreaming: Triggers after 120s of absence/camera-off; replays high-surprisal memories, simulates counterfactuals, and logs [DREAM] thoughts & memories (wakes <50ms).

* Self-Recognition: Filters SOMA's own voice/motion to prevent self-startling.

* Mood Inertia & Circadian: Blends slow mood decay with psutil hardware load and time-of-day alertness.

* Mistake Learning & Attention: Penalizes actions in p(B) when F>2.2 and dynamically weights reliable sensors (γ).

* Epistemic Curiosity: Runs async Wikipedia-API/DuckDuckGo lookups on unknown objects.

### Phase 5 implementation status

The following local mechanisms are implemented in this codebase; this status distinguishes measured behavior from the stronger research claims in the specification:

| Area | Implemented behavior | Boundary / verification |
|---|---|---|
| Dream state | A lightweight 20 ms monitor starts consolidation after 120 seconds without a face, hand, audio spike, or recent pointer activity. A face, hand, audio spike, or pointer event exits the state. `[DREAM]` events are persisted and broadcast; synthesis runs off the cognition thread every 18 seconds. | Unit-tested state transitions. End-to-end wake latency on target hardware is not yet measured. Camera occlusion is represented by sustained absence of usable face/hand detections, not a dedicated occlusion classifier. |
| Dream replay and graph | Processes each new stored high-surprise episode once, reports its mean F, re-ranks saved per-policy G scores, strengthens graph co-occurrences from stored world-state snapshots, and removes unsupported generic graph noise. Dream summaries and normalized best-policy counts are saved in SQLite and shown in Memory. | This is bounded episodic consolidation, not a generative-model rollout. The reported alternative-policy regret is a G-score difference, not a measured ΔF; policy weights are logged, not fed back as a new learned prior. Only episodes with stored world-state/policy snapshots contribute those details. |
| Self-output filtering | Browser-generated chirps and avatar action transitions send short-lived output markers. Matching audio or camera-motion observations are tagged and suppressed during their marker windows. | Time-window correlation is a heuristic, not acoustic echo cancellation or reliable screen-reflection identification; simultaneous real-world audio/motion can also be suppressed. |
| Affective continuity | Valence and arousal use a 7.5-minute half-life. Circadian alertness and CPU/thermal/battery load influence the reported affect and policy preferences. | Circadian timing uses local clock time; it is a deterministic state model, not a clinical or human-emotion estimate. |
| Mistake learning and precision | The next observation after an action is recorded as its outcome. If F exceeds 2.2, a capped Dirichlet penalty is applied to that action’s p(B) transition evidence. Observation likelihoods are softened/sharpened using camera luminance/availability, audio availability, and sensor freshness; dim light lowers vision precision and modestly raises audio precision. | Precision is a bounded reliability proxy, not a measured signal-to-noise ratio. Learning is incremental and bounded, not a guarantee of improved behavior. |
| Wikipedia memory | Chat has an explicit Wikipedia search action with a two-second request timeout. Only the entered topic is sent externally; the returned article summary is stored locally with a packed 4,096-bit hypervector and displayed in Memory. Chat answers also expose the live evidence used. | Lookup is user-triggered rather than automatically initiated from camera labels or high-G states. An external lookup requires network access. No LLM is used. |
| Chat avatar | The existing procedural avatar appears beside Chat on desktop and reflows for narrow screens. | Chat explanations are deterministic evidence summaries, not hidden chain-of-thought or human-like reasoning. |

The Phase 5 acceptance gates remain `<12 ms` awake POMDP ticks, `<5 ms` dream replay cycles, and `<50 ms` end-to-end wake behavior. They must be measured on the target device; unit tests alone do not certify hardware-dependent gates.

## Phase 6: Causal NLG, NARS-Style Inference & Wikipedia Context (Zero-LLM)

Phase 6 connects stored Wikipedia/DuckDuckGo knowledge, episodic memory, NARS-style causal deductions, and compositional NLG across Chat, Thought Log, and the 3D Avatar while staying zero-LLM:

1. **Semantic Parser (`backend/app/reporting/semantic_parser.py`):** Extracts structured query slots (`WHY`/`WHAT`/`KNOWLEDGE`/`MEMORY`/`STATE`, target action, and cause cue such as `loud_audio` or `rapid_motion`).
2. **Spreading Activation & NARS Causal Inference (`backend/app/nars_reasoner.py`):** Pulls matching high-surprisal episodes and graph edges, and computes temporal/causal implications (`<antecedent =/> consequent>` with frequency and confidence).
3. **Dialogue Manager & Surface Realizer (`backend/app/reporting/dialogue_manager.py`):** Selects communicative intents (`EXPLAIN_CAUSE + REASSURE`, `EXPLAIN_CAUSE + REGULATE`, `EXPLAIN_KNOWLEDGE`) and synthesizes multi-clause replies.
4. **Integrated Wikipedia & DuckDuckGo Context (`backend/app/curiosity_worker.py`):** `GET /api/knowledge/search` queries Wikipedia with a DuckDuckGo Instant Answer fallback (2.0s timeout), extracts the top 3 keywords for background knowledge expansion and graph linking (`related_to`), binds summaries into 4,096-bit memory, emits a `knowledge` thought event, and `match_knowledge_memories` injects stored knowledge (and user-taught facts locked via Chat) into `/api/memory/explain` answers.
5. **Natural Social Chat & Expressive Offline Voice (`backend/app/sensors/voice_tts.py`):** Supports state-grounded social conversation (`hi`, `how are u`, `what u doing`), expressive interjections (`woahh`, `huh`, `hmm`, `ohh`) synced to POMDP affect/emotion, offline Piper TTS (`piper-tts` thread-pooled `PiperVoice` singleton when a `.onnx` model is in `backend/models/`, with procedural prosody + Web Speech fallback), arousal-modulated `length_scale`, full-utterance `self_filter` corollary discharge, and `VOICE_AUDIO` base64 WAV streaming over `WS /stream/cognition` to a Web Audio `AnalyserNode` for real-time Three.js lip-sync.
6. **Global Object Wiring, Chat Split Vision & Proactive Curiosity:** Dual-pass object detection (`backend/app/sensors/vision.py` supporting `yolo11s.onnx` / `yolov8s.onnx` at `640x640` with EfficientDet Lite0 fallback, `conf >= 0.28` on `256x256` hand crops vs `0.45` full-frame), 6-frame `RollingObjectVoteBuffer` (`>= 3/6` votes, 1.5s decay hold), zero-training few-shot 4,096-D visual prototype binding (`"This is [object_name]"` / `"Remember this as [object_name]"`, cosine similarity `> 0.80`), thin yellow multi-focus overlays on the MJPEG camera stream, POMDP gaze targets/attention (`cognition.py`), 4,096-bit episodic memory (`memory.py`), and the split Chat panel (3D Avatar above live Camera Vision). SOMA emits spontaneous `PROACTIVE_QUESTION` prompts strictly gated on silence or curiosity spikes, and locks user answers back into memory and `learned_object_labels`.
