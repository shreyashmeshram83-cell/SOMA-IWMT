# SOMA-IWMT

## Phase 1 — Local Setup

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

The local dashboard connects to the laptop webcam, microphone, system telemetry, and browser trackpad surface. If a hardware device is unavailable or permission is denied, the rest of the app remains available and that sensor reports its unavailable status. The profile screen manages local SQLite profile names and priors; it is **not password-protected authentication**.

Phase 1 API routes include `GET /api/health`, `GET /api/telemetry/metrics`, `GET /api/camera/stream`, `POST /auth/login`, `GET/POST /api/priors`, and `WS /ws/telemetry`.

GitHub Actions runs backend tests and the frontend production build. Camera frame rate, microphone sample rate, and CPU utilization depend on local hardware and must be checked on the target laptop; CI does not claim those hardware benchmarks.

## Scientific Scope & Framing

SOMA-IWMT is a bio-inspired, real-time computational cognitive architecture—not a system that possesses subjective consciousness, qualia, or human-like self-awareness.

Concepts from Integrated World Modeling Theory (IWMT), Active Inference, Global Workspace Theory (GWT), Attention Schema Theory (AST), and Theory of Mind (ToM) are implemented strictly as lightweight engineering heuristics:

- **Active Inference (pymdp):** Implemented as a compact discrete-state POMDP minimizing Variational and Expected Free Energy.
- **Attention Schema:** Implemented as an explicit state-monitoring vector (`focus_target`, `salience_scores`, `internal_drives`) fed back as a discrete observation into the POMDP.
- **Global Workspace Ignition:** Implemented as a thresholded event gate (`F` exceeding a dynamic threshold) that triggers asynchronous episodic logging and motor priority overrides.
- **Theory of Mind:** Implemented as a supervised/heuristic multimodal classifier estimating user vocal affect and social engagement.

## Asynchronous Multi-Rate Execution Architecture

To prevent CPU/GPU contention, SOMA-IWMT does not run all sensors, inference, and database I/O inside a single 16 ms loop. It uses decoupled, multi-rate asynchronous workers communicating via thread-safe bounded ring buffers (`maxsize=1`, drop-oldest) and an `asyncio.Queue`.

| Subsystem | Target Rate | Execution Context | Latency Budget |
|---|---:|---|---:|
| 3D Embodiment & Interpolation | 60 Hz (16.6 ms) | Browser (`requestAnimationFrame` + Three.js) | Under 8 ms render |
| Trackpad & Audio FFT / Reflexes | 50 Hz (20 ms) | Dedicated Python Thread (`sounddevice`) / WS | Under 3 ms |
| Vision (Laptop Webcam; Optional Phone) | 15–30 Hz (33–66 ms) | Dedicated Process/Thread (OpenCV + MediaPipe) | Under 15 ms |
| Speech Emotion (SER) & Intent | 5 Hz (200 ms windows) | Async ONNX Worker Thread | Under 10 ms |
| Active Inference POMDP Core | 10–20 Hz (50–100 ms) | Main Asyncio Cognitive Loop (`pymdp`) | Under 12 ms |
| HDC Recall & SQLite Episodic Writes | Event-Driven (Async) | Background Worker (`asyncio.Queue`, SQLite WAL) | Non-blocking |

The frontend interpolates (lerps/damps) incoming 10–20 Hz cognitive state vectors at a smooth 60 FPS, while immediate startle reflexes bypass the POMDP via a fast 50 Hz reflex bus.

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
- **D — Prior $P(s_0)$:** Loaded from SQLite per user profile and updated slowly via exponential moving average at session end.

## Perception & Vision Pipelines

### 4.1 Primary Eye (Laptop Webcam) & Optional Phone Camera (aiortc)

#### Primary Default Eye (Laptop Webcam)

The vision worker captures frames directly from the built-in laptop webcam (`cv2.VideoCapture(0)` at 640x480, 15–30 FPS) into a drop-oldest ring buffer (`maxsize=1`) consumed by OpenCV optical flow and MediaPipe Face/Hand Landmarkers.

#### Optional Phone Camera Input (WebRTC)

If the user optionally opens `/mobile-eye` on a smartphone on the same local LAN, the browser captures:

```javascript
getUserMedia({
  video: {
    width: 640,
    height: 480,
    frameRate: 20
  }
})
```

and exchanges SDP Offer/Answer and ICE candidates via `POST /webrtc/offer` (or `WS /webrtc/signal`). FastAPI uses `aiortc` (`RTCPeerConnection`) to receive the `MediaStreamTrack` and seamlessly swap the ring buffer's video source from the laptop webcam to the phone camera. Disconnecting reverts immediately to the laptop webcam.

### 4.2 Speech Emotion Recognition (SER) & Intent Specification

#### Audio Window & Feature Schema

200 ms sliding window (50% overlap, 16 kHz mono) extracting a 32-dimensional feature vector:

- 13 MFCCs
- 13 $\Delta$-MFCCs
- Fundamental frequency ($F_0$ via YIN)
- $F_0$ slope
- RMS energy
- Zero-crossing rate
- Spectral centroid
- Spectral rolloff

#### Model & Training Data

- **MVP Baseline:** Deterministic rule-based prosody classifier mapping calibrated $F_0$ variance, RMS thresholds, and spectral energy to the 5 states (`calm_warm`, `excited_curious`, `stressed_tense`, `frustrated_loud`, `playful`).
- **Upgraded Model:** Compact 2-layer 1D-CNN trained offline on RAVDESS + CREMA-D datasets, exported to ONNX (`onnxruntime` CPU, under 5 ms).
- **Confidence Calibration:** Raw logits pass through temperature scaling ($T$ tuned on validation split) so confidence in `user_state` reflects calibrated probability; predictions with confidence below 0.55 default to `neutral_ambiguous`.

#### Multimodal Intent Fusion

Explicit weighted decision table combining calibrated SER output, MediaPipe head-pose yaw/pitch (`|yaw|` under 15° = eye contact), and trackpad velocity.

## Non-Blocking Episodic Memory (HDC + SQLite)

### Dimensionality & Speed

Uses 4,096-dimensional bipolar vectors (`int8`) via `torch-hd` / NumPy for sub-millisecond dot-product cosine similarity over up to 10,000 stored episodes.

### Async Isolation

When Variational Free Energy $F$ exceeds the ignition threshold (with a 3-second cooldown), the cognitive loop enqueues an immutable snapshot into:

```python
memory_queue = asyncio.Queue(maxsize=32)
```

A background worker handles hypervector binding, similarity search, and batched SQLite (WAL mode) inserts—guaranteeing zero database blocking in the cognitive loop.

## Realistic Phased Roadmap (MVP-First)

| Phase | Duration | Deliverable & Empirical Validation Gate |
|---|---|---|
| **Phase 1: Core Infrastructure & Sensors** | Week 1 (Days 1–5) | FastAPI monorepo, SQLite WAL schema, Auth/Priors API, Laptop Webcam (MediaPipe) + Mic FFT + Trackpad + psutil workers with ring buffers. **Gate:** Sustained 30 FPS webcam vision + 50 Hz audio with under 25% CPU load. |
| **Phase 2: Active Inference & 3D Embodiment (Core MVP)** | Week 2 (Days 6–10) | Concrete 3-factor pymdp POMDP ($F$ and $G$), Attention Schema state monitor, WebSocket `/stream/cognition`, React Three Fiber 60fps procedural rig + WebAudio formant synth. **Gate:** Under 12 ms POMDP tick time + smooth 60 FPS avatar reacting to face, voice spikes, and CPU load. |
| **Phase 3: Telemetry, Memory & Testing (Submission Ready)** | Week 3 (Days 11–15) | Async HDC (4096-D) + SQLite episodic queue, Live BI Telemetry Dashboard (plotting $F$, $G$, salience, ignitions), Deterministic State-to-Text reporter, 10+ pytest unit/benchmark tests + GitHub Actions CI. **Gate:** All tests green + benchmark report verified. |
| **Phase 4: Stretch Extensions (Optional)** | Week 4 (Optional) | Optional Phone aiortc WebRTC camera swap, ONNX RAVDESS/CREMA-D SER upgrade, Efference Copy echo filter, and DMN idle replay. |
