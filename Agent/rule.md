# Always stick to the plan to complete the project.
# SOMA-IWMT — AI Coding Agent Rules & Technical Guardrails (v2.1)

You are building **SOMA-IWMT**, a **100% Zero-LLM**, bio-inspired, real-time embodied cognitive architecture with a **Python/FastAPI** backend and a **React + Three.js** procedural 3D frontend.

---

## 1. Hard Architectural Prohibitions
1. **STRICT ZERO-LLM POLICY:**
   - NEVER import or call any LLM, VLM, or generative cloud API (`openai`, `anthropic`, `google-generativeai`, `ollama`, `llama-cpp`, `langchain`, or cloud TTS/STT).
   - All inference, state reporting, and Q&A MUST use `pymdp` POMDPs, deterministic/ONNX signal classifiers, `torch-hd` / NumPy vectors, and template-based state reporters.
2. **VISION & HARDWARE SCOPE:**
   - Primary eye MUST be the **built-in laptop webcam** (`cv2.VideoCapture(0)`).
   - Phone camera (`aiortc` WebRTC) is strictly an **optional, hot-swappable video source** (Phase 4). The system must boot and run completely with only the laptop webcam.
   - NEVER include BME680, VOC gas sensors, Arduino, or ESP32 serial code.
3. **HONEST SCIENTIFIC FRAMING:**
   - Never label code, comments, UI text, or docs as "true consciousness" or "subjective self-awareness." Use accurate engineering terms: **functional state-monitoring**, **variational belief updating**, **salience gating**, and **procedural embodiment**.
4. **NO FAKE MATH STUBS:**
   - Never mock Free Energy, FFT, or cosine similarity with random numbers. Implement the exact equations defined in Section 3.

---

## 2. Asynchronous Multi-Rate Concurrency Rules (CRITICAL)
NEVER run vision, audio, SER, POMDP, HDC, and SQLite synchronously inside one 16 ms loop. Enforce these boundaries:
- **Frontend Render:** 60 Hz (`requestAnimationFrame`), interpolating incoming cognitive states smoothly.
- **Fast Reflex Bus (Audio FFT / Trackpad):** 50 Hz (20 ms) in a dedicated thread; startle spikes trigger immediate motor reflex flags.
- **Vision Worker (Laptop Webcam default; optional `aiortc` phone swap):** 15–30 Hz in a dedicated worker thread reading from a **drop-oldest ring buffer (`maxsize=1`)**.
- **Cognitive POMDP Loop (`pymdp`):** 10–20 Hz (50–100 ms tick budget, < 12 ms compute time).
- **SER / Intent Worker:** 5 Hz (200 ms sliding audio windows).
- **Episodic Memory (HDC + SQLite WAL):** Strictly non-blocking background worker consuming from `asyncio.Queue`. NEVER execute `sqlite3` writes or 4,096-D vector scans inside the POMDP tick function.

---

## 3. Mathematical & Model Invariants
1. **Separate Free Energy Measures:**
   - `surprisal`: -ln P(o_t)
   - `variational_free_energy` (F): Complexity minus Accuracy (used for state inference `infer_states()`).
   - `expected_free_energy` (G(pi)): Risk plus Ambiguity (used for policy selection `infer_policies()`).
   - Expose all three as distinct fields in telemetry schemas—never conflate them into one ambiguous `"free_energy"` scalar.
2. **Compact `pymdp` State Space:**
   - Hidden factors: `env_activity` (3), `user_engagement` (3), `internal_homeostasis` (3).
   - Observations: `vision_obs` (4), `audio_obs` (4), `tactile_obs` (3), `interoception_obs` (3).
   - Actions: 5 discrete policies (`hold_idle`, `orient_gaze_to_motion`, `emit_curious_chirp`, `enter_soothe_posture`, `throttle_low_power`).
3. **SER & Intent Calibration:**
   - Extract the 32-dim audio feature vector (13 MFCCs, 13 delta-MFCCs, F0, F0 slope, RMS, ZCR, spectral centroid, rolloff).
   - Calibrate confidence scores; if `confidence < 0.55`, output `neutral_ambiguous`.
4. **Procedural 3D & Audio Only:**
   - No pre-baked `.glb`/`.fbx` animation clips or `.mp3`/`.wav` voice files. Drive Three.js rigs via procedural IK/oscillators and audio via WebAudio API formant synthesis.

---

## 4. Coding & Verification Workflow
1. **Build in Phases (MVP First):** Complete Phase 1 (Laptop Webcam + Audio + Trackpad + psutil) -> Phase 2 (`pymdp` + Three.js) -> Phase 3 (Async HDC/SQLite + BI Dashboard + Tests) before adding Phase 4 optional extensions (Optional Phone WebRTC swap, ONNX SER, DMN replay).
2. **Schema-First Contracts:** Define matching Pydantic models (`backend/app/api/schemas.py`) and TypeScript types (`frontend/src/types/cognition.ts`) before wiring WebSockets.
3. **Mandatory Benchmarks & Tests:** Every PR/module must include `pytest` coverage verifying:
   - Finite bounds on F and G(pi).
   - POMDP tick latency < 12 ms.
   - Non-blocking behavior of the SQLite/HDC queue under load.
   - Graceful degradation when the laptop webcam or microphone is unavailable.