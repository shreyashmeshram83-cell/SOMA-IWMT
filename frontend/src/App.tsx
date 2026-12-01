import { useCallback, useEffect, useRef, useState } from "react";
import type { FormEvent, PointerEvent, ReactNode } from "react";
import {
  Activity,
  BatteryCharging,
  Camera,
  Cpu,
  Mic2,
  MousePointer2,
  Radio,
  SlidersHorizontal,
  WifiOff,
} from "lucide-react";
import ProceduralAudio from "./ProceduralAudio";
import ProceduralAvatar from "./ProceduralAvatar";
import type {
  CognitionState,
  MemoryHistoryState,
  SensorState,
  TelemetryState,
} from "./types/cognition";

const offlineSensor: SensorState = {
  name: "Sensor",
  detail: "Waiting for backend",
  status: "offline",
  rate: "Unavailable",
};

const initialTelemetry: TelemetryState = {
  connected: false,
  timestamp: "Waiting for backend",
  cpuPercent: 0,
  cpuTemperatureC: null,
  cpuThermalStressProxy: null,
  batteryPercent: null,
  batteryCharging: null,
  ramPercent: 0,
  audioRms: 0,
  audioSpectrum: Array(32).fill(0),
  audioRateHz: 0,
  microphone: { ...offlineSensor, name: "Laptop Microphone" },
  vision: {
    face_count: 0,
    hand_count: 0,
    face_center_x: null,
    face_center_y: null,
    motion_magnitude: 0,
    processing_rate: 0,
    mediapipe_available: false,
    detail: "Waiting for backend",
  },
  trackpadX: 0.5,
  trackpadY: 0.5,
  trackpadVelocity: 0,
  trackpadPressure: 0,
  cameras: [{ ...offlineSensor, name: "Laptop Webcam" }],
};

const apiBase = `${window.location.protocol}//${window.location.hostname}:8000`;

function MetricCard({
  icon,
  label,
  value,
  detail,
}: {
  icon: ReactNode;
  label: string;
  value: string;
  detail: string;
}) {
  return (
    <article className="metric-card">
      <div className="metric-icon">{icon}</div>
      <div>
        <p className="metric-label">{label}</p>
        <p className="metric-value">{value}</p>
        <p className="metric-detail">{detail}</p>
      </div>
    </article>
  );
}

function StatusDot({ status }: { status: SensorState["status"] }) {
  return <span className={`status-dot ${status}`} aria-label={status} />;
}

function MemoryTimeline({ history }: { history: MemoryHistoryState | null }) {
  const points = history?.points ?? [];
  const maximum = Math.max(
    1,
    ...points.flatMap((point) => [
      point.variational_free_energy,
      point.expected_free_energy,
    ]),
  );
  const line = (field: "variational_free_energy" | "expected_free_energy") =>
    points
      .map((point, index) => {
        const x = points.length < 2 ? 320 : 24 + (index / (points.length - 1)) * 592;
        const y = 188 - (point[field] / maximum) * 156;
        return `${x},${y}`;
      })
      .join(" ");

  return (
    <div className="memory-chart">
      {points.length === 0 ? (
        <p className="panel-caption">Waiting for the first history sample.</p>
      ) : (
        <svg viewBox="0 0 640 220" role="img" aria-label="Historical free energy and ignition events">
          {[0, 1, 2, 3].map((lineIndex) => {
            const y = 32 + lineIndex * 52;
            return <line key={lineIndex} x1="24" x2="616" y1={y} y2={y} className="chart-gridline" />;
          })}
          <polyline points={line("variational_free_energy")} className="chart-line chart-free-energy" />
          <polyline points={line("expected_free_energy")} className="chart-line chart-expected-energy" />
          {points.map((point, index) => {
            if (!point.ignition) return null;
            const x = points.length < 2 ? 320 : 24 + (index / (points.length - 1)) * 592;
            const y = 188 - (point.variational_free_energy / maximum) * 156;
            return <circle key={`${point.timestamp}-${index}`} cx={x} cy={y} r="4" className="chart-ignition" />;
          })}
        </svg>
      )}
      <div className="chart-legend">
        <span><i className="legend-f" /> Variational F</span>
        <span><i className="legend-g" /> Expected G</span>
        <span><i className="legend-ignition" /> Ignition</span>
      </div>
    </div>
  );
}

export default function App() {
  const [telemetry, setTelemetry] = useState(initialTelemetry);
  const [cognition, setCognition] = useState<CognitionState | null>(null);
  const [cognitionConnected, setCognitionConnected] = useState(false);
  const [cognitionError, setCognitionError] = useState("");
  const [activeView, setActiveView] = useState<"Overview" | "Sensors" | "Memory" | "Profile">("Overview");
  const [profileName, setProfileName] = useState("Default");
  const [profileId, setProfileId] = useState(1);
  const [curiosity, setCuriosity] = useState(0.5);
  const [stressThreshold, setStressThreshold] = useState(0.7);
  const [profileMessage, setProfileMessage] = useState("");
  const [trackpadError, setTrackpadError] = useState("");
  const [memoryHistory, setMemoryHistory] = useState<MemoryHistoryState | null>(null);
  const [memoryQuestion, setMemoryQuestion] = useState("Why did SOMA choose this policy?");
  const [memoryAnswer, setMemoryAnswer] = useState("");
  const [memoryError, setMemoryError] = useState("");
  const socketRef = useRef<WebSocket | null>(null);
  const reconnectTimerRef = useRef<number | null>(null);
  const cognitionSocketRef = useRef<WebSocket | null>(null);
  const cognitionReconnectRef = useRef<number | null>(null);
  const lastTrackpadSendRef = useRef(0);

  useEffect(() => {
    let active = true;
    let retryDelay = 500;

    const connect = () => {
      if (!active) return;
      const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
      const socket = new WebSocket(`${protocol}//${window.location.hostname}:8000/ws/telemetry`);
      socketRef.current = socket;

      socket.onopen = () => {
        retryDelay = 500;
        setTelemetry((current) => ({ ...current, connected: true }));
      };
      socket.onclose = () => {
        setTelemetry((current) => ({ ...current, connected: false }));
        if (active) {
          reconnectTimerRef.current = window.setTimeout(connect, retryDelay);
          retryDelay = Math.min(retryDelay * 2, 8000);
        }
      };
      socket.onerror = () => socket.close();
      socket.onmessage = (event) => {
        const payload = JSON.parse(event.data);
        if (payload.type === "error") {
          setTrackpadError(payload.detail);
          return;
        }
        setTelemetry({
          connected: true,
          timestamp: new Date().toLocaleTimeString([], {
            hour: "2-digit",
            minute: "2-digit",
            second: "2-digit",
          }),
          cpuPercent: payload.cpu_percent,
          cpuTemperatureC: payload.cpu_temperature_c,
          cpuThermalStressProxy: payload.cpu_thermal_stress_proxy,
          batteryPercent: payload.battery_percent,
          batteryCharging: payload.battery_charging,
          ramPercent: payload.ram_percent,
          audioRms: payload.audio_rms,
          audioSpectrum: payload.audio_spectrum,
          audioRateHz: payload.audio_rate_hz,
          microphone: payload.microphone,
          vision: payload.vision,
          trackpadX: payload.trackpad_x,
          trackpadY: payload.trackpad_y,
          trackpadVelocity: payload.trackpad_velocity,
          trackpadPressure: payload.trackpad_pressure,
          cameras: payload.cameras,
        });
      };
    };

    connect();
    return () => {
      active = false;
      if (reconnectTimerRef.current !== null) window.clearTimeout(reconnectTimerRef.current);
      socketRef.current?.close();
    };
  }, []);

  useEffect(() => {
    let active = true;
    let retryDelay = 500;

    const connect = () => {
      if (!active) return;
      const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
      const socket = new WebSocket(`${protocol}//${window.location.hostname}:8000/stream/cognition`);
      cognitionSocketRef.current = socket;

      socket.onopen = () => {
        retryDelay = 500;
        setCognitionConnected(true);
        setCognitionError("");
        socket.send(JSON.stringify({ type: "profile", profile_id: profileId }));
      };
      socket.onclose = () => {
        setCognitionConnected(false);
        if (active) {
          cognitionReconnectRef.current = window.setTimeout(connect, retryDelay);
          retryDelay = Math.min(retryDelay * 2, 8000);
        }
      };
      socket.onerror = () => socket.close();
      socket.onmessage = (event) => {
        const payload = JSON.parse(event.data);
        if (payload.type === "error") {
          setCognitionError(payload.detail);
          return;
        }
        setCognitionError("");
        setCognition(payload as CognitionState);
      };
    };

    connect();
    return () => {
      active = false;
      if (cognitionReconnectRef.current !== null) {
        window.clearTimeout(cognitionReconnectRef.current);
      }
      cognitionSocketRef.current?.close();
    };
  }, [profileId]);

  useEffect(() => {
    if (activeView !== "Memory") return;
    let active = true;
    const loadHistory = async () => {
      try {
        const response = await fetch(
          `${apiBase}/api/memory/history?profile_id=${profileId}&limit=180`,
        );
        if (!response.ok) throw new Error("Could not load episodic history");
        const result = await response.json() as MemoryHistoryState;
        if (active) {
          setMemoryHistory(result);
          setMemoryError(result.worker_error ?? "");
        }
      } catch (error) {
        if (active) {
          setMemoryError(error instanceof Error ? error.message : "Could not load episodic history");
        }
      }
    };
    void loadHistory();
    const timer = window.setInterval(() => void loadHistory(), 2000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [activeView, profileId]);

  const explainMemoryQuestion = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setMemoryError("");
    try {
      const params = new URLSearchParams({
        question: memoryQuestion,
        profile_id: String(profileId),
      });
      const response = await fetch(`${apiBase}/api/memory/explain?${params}`);
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail ?? "Could not explain the current state");
      setMemoryAnswer(result.answer);
    } catch (error) {
      setMemoryError(error instanceof Error ? error.message : "Could not explain the current state");
    }
  };

  const loadPriors = useCallback(async (id: number) => {
    const response = await fetch(`${apiBase}/api/priors?profile_id=${id}`);
    if (!response.ok) throw new Error("Could not load this profile's priors");
    const values = await response.json();
    setCuriosity(values.curiosity);
    setStressThreshold(values.stress_threshold);
  }, []);

  useEffect(() => {
    let active = true;
    fetch(`${apiBase}/auth/login`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: "Default" }),
    })
      .then(async (response) => {
        if (!response.ok) throw new Error("Could not open the default local profile");
        return response.json();
      })
      .then(async (profile) => {
        if (!active) return;
        setProfileName(profile.name);
        setProfileId(profile.profile_id);
        await loadPriors(profile.profile_id);
      })
      .catch((error: Error) => {
        if (active) setProfileMessage(error.message);
      });
    return () => {
      active = false;
    };
  }, [loadPriors]);

  const sendTrackpad = (event: PointerEvent<HTMLDivElement>) => {
    const socket = socketRef.current;
    if (!socket || socket.readyState !== WebSocket.OPEN) return;
    const now = performance.now();
    if (now - lastTrackpadSendRef.current < 20) return;
    lastTrackpadSendRef.current = now;

    const bounds = event.currentTarget.getBoundingClientRect();
    if (!bounds.width || !bounds.height) return;
    const x = Math.max(0, Math.min(1, (event.clientX - bounds.left) / bounds.width));
    const y = Math.max(0, Math.min(1, (event.clientY - bounds.top) / bounds.height));
    socket.send(JSON.stringify({ type: "trackpad", x, y, pressure: event.pressure }));
  };

  const openProfile = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setProfileMessage("");
    try {
      const response = await fetch(`${apiBase}/auth/login`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: profileName }),
      });
      const profile = await response.json();
      if (!response.ok) throw new Error(profile.detail ?? "Could not open profile");
      setProfileName(profile.name);
      setProfileId(profile.profile_id);
      await loadPriors(profile.profile_id);
      setProfileMessage(`Profile “${profile.name}” opened.`);
    } catch (error) {
      setProfileMessage(error instanceof Error ? error.message : "Could not open profile");
    }
  };

  const savePriors = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setProfileMessage("");
    try {
      const response = await fetch(`${apiBase}/api/priors?profile_id=${profileId}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ curiosity, stress_threshold: stressThreshold }),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail ?? "Could not save profile settings");
      if (cognitionSocketRef.current?.readyState === WebSocket.OPEN) {
        cognitionSocketRef.current.send(JSON.stringify({
          type: "profile",
          profile_id: profileId,
          refresh: true,
        }));
      }
      setProfileMessage("Profile settings saved locally.");
    } catch (error) {
      setProfileMessage(error instanceof Error ? error.message : "Could not save settings");
    }
  };

  const battery = telemetry.batteryPercent === null
    ? "Unavailable"
    : `${telemetry.batteryPercent.toFixed(0)}%`;
  const camera = telemetry.cameras[0];

  return (
    <main className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <span className="brand-mark">S</span>
          <div>
            <strong>SOMA-IWMT</strong>
            <span>Phase 03 / Memory</span>
          </div>
        </div>

        <nav aria-label="Primary navigation">
          {(["Overview", "Sensors", "Memory", "Profile"] as const).map((view) => (
            <button
              key={view}
              className={activeView === view ? "active" : ""}
              onClick={() => setActiveView(view)}
            >
              {view}
            </button>
          ))}
        </nav>

        <div className={`connection ${telemetry.connected ? "online" : "offline"}`}>
          {telemetry.connected ? <Radio size={16} /> : <WifiOff size={16} />}
          <div>
            <span>{telemetry.connected ? "Backend linked" : "Reconnecting"}</span>
            <small>{telemetry.timestamp}</small>
          </div>
        </div>
      </aside>

      <section className="workspace">
        <header className="topbar">
          <div>
            <p className="eyebrow">LOCAL COGNITIVE SYSTEM</p>
            <h1>{activeView}</h1>
          </div>
          <span className="session-id">PROFILE / {profileName.toUpperCase()}</span>
        </header>

        {activeView === "Overview" && (
          <>
            <section className="metric-grid" aria-label="System metrics">
              <MetricCard
                icon={<Cpu size={20} />}
                label="Processor"
                value={`${telemetry.cpuPercent.toFixed(1)}%`}
                detail={telemetry.cpuTemperatureC !== null
                  ? `${telemetry.cpuTemperatureC.toFixed(1)}°C`
                  : telemetry.cpuThermalStressProxy !== null
                    ? `Est. thermal stress ${Math.round(telemetry.cpuThermalStressProxy * 100)}% (CPU proxy)`
                    : "Thermal reading unavailable"}
              />
              <MetricCard
                icon={<BatteryCharging size={20} />}
                label="Battery"
                value={battery}
                detail={telemetry.batteryCharging === null
                  ? "Power state unavailable"
                  : telemetry.batteryCharging ? "Charging" : "Discharging"}
              />
              <MetricCard
                icon={<Activity size={20} />}
                label="Memory"
                value={`${telemetry.ramPercent.toFixed(1)}%`}
                detail="System RAM"
              />
              <MetricCard
                icon={<Mic2 size={20} />}
                label="Microphone"
                value={telemetry.microphone.status === "ready" ? telemetry.audioRms.toFixed(3) : "—"}
                detail={telemetry.microphone.detail}
              />
            </section>

            <section className="overview-grid" aria-label="Sensor inputs and cognition">
              <article className="panel camera-panel">
                <div className="panel-heading">
                  <div>
                    <p className="eyebrow">VISION INPUT</p>
                    <h2>Primary eye</h2>
                  </div>
                  <div className="sensor-badge">
                    <StatusDot status={camera?.status ?? "offline"} />
                    <span>{camera?.status ?? "offline"}</span>
                  </div>
                </div>
                <div className="vision-frame">
                  {camera?.status !== "offline" ? (
                    <img src={`${apiBase}/api/camera/stream`} alt="Laptop webcam preview" />
                  ) : (
                    <>
                      <div className="frame-grid" />
                      <span>{camera?.detail ?? "Waiting for laptop camera"}</span>
                    </>
                  )}
                  {telemetry.vision.face_count > 0 && (
                    <span className="vision-label">
                      {telemetry.vision.face_count} face{telemetry.vision.face_count === 1 ? "" : "s"} ·{" "}
                      {telemetry.vision.hand_count} hands
                    </span>
                  )}
                </div>
                <div className="vision-footer">
                  <span>{telemetry.vision.detail}</span>
                  <span>{telemetry.vision.processing_rate.toFixed(1)} FPS</span>
                </div>
              </article>

              <article className="panel avatar-panel">
                <div className="panel-heading">
                  <div>
                    <p className="eyebrow">PROCEDURAL EMBODIMENT</p>
                    <h2>Active inference</h2>
                  </div>
                  <div className="sensor-badge">
                    <StatusDot status={cognitionConnected ? "ready" : "offline"} />
                    <span>
                      {cognitionConnected
                        ? `${cognition?.tick_hz ?? 10} Hz stream`
                        : "reconnecting"}
                    </span>
                  </div>
                </div>
                {cognition ? (
                  <ProceduralAvatar
                    cognition={cognition}
                  />
                ) : (
                  <div className="avatar-placeholder">
                    {cognitionError || "Waiting for cognitive state"}
                  </div>
                )}
                <div className="avatar-footer">
                  <span>{cognition?.action.replaceAll("_", " ") ?? "No selected action"}</span>
                  <ProceduralAudio action={cognition?.action ?? null} />
                </div>
              </article>

              <article className="panel spectrum-panel">
                <div className="panel-heading">
                  <div>
                    <p className="eyebrow">AUDIO INPUT</p>
                    <h2>Frequency bands</h2>
                  </div>
                  <div className="sensor-badge">
                    <StatusDot status={telemetry.microphone.status} />
                    <span>{telemetry.microphone.rate}</span>
                  </div>
                </div>
                <div className="spectrum" aria-label="Microphone frequency spectrum">
                  {telemetry.audioSpectrum.map((value, index) => (
                    <span key={index} style={{ height: `${Math.max(3, value * 100)}%` }} />
                  ))}
                </div>
                <p className="panel-caption">{telemetry.microphone.detail}</p>
              </article>

              <article className="panel cognition-panel">
                <div className="panel-heading">
                  <div>
                    <p className="eyebrow">BELIEF & POLICY STATE</p>
                    <h2>Attention schema</h2>
                  </div>
                  <span className="status-chip">
                    {cognition?.attention_schema.focus_target.replaceAll("_", " ") ?? "waiting"}
                  </span>
                </div>
                <div className="free-energy-grid">
                  <div><span>Surprisal</span><strong>{cognition?.surprisal.toFixed(3) ?? "—"}</strong></div>
                  <div><span>Variational FE · F</span><strong>{cognition?.variational_free_energy.toFixed(3) ?? "—"}</strong></div>
                  <div><span>Expected FE · G</span><strong>{cognition?.expected_free_energy.toFixed(3) ?? "—"}</strong></div>
                </div>
                {cognition ? (
                  <>
                    <div className="belief-list">
                      {Object.entries(cognition.beliefs).map(([factor, values]) => (
                        <div className="belief-row" key={factor}>
                          <span>{factor.replaceAll("_", " ")}</span>
                          <div>
                            {values.map((value, index) => (
                              <span
                                className="belief-bar"
                                key={index}
                                title={`${value.toFixed(3)}`}
                                style={{ height: `${Math.max(4, value * 100)}%` }}
                              />
                            ))}
                          </div>
                          <strong>{Math.max(...values).toFixed(2)}</strong>
                        </div>
                      ))}
                    </div>
                    <p className="attention-detail">
                      {cognition.attention_schema.cause_of_focus.replaceAll("_", " ")} ·{" "}
                      {cognition.attention_schema.user_state.inferred_intent.replaceAll("_", " ")}
                      {" · "}{cognition.compute_ms.toFixed(2)} ms / tick
                    </p>
                  </>
                ) : (
                  <p className="attention-detail">{cognitionError || "Beliefs are not yet available."}</p>
                )}
              </article>

              <article className="panel trackpad-panel">
                <div className="panel-heading">
                  <div>
                    <p className="eyebrow">TACTILE INPUT</p>
                    <h2>Trackpad surface</h2>
                  </div>
                  <MousePointer2 size={18} />
                </div>
                <div
                  className="trackpad-field"
                  onPointerMove={sendTrackpad}
                  onPointerDown={(event) => {
                    event.currentTarget.setPointerCapture(event.pointerId);
                    sendTrackpad(event);
                  }}
                  onPointerUp={sendTrackpad}
                >
                  <div
                    className="pointer"
                    style={{
                      left: `${telemetry.trackpadX * 100}%`,
                      top: `${telemetry.trackpadY * 100}%`,
                    }}
                  />
                  <span>X {telemetry.trackpadX.toFixed(3)}</span>
                  <span>Y {telemetry.trackpadY.toFixed(3)}</span>
                  <span>Velocity {telemetry.trackpadVelocity.toFixed(3)}</span>
                  <span>Pressure {telemetry.trackpadPressure.toFixed(2)}</span>
                </div>
                {trackpadError && <p className="panel-caption error">{trackpadError}</p>}
              </article>
            </section>

          </>
        )}

        {activeView === "Sensors" && (
          <section className="panel sensor-list">
            <div className="panel-heading">
              <div>
                <p className="eyebrow">INPUT HEALTH</p>
                <h2>Sensor status</h2>
              </div>
              <Camera size={18} />
            </div>
            {[camera, telemetry.microphone, {
              name: "Trackpad",
              detail: "Browser pointer events",
              status: telemetry.connected ? "ready" as const : "offline" as const,
              rate: "Up to 50 Hz",
            }].map((sensor) => (
              <div className="sensor-row" key={sensor?.name}>
                <StatusDot status={sensor?.status ?? "offline"} />
                <div>
                  <strong>{sensor?.name}</strong>
                  <span>{sensor?.detail}</span>
                </div>
                <span className="sensor-rate">{sensor?.rate}</span>
              </div>
            ))}
            <div className="vision-summary">
              <p className="eyebrow">VISION WORKER</p>
              <span>{telemetry.vision.detail}</span>
              <span>
                {telemetry.vision.face_count} faces · {telemetry.vision.hand_count} hands ·{" "}
                {telemetry.vision.processing_rate.toFixed(1)} processed FPS
              </span>
            </div>
          </section>
        )}

        {activeView === "Memory" && (
          <section className="memory-view">
            <article className="panel memory-panel">
              <div className="panel-heading">
                <div>
                  <p className="eyebrow">EPISODIC MEMORY</p>
                  <h2>Ignition timeline</h2>
                </div>
                <span className="status-chip">
                  {memoryHistory?.points.length ?? 0} samples
                </span>
              </div>
              <MemoryTimeline history={memoryHistory} />
              <div className="memory-stats">
                <div><span>Aversive traces</span><strong>{memoryHistory?.aversive_episode_count ?? "—"}</strong></div>
                <div><span>Recall similarity</span><strong>{memoryHistory?.last_recall_similarity.toFixed(3) ?? "—"}</strong></div>
                <div><span>Lookup time</span><strong>{memoryHistory?.last_lookup_ms.toFixed(3) ?? "—"} ms</strong></div>
                <div><span>Dropped samples</span><strong>{memoryHistory?.dropped_samples ?? "—"}</strong></div>
              </div>
              <p className="memory-note">
                Ignition is recorded when F crosses above 2.5; only episodes above that threshold receive negative valence.
              </p>
            </article>
            <article className="panel reporter-panel">
              <div className="panel-heading">
                <div>
                  <p className="eyebrow">DETERMINISTIC REPORTER</p>
                  <h2>Ask about current state</h2>
                </div>
              </div>
              <form className="reporter-form" onSubmit={explainMemoryQuestion}>
                <label htmlFor="memory-question">Question</label>
                <div className="reporter-input">
                  <input
                    id="memory-question"
                    value={memoryQuestion}
                    maxLength={240}
                    onChange={(event) => setMemoryQuestion(event.target.value)}
                  />
                  <button type="submit">Explain</button>
                </div>
              </form>
              <p className="reporter-answer">
                {memoryAnswer || "Answers use current focus, policy scores, free-energy values, and stored aversive traces. No language model is used."}
              </p>
              {memoryError && <p className="panel-caption error">{memoryError}</p>}
            </article>
          </section>
        )}

        {activeView === "Profile" && (
          <section className="panel profile-panel">
            <div className="panel-heading">
              <div>
                <p className="eyebrow">LOCAL PROFILE</p>
                <h2>Profile & priors</h2>
              </div>
              <SlidersHorizontal size={18} />
            </div>
            <p className="profile-note">Profiles are stored locally in SQLite. This is profile selection, not password-protected authentication.</p>
            <form className="profile-form" onSubmit={openProfile}>
              <label htmlFor="profile-name">Profile name</label>
              <div className="profile-open">
                <input
                  id="profile-name"
                  value={profileName}
                  maxLength={80}
                  onChange={(event) => setProfileName(event.target.value)}
                />
                <button type="submit">Open or create</button>
              </div>
            </form>
            <form className="profile-form" onSubmit={savePriors}>
              <label htmlFor="curiosity">Curiosity sensitivity <span>{curiosity.toFixed(2)}</span></label>
              <input
                id="curiosity"
                type="range"
                min="0"
                max="1"
                step="0.01"
                value={curiosity}
                onChange={(event) => setCuriosity(Number(event.target.value))}
              />
              <label htmlFor="stress">Stress threshold <span>{stressThreshold.toFixed(2)}</span></label>
              <input
                id="stress"
                type="range"
                min="0"
                max="1"
                step="0.01"
                value={stressThreshold}
                onChange={(event) => setStressThreshold(Number(event.target.value))}
              />
              <button type="submit">Save settings</button>
            </form>
            {profileMessage && <p className="panel-caption">{profileMessage}</p>}
          </section>
        )}
      </section>
    </main>
  );
}
