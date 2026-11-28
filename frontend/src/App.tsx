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
import type { SensorState, TelemetryState } from "./types/cognition";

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

export default function App() {
  const [telemetry, setTelemetry] = useState(initialTelemetry);
  const [activeView, setActiveView] = useState<"Overview" | "Sensors" | "Profile">("Overview");
  const [profileName, setProfileName] = useState("Default");
  const [profileId, setProfileId] = useState(1);
  const [curiosity, setCuriosity] = useState(0.5);
  const [stressThreshold, setStressThreshold] = useState(0.7);
  const [profileMessage, setProfileMessage] = useState("");
  const [trackpadError, setTrackpadError] = useState("");
  const socketRef = useRef<WebSocket | null>(null);
  const reconnectTimerRef = useRef<number | null>(null);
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
            <span>Phase 01 / Perception</span>
          </div>
        </div>

        <nav aria-label="Primary navigation">
          {(["Overview", "Sensors", "Profile"] as const).map((view) => (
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
                detail={telemetry.cpuTemperatureC === null
                  ? "Temperature unavailable"
                  : `${telemetry.cpuTemperatureC.toFixed(1)}°C`}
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

            <section className="content-grid">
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
