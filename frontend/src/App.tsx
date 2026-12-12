import { useCallback, useEffect, useRef, useState } from "react";
import type { FormEvent, PointerEvent, ReactNode } from "react";
import {
  Activity,
  BatteryCharging,
  Camera,
  Cpu,
  Globe2,
  MessageCircle,
  Mic2,
  MousePointer2,
  Radio,
  Send,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  WifiOff,
} from "lucide-react";
import ProceduralAudio from "./ProceduralAudio";
import ProceduralAvatar from "./ProceduralAvatar";
import type {
  CognitionState,
  MemoryEpisode,
  MemoryHistoryState,
  DreamSynthesis,
  KnowledgeMemory,
  ProactiveQuestionEvent,
  SensorState,
  TelemetryState,
  ThoughtLogState,
  VoiceAudioChunk,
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

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  timestamp: string;
  evidence?: string[];
  sourceUrl?: string;
  intent?: string | null;
  narsStatement?: string | null;
  knowledgeTitle?: string | null;
}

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
  const allValues = points.flatMap((point) => [
    point.variational_free_energy,
    point.expected_free_energy,
  ]);
  const minimum = Math.min(0, ...allValues);
  const maximum = Math.max(1, ...allValues);
  const span = Math.max(1e-6, maximum - minimum);
  const toY = (value: number) => 188 - ((value - minimum) / span) * 156;
  const line = (field: "variational_free_energy" | "expected_free_energy") =>
    points
      .map((point, index) => {
        const x = points.length < 2 ? 320 : 24 + (index / (points.length - 1)) * 592;
        const y = toY(point[field]);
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
            const y = toY(point.variational_free_energy);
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
  const [activeView, setActiveView] = useState<"Overview" | "Chat" | "Sensors" | "Memory" | "Profile">("Overview");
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
  const [thoughtLog, setThoughtLog] = useState<ThoughtLogState | null>(null);
  const [memoryEpisodes, setMemoryEpisodes] = useState<MemoryEpisode[]>([]);
  const [dreamSyntheses, setDreamSyntheses] = useState<DreamSynthesis[]>([]);
  const [knowledgeMemories, setKnowledgeMemories] = useState<KnowledgeMemory[]>([]);
  const [correctionText, setCorrectionText] = useState("");
  const [sourceObjectLabel, setSourceObjectLabel] = useState("");
  const [correctedObjectLabel, setCorrectedObjectLabel] = useState("");
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([]);
  const [chatDraft, setChatDraft] = useState("");
  const [chatPending, setChatPending] = useState(false);
  const [chatError, setChatError] = useState("");
  const [voiceEnabled, setVoiceEnabled] = useState(false);
  const [voiceEmotion, setVoiceEmotion] = useState<string | null>(null);
  const voiceChunkHandlerRef = useRef<((chunk: VoiceAudioChunk) => void) | null>(null);
  const speechAmplitudeRef = useRef(0);
  const chatEndRef = useRef<HTMLDivElement | null>(null);
  const socketRef = useRef<WebSocket | null>(null);
  const reconnectTimerRef = useRef<number | null>(null);
  const cognitionSocketRef = useRef<WebSocket | null>(null);
  const cognitionReconnectRef = useRef<number | null>(null);
  const lastTrackpadSendRef = useRef(0);
  const markSelfOutput = useCallback((channel: "audio" | "avatar_motion", durationMs: number) => {
    const socket = socketRef.current;
    if (socket?.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({
        type: "self_output",
        channel,
        duration_ms: durationMs,
      }));
    }
  }, []);

  useEffect(() => {
    setChatMessages([]);
    setChatError("");
    setChatDraft("");
  }, [profileId]);

  useEffect(() => {
    if (activeView === "Chat") {
      chatEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
    }
  }, [activeView, chatMessages, chatPending]);

  useEffect(() => {
    const action = cognition?.action;
    if (action && action !== "hold_idle") {
      markSelfOutput("avatar_motion", 450);
    }
  }, [cognition?.action, markSelfOutput]);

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
        if (payload.type === "VOICE_AUDIO") {
          voiceChunkHandlerRef.current?.(payload as VoiceAudioChunk);
          return;
        }
        if (payload.type === "PROACTIVE_QUESTION") {
          const proactive = payload as ProactiveQuestionEvent;
          setVoiceEmotion(proactive.emotion);
          setChatMessages((current) => [
            ...current,
            {
              id: `${Date.now()}-proactive`,
              role: "assistant",
              content: proactive.question,
              timestamp: proactive.timestamp,
              intent: `CURIOSITY · ${proactive.reason.toUpperCase()}`,
              knowledgeTitle: proactive.topic ?? undefined,
              evidence: [
                `Spontaneous curiosity trigger: ${proactive.reason}`,
              ],
            },
          ]);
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

  useEffect(() => {
    if (activeView !== "Memory") return;
    let active = true;
    const loadKnowledge = async () => {
      try {
        const response = await fetch(
          `${apiBase}/api/memory/knowledge?profile_id=${profileId}&limit=20`,
        );
        if (!response.ok) throw new Error("Could not load Wikipedia memory");
        const result = await response.json() as { memories: KnowledgeMemory[] };
        if (active) setKnowledgeMemories(result.memories);
      } catch (error) {
        if (active) {
          setMemoryError(error instanceof Error ? error.message : "Could not load Wikipedia memory");
        }
      }
    };
    void loadKnowledge();
    const timer = window.setInterval(() => void loadKnowledge(), 5000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [activeView, profileId]);

  useEffect(() => {
    if (activeView !== "Memory") return;
    let active = true;
    const loadDreams = async () => {
      try {
        const response = await fetch(
          `${apiBase}/api/memory/dreams?profile_id=${profileId}&limit=20`,
        );
        if (!response.ok) throw new Error("Could not load dream consolidation log");
        const result = await response.json() as { syntheses: DreamSynthesis[] };
        if (active) setDreamSyntheses(result.syntheses);
      } catch (error) {
        if (active) {
          setMemoryError(error instanceof Error ? error.message : "Could not load dream consolidation log");
        }
      }
    };
    void loadDreams();
    const timer = window.setInterval(() => void loadDreams(), 5000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [activeView, profileId]);

  useEffect(() => {
    let active = true;
    const loadThoughts = async () => {
      try {
        const response = await fetch(`${apiBase}/api/thoughts?profile_id=${profileId}&limit=20`);
        if (!response.ok) throw new Error("Could not load thought log");
        const result = await response.json() as ThoughtLogState;
        if (active) setThoughtLog(result);
      } catch {
        if (active) setThoughtLog({ profile_id: profileId, thoughts: [] });
      }
    };
    void loadThoughts();
    const timer = window.setInterval(() => void loadThoughts(), 2000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [profileId]);

  useEffect(() => {
    if (activeView !== "Memory") return;
    let active = true;
    const loadEpisodes = async () => {
      try {
        const response = await fetch(`${apiBase}/api/memory/episodes?profile_id=${profileId}&limit=20`);
        if (!response.ok) throw new Error("Could not load episodic memory");
        const result = await response.json() as { episodes: MemoryEpisode[] };
        if (active) setMemoryEpisodes(result.episodes);
      } catch (error) {
        if (active) setMemoryError(error instanceof Error ? error.message : "Could not load episodic memory");
      }
    };
    void loadEpisodes();
    const timer = window.setInterval(() => void loadEpisodes(), 3000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [activeView, profileId]);

  useEffect(() => {
    const socket = cognitionSocketRef.current;
    if (socket?.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ type: "voice_pref", enabled: voiceEnabled }));
    }
  }, [voiceEnabled, cognitionConnected]);

  const explainMemoryQuestion = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setMemoryError("");
    try {
      const params = new URLSearchParams({
        question: memoryQuestion,
        profile_id: String(profileId),
        speak: String(voiceEnabled),
      });
      const response = await fetch(`${apiBase}/api/memory/explain?${params}`);
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail ?? "Could not explain the current state");
      setMemoryAnswer(result.answer);
      if (result.emotion) setVoiceEmotion(result.emotion);
    } catch (error) {
      setMemoryError(error instanceof Error ? error.message : "Could not explain the current state");
    }
  };

  const askChatQuestion = async (question: string, mode: "soma" | "wikipedia" = "soma") => {
    const trimmedQuestion = question.trim();
    if (!trimmedQuestion || chatPending) return;

    const timestamp = new Date().toISOString();
    const userMessage: ChatMessage = {
      id: `${Date.now()}-user`,
      role: "user",
      content: trimmedQuestion,
      timestamp,
    };
    setChatMessages((current) => [...current, userMessage]);
    setChatDraft("");
    setChatError("");
    setChatPending(true);
    try {
      const params = mode === "wikipedia"
        ? new URLSearchParams({
            query: trimmedQuestion,
            profile_id: String(profileId),
          })
        : new URLSearchParams({
            question: trimmedQuestion,
            profile_id: String(profileId),
            speak: String(voiceEnabled),
          });
      const endpoint = mode === "wikipedia"
        ? `${apiBase}/api/knowledge/search?${params}`
        : `${apiBase}/api/memory/explain?${params}`;
      const response = await fetch(endpoint);
      const result = await response.json();
      if (!response.ok) {
        throw new Error(result.detail ?? (mode === "wikipedia"
          ? "Wikipedia search failed"
          : "SOMA could not answer this question"));
      }
      setChatMessages((current) => [
        ...current,
        {
          id: `${Date.now()}-assistant`,
          role: "assistant",
          content: mode === "wikipedia"
            ? `${result.title}\n\n${result.summary}`
            : result.answer,
          timestamp: new Date().toISOString(),
          evidence: mode === "wikipedia"
            ? ["External Wikipedia summary; only the topic entered above was sent to Wikipedia."]
            : result.evidence,
          sourceUrl: mode === "wikipedia" ? result.url : undefined,
          intent: mode === "soma" ? result.intent : undefined,
          narsStatement: mode === "soma" ? result.nars_statement : undefined,
          knowledgeTitle: mode === "soma" ? result.knowledge_title : undefined,
        },
      ]);
    } catch (error) {
      setChatError(error instanceof Error ? error.message : "SOMA could not answer this question");
    } finally {
      setChatPending(false);
    }
  };

  const submitChatQuestion = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    void askChatQuestion(chatDraft);
  };

  const searchChatWikipedia = () => {
    void askChatQuestion(chatDraft, "wikipedia");
  };

  const submitLearningCorrection = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setMemoryError("");
    try {
      const response = await fetch(`${apiBase}/api/learning/correction`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          profile_id: profileId,
          question: memoryQuestion,
          answer: memoryAnswer || "No previous answer was available.",
          correction: correctionText,
          source_label: sourceObjectLabel || null,
          corrected_label: correctedObjectLabel || null,
        }),
      });
      const result = await response.json();
      if (!response.ok) {
        const detail = typeof result.detail === "string"
          ? result.detail
          : "The correction fields are incomplete";
        throw new Error(detail);
      }
      setMemoryAnswer(correctionText);
      setMemoryError("");
      setCorrectionText("");
    } catch (error) {
      setMemoryError(error instanceof Error ? error.message : "Could not store correction");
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
            <span>Phase 06 / Causal NLG</span>
          </div>
        </div>

        <nav aria-label="Primary navigation">
          {(["Overview", "Chat", "Sensors", "Memory", "Profile"] as const).map((view) => (
            <button
              key={view}
              className={activeView === view ? "active" : ""}
              onClick={() => setActiveView(view)}
            >
              {view === "Chat" && <MessageCircle size={15} aria-hidden="true" />}
              {view}
            </button>
          ))}
        </nav>

        <div className="sidebar-audio">
          <ProceduralAudio
            action={cognition?.action ?? null}
            onSelfOutput={markSelfOutput}
            enabled={voiceEnabled}
            onEnableChange={setVoiceEnabled}
            onRegisterVoiceHandler={(handler) => {
              voiceChunkHandlerRef.current = handler;
            }}
            speechAmplitudeRef={speechAmplitudeRef}
            onVoiceEmotion={setVoiceEmotion}
          />
        </div>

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
                {telemetry.vision.world_state && (
                  <div className="world-state-footer">
                    <span>{telemetry.vision.world_state.head_direction}</span>
                    <span>{telemetry.vision.world_state.mouth_corner_state} mouth</span>
                    <span>{telemetry.vision.world_state.hand_gesture}</span>
                    <span>{telemetry.vision.world_state.lighting}</span>
                    <span>{telemetry.vision.world_state.object_detail}</span>
                  </div>
                )}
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
                    speechAmplitudeRef={speechAmplitudeRef}
                    voiceEmotion={voiceEmotion}
                  />
                ) : (
                  <div className="avatar-placeholder">
                    {cognitionError || "Waiting for cognitive state"}
                  </div>
                )}
                <div className="avatar-footer">
                  <span>{cognition?.action.replaceAll("_", " ") ?? "No selected action"}</span>
                  <span className="status-chip">
                    {voiceEmotion ? `Mood: ${voiceEmotion}` : voiceEnabled ? "Voice ready" : "Voice muted"}
                  </span>
                </div>
                {cognition?.thought_event && (
                  <div className="thought-event">
                    <span>{cognition.thought_event.trigger.replaceAll("_", " ")}</span>
                    <p>{cognition.thought_event.text}</p>
                  </div>
                )}
              </article>

              <article className="panel overview-reporter-panel">
                <div className="panel-heading">
                  <div>
                    <p className="eyebrow">DETERMINISTIC REPORTER</p>
                    <h2>Ask about current state</h2>
                  </div>
                </div>
                <form className="reporter-form" onSubmit={explainMemoryQuestion}>
                  <label htmlFor="overview-memory-question">Question</label>
                  <div className="reporter-input">
                    <input
                      id="overview-memory-question"
                      value={memoryQuestion}
                      maxLength={240}
                      onChange={(event) => setMemoryQuestion(event.target.value)}
                    />
                    <button type="submit">Explain</button>
                  </div>
                </form>
                <p className="reporter-answer">
                  {memoryAnswer || "Ask about the scene, expression, current state, memory, or policy."}
                </p>
                {memoryError && <p className="panel-caption error">{memoryError}</p>}
              </article>

              <article className="panel thought-log-panel">
                <div className="panel-heading">
                  <div>
                    <p className="eyebrow">EVIDENCE-BASED DECISION TRACE</p>
                    <h2>Latest 20 notes</h2>
                  </div>
                  <span className="status-chip">
                    {thoughtLog?.thoughts.length ?? 0} stored
                  </span>
                </div>
                <div className="thought-log-list">
                  {[...(thoughtLog?.thoughts ?? [])].reverse().slice(0, 20).map((thought) => (
                    <div className="thought-log-row" key={thought.id}>
                      <span className="thought-trigger">
                        {thought.trigger === "free_energy"
                          ? "Prediction mismatch"
                          : thought.trigger === "recall"
                            ? "Memory match"
                            : thought.trigger === "dream"
                              ? "Dream mode"
                              : thought.trigger === "dream_synthesis"
                                ? "Dream synthesis"
                                : thought.trigger === "dream_wake"
                                  ? "Dream wake"
                                  : thought.trigger === "knowledge"
                                    ? "Knowledge recall"
                                    : "Engagement shift"}
                      </span>
                      <p>{thought.text}</p>
                      <time>{new Date(thought.timestamp).toLocaleTimeString([], {
                        hour: "2-digit",
                        minute: "2-digit",
                        second: "2-digit",
                      })}</time>
                    </div>
                  ))}
                  {(!thoughtLog || thoughtLog.thoughts.length === 0) && (
                    <p className="panel-caption">Waiting for the next cognition thought event.</p>
                  )}
                </div>
                <p className="thought-log-disclaimer">
                  Short summaries of measured model signals and policy scores—not subjective thoughts or hidden chain-of-thought.
                </p>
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

        {activeView === "Chat" && (
          <div className="chat-workspace">
          <aside className="chat-avatar-panel panel" aria-label="SOMA model avatar">
            <div className="chat-avatar-heading">
              <p className="eyebrow">EMBODIED AGENT</p>
              <h2>SOMA</h2>
            </div>
            <div className="chat-avatar-stage">
              {cognition
                ? (
                  <ProceduralAvatar
                    cognition={cognition}
                    speechAmplitudeRef={speechAmplitudeRef}
                    voiceEmotion={voiceEmotion}
                  />
                )
                : <p className="panel-caption">Waiting for the live avatar state.</p>}
            </div>
            <div className="chat-vision-stage">
              <div className="vision-frame chat-vision-frame">
                {camera?.status !== "offline" ? (
                  <img src={`${apiBase}/api/camera/stream`} alt="Live camera vision" />
                ) : (
                  <>
                    <div className="frame-grid" />
                    <span>{camera?.detail ?? "Waiting for laptop camera"}</span>
                  </>
                )}
                {(telemetry.vision.face_count > 0 || telemetry.vision.hand_count > 0) && (
                  <span className="vision-label">
                    {telemetry.vision.face_count} face · {telemetry.vision.hand_count} hands
                  </span>
                )}
              </div>
              {cognition?.world_state && (
                <p className="chat-vision-caption">
                  {cognition.world_state.object_detail}
                </p>
              )}
            </div>
            <div className="chat-avatar-status">
              <span>Current policy</span>
              <strong>{cognition?.action.replaceAll("_", " ") ?? "Connecting…"}</strong>
              <span>Attention</span>
              <strong>{cognition?.attention_schema.focus_target.replaceAll("_", " ") ?? "waiting"}</strong>
            </div>
          </aside>
          <section className="chat-page panel" aria-label="Ask SOMA">
            <header className="chat-page-header">
              <div>
                <p className="eyebrow">LIVE STATE CONVERSATION</p>
                <h2>Ask SOMA</h2>
                <p className="chat-subtitle">
                  Questions are answered from current sensor, cognition, and memory data.
                </p>
              </div>
              <div className="chat-header-actions">
                <span className="status-chip">ZERO-LLM · DETERMINISTIC</span>
                {chatMessages.length > 0 && (
                  <button
                    className="chat-clear-button"
                    type="button"
                    onClick={() => {
                      setChatMessages([]);
                      setChatError("");
                    }}
                  >
                    <Trash2 size={14} />
                    Clear chat
                  </button>
                )}
              </div>
            </header>

            <div className="chat-transcript" aria-live="polite">
              {chatMessages.length === 0 && (
                <div className="chat-welcome">
                  <span className="chat-welcome-icon"><Sparkles size={22} /></span>
                  <h3>What would you like to understand?</h3>
                  <p>
                    Ask about what the camera detects, SOMA’s current policy, system state,
                    or stored memories.
                  </p>
                  <div className="chat-suggestions">
                    {[
                      "Why did SOMA choose this action?",
                      "What objects can you see?",
                      "What is in my hand?",
                      "What memories are being recalled?",
                    ].map((suggestion) => (
                      <button
                        key={suggestion}
                        type="button"
                        disabled={chatPending}
                        onClick={() => void askChatQuestion(suggestion)}
                      >
                        {suggestion}
                      </button>
                    ))}
                  </div>
                </div>
              )}
              {chatMessages.map((message) => (
                <article className={`chat-message ${message.role}`} key={message.id}>
                  <span className="chat-message-avatar" aria-hidden="true">
                    {message.role === "assistant" ? "S" : "Y"}
                  </span>
                  <div className="chat-message-body">
                    <div className="chat-message-meta">
                      <strong>{message.role === "assistant" ? "SOMA" : "You"}</strong>
                      <time dateTime={message.timestamp}>
                        {new Date(message.timestamp).toLocaleTimeString([], {
                          hour: "2-digit",
                          minute: "2-digit",
                        })}
                      </time>
                    </div>
                    <p>{message.content}</p>
                    {(message.intent || message.narsStatement || message.knowledgeTitle) && (
                      <div className="world-state-footer">
                        {message.intent && <span>{message.intent}</span>}
                        {message.narsStatement && <span>{message.narsStatement}</span>}
                        {message.knowledgeTitle && <span>Wiki: {message.knowledgeTitle}</span>}
                      </div>
                    )}
                    {message.sourceUrl && (
                      <a
                        className="chat-source-link"
                        href={message.sourceUrl}
                        target="_blank"
                        rel="noreferrer"
                      >
                        Open Wikipedia article
                      </a>
                    )}
                    {message.evidence && message.evidence.length > 0 && (
                      <details className="chat-evidence">
                        <summary>{message.sourceUrl ? "Source details" : "Evidence used"}</summary>
                        <ul>
                          {message.evidence.map((item) => <li key={item}>{item}</li>)}
                        </ul>
                      </details>
                    )}
                  </div>
                </article>
              ))}
              {chatPending && (
                <div className="chat-pending" role="status">
                  <span className="chat-typing-dots"><i /><i /><i /></span>
                  Checking current system evidence…
                </div>
              )}
              <div ref={chatEndRef} />
            </div>

            {chatError && <p className="chat-error" role="alert">{chatError}</p>}

            <form className="chat-composer" onSubmit={submitChatQuestion}>
              <label className="visually-hidden" htmlFor="chat-question">
                Ask SOMA a question
              </label>
              <textarea
                id="chat-question"
                value={chatDraft}
                maxLength={240}
                rows={2}
                placeholder="Ask about the current scene, action, state, or memory…"
                onChange={(event) => setChatDraft(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !event.shiftKey) {
                    event.preventDefault();
                    void askChatQuestion(chatDraft);
                  }
                }}
              />
              <div className="chat-composer-actions">
                <button
                  type="button"
                  className="chat-wikipedia-button"
                  disabled={chatPending || chatDraft.trim().length < 2}
                  onClick={searchChatWikipedia}
                  title="Search Wikipedia with the topic entered above"
                >
                  <Globe2 size={15} />
                  Wikipedia
                </button>
                <button
                  type="submit"
                  disabled={!chatDraft.trim() || chatPending}
                  aria-label="Send question"
                >
                  <Send size={17} />
                </button>
              </div>
            </form>
            <p className="chat-footnote">
              SOMA answers use local evidence, not an LLM. Wikipedia sends only the entered topic; sensor, image, audio, and profile data are not shared.
            </p>
          </section>
          </div>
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
            <article className="panel episode-log-panel">
              <div className="panel-heading">
                <div>
                  <p className="eyebrow">EPISODE MEMORY LOG</p>
                  <h2>Recent learned snapshots</h2>
                </div>
                <span className="status-chip">{memoryEpisodes.length} entries</span>
              </div>
              <div className="episode-log-list">
                {memoryEpisodes.map((episode) => (
                  <div className="episode-log-row" key={episode.id}>
                    <time>{new Date(episode.timestamp).toLocaleString()}</time>
                    <span>F {episode.free_energy.toFixed(3)}</span>
                    <span>Valence {episode.valence.toFixed(2)}</span>
                    <p>{JSON.stringify(episode.snapshot)}</p>
                  </div>
                ))}
                {memoryEpisodes.length === 0 && (
                  <p className="panel-caption">No episodic snapshots stored yet.</p>
                )}
              </div>
            </article>
            <article className="panel dream-log-panel">
              <div className="panel-heading">
                <div>
                  <p className="eyebrow">OFFLINE MEMORY CONSOLIDATION</p>
                  <h2>Dream synthesis log</h2>
                </div>
                <span className="status-chip">{dreamSyntheses.length} entries</span>
              </div>
              <div className="dream-log-list">
                {dreamSyntheses.map((dream) => (
                  <div className="dream-log-row" key={dream.id}>
                    <time>{new Date(dream.timestamp).toLocaleString()}</time>
                    <span>{dream.replay_count} replayed</span>
                    <p>{dream.summary}</p>
                    <small>
                      Mean F {dream.average_free_energy.toFixed(2)} · alternative-policy regret{" "}
                      {dream.mean_policy_regret.toFixed(2)} G
                    </small>
                  </div>
                ))}
                {dreamSyntheses.length === 0 && (
                  <p className="panel-caption">No dream consolidation has completed yet.</p>
                )}
              </div>
            </article>
            <article className="panel knowledge-log-panel">
              <div className="panel-heading">
                <div>
                  <p className="eyebrow">EXTERNAL KNOWLEDGE · HYPERVECTOR INDEXED</p>
                  <h2>Wikipedia memory</h2>
                </div>
                <span className="status-chip">{knowledgeMemories.length} entries</span>
              </div>
              <div className="knowledge-log-list">
                {knowledgeMemories.map((memory) => (
                  <div className="knowledge-log-row" key={memory.id}>
                    <time>{new Date(memory.timestamp).toLocaleString()}</time>
                    <a href={memory.url} target="_blank" rel="noreferrer">{memory.title}</a>
                    <p>{memory.summary}</p>
                  </div>
                ))}
                {knowledgeMemories.length === 0 && (
                  <p className="panel-caption">No external knowledge has been searched yet.</p>
                )}
              </div>
            </article>
            <article className="panel learning-panel">
              <div className="panel-heading">
                <div>
                  <p className="eyebrow">LOCAL LEARNING / MISTAKE CORRECTION</p>
                  <h2>Teach from evidence</h2>
                </div>
              </div>
              <form className="learning-form" onSubmit={submitLearningCorrection}>
                <label htmlFor="source-object">Source object label</label>
                <input
                  id="source-object"
                  value={sourceObjectLabel}
                  maxLength={80}
                  onChange={(event) => setSourceObjectLabel(event.target.value)}
                  placeholder="person"
                />
                <label htmlFor="corrected-object">Correct object label</label>
                <input
                  id="corrected-object"
                  value={correctedObjectLabel}
                  maxLength={80}
                  onChange={(event) => setCorrectedObjectLabel(event.target.value)}
                  placeholder="cup"
                />
                <label htmlFor="correction-text">Correction / answer</label>
                <textarea
                  id="correction-text"
                  value={correctionText}
                  maxLength={1000}
                  onChange={(event) => setCorrectionText(event.target.value)}
                  placeholder="Explain the correct interpretation"
                />
                <button type="submit">Store correction</button>
              </form>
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
