export type SensorStatus = "ready" | "limited" | "offline";

export interface SensorState {
  name: string;
  detail: string;
  status: SensorStatus;
  rate: string;
}

export interface DreamSynthesis {
  id: number;
  timestamp: string;
  replay_count: number;
  average_free_energy: number;
  mean_policy_regret: number;
  policy_weights: Record<string, number>;
  summary: string;
}

export interface KnowledgeMemory {
  id: number;
  timestamp: string;
  query: string;
  title: string;
  summary: string;
  url: string;
}

export interface VisionTelemetry {
  face_count: number;
  hand_count: number;
  face_center_x: number | null;
  face_center_y: number | null;
  motion_magnitude: number;
  processing_rate: number;
  mediapipe_available: boolean;
  detail: string;
  world_state?: WorldState;
}

export interface DetectedObjectState {
  label: string;
  confidence: number;
  position: string;
  center_x: number;
  center_y: number;
}

export interface WorldState {
  face_present: boolean;
  mouth_state: string;
  mouth_corner_state: string;
  eyebrow_state: string;
  head_direction: string;
  head_yaw: number;
  head_pitch: number;
  hand_gesture: string;
  hand_position: string;
  lighting: string;
  mean_luminance: number;
  objects: DetectedObjectState[];
  object_detail: string;
  updated_at: number;
  unclassified_hand_item?: boolean;
}

export interface ProactiveQuestionEvent {
  type: "PROACTIVE_QUESTION";
  timestamp: string;
  question: string;
  reason: string;
  topic?: string | null;
  emotion: string;
  interjection: string;
}

export interface ThoughtEvent {
  timestamp: string;
  text: string;
  trigger:
    | "free_energy"
    | "engagement_drop"
    | "recall"
    | "dream"
    | "dream_synthesis"
    | "dream_wake"
    | "knowledge";
  cooled_down: boolean;
}

export interface ThoughtLogEntry {
  id: number;
  timestamp: string;
  trigger: string;
  text: string;
  f_value: number | null;
  recall_similarity: number | null;
  action: string | null;
}

export interface ThoughtLogState {
  profile_id: number;
  thoughts: ThoughtLogEntry[];
}

export interface MemoryEpisode {
  id: number;
  timestamp: string;
  free_energy: number;
  valence: number;
  snapshot: Record<string, unknown>;
}

export interface TelemetryState {
  connected: boolean;
  timestamp: string;
  cpuPercent: number;
  cpuTemperatureC: number | null;
  cpuThermalStressProxy: number | null;
  batteryPercent: number | null;
  batteryCharging: boolean | null;
  ramPercent: number;
  audioRms: number;
  audioSpectrum: number[];
  audioRateHz: number;
  microphone: SensorState;
  vision: VisionTelemetry;
  trackpadX: number;
  trackpadY: number;
  trackpadVelocity: number;
  trackpadPressure: number;
  cameras: SensorState[];
}

export type CognitionAction =
  | "hold_idle"
  | "orient_gaze_to_motion"
  | "emit_curious_chirp"
  | "enter_soothe_posture"
  | "throttle_low_power";

export interface VoiceAudioChunk {
  type: "VOICE_AUDIO";
  utterance_id: string;
  chunk_index: number;
  total_chunks: number;
  audio_base64: string;
  mime_type: string;
  sample_rate: number;
  duration_ms: number;
  text: string;
  spoken_text: string;
  emotion: string;
  interjection: string;
  length_scale: number;
  engine: "piper" | "procedural_prosody";
}

export interface CognitionState {
  type: "cognition";
  timestamp: string;
  tick_hz: number;
  compute_ms: number;
  observations: Record<string, number>;
  beliefs: {
    env_activity: number[];
    user_engagement: number[];
    internal_homeostasis: number[];
  };
  surprisal: number;
  variational_free_energy: number;
  expected_free_energy: number;
  global_workspace_ignition: boolean;
  memory_recall_similarity: number;
  aversive_recall_active: boolean;
  memory_lookup_ms: number;
  sensory_precision: Record<string, number>;
  affect: Record<string, number>;
  self_generated_audio: boolean;
  self_generated_motion: boolean;
  policy_scores: Record<CognitionAction, number>;
  action: CognitionAction;
  attention_schema: {
    focus_target: string;
    salience_scores: Record<string, number>;
    focus_intensity: number;
    cause_of_focus: string;
    internal_drives: Record<string, number>;
    user_state: {
      voice_emotion: string;
      inferred_intent: string;
      confidence: number;
    };
  };
  motor_targets: {
    gaze_x: number;
    gaze_y: number;
    head_yaw: number;
    head_pitch: number;
    posture: "soothe" | "curious" | "attentive";
  };
  world_state: WorldState;
  policy_trajectory: string[];
  thought_event: ThoughtEvent | null;
}

export interface MemoryHistoryPoint {
  timestamp: string;
  surprisal: number;
  variational_free_energy: number;
  expected_free_energy: number;
  ignition: boolean;
  focus_target: string;
  action: string;
  recall_similarity: number;
  lookup_ms: number;
}

export interface MemoryHistoryState {
  profile_id: number;
  points: MemoryHistoryPoint[];
  aversive_episode_count: number;
  dropped_samples: number;
  last_lookup_ms: number;
  last_recall_similarity: number;
  worker_error: string | null;
}
