export type SensorStatus = "ready" | "limited" | "offline";

export interface SensorState {
  name: string;
  detail: string;
  status: SensorStatus;
  rate: string;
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
