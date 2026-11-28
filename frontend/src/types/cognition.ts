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
