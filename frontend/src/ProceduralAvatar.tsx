import type { CognitionState } from "./types/cognition";
import { AvatarCanvas } from "./components/AvatarCanvas";
import type { AvatarGesture, AvatarMood } from "./components/SomaAvatar";

function clamp(value: number): number {
  return Math.max(0, Math.min(1, value));
}

export default function ProceduralAvatar({
  cognition,
}: {
  cognition: CognitionState;
}) {
  const fatigue = clamp(cognition.beliefs.internal_homeostasis[1] ?? 0);
  const visionObservation = cognition.observations.vision_obs ?? 0;
  const audioObservation = cognition.observations.audio_obs ?? 0;
  const startled = visionObservation === 3 || audioObservation === 3;
  const mood: AvatarMood = startled
    ? "startled"
    : cognition.action === "emit_curious_chirp" || cognition.motor_targets.posture === "curious"
      ? "curious"
      : fatigue > 0.65 && cognition.motor_targets.posture === "soothe"
        ? "fatigued"
        : "calm";
  const gesture: AvatarGesture = startled
    ? "defend"
    : cognition.action === "emit_curious_chirp"
      ? "open"
      : audioObservation >= 2 || cognition.attention_schema.focus_target === "audio_obs"
        ? "listen"
        : "idle";

  return (
    <AvatarCanvas
      avatarState={{
        gazeX: cognition.motor_targets.gaze_x,
        gazeY: cognition.motor_targets.gaze_y,
        mood,
        gesture,
        arousal: cognition.attention_schema.focus_intensity,
        fatigue,
        surprise: startled ? 0.75 : 0,
      }}
    />
  );
}
