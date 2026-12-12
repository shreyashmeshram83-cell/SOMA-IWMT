import type { MutableRefObject } from "react";
import type { CognitionState } from "./types/cognition";
import { AvatarCanvas } from "./components/AvatarCanvas";
import type { AvatarGesture, AvatarMood } from "./components/SomaAvatar";

function clamp(value: number): number {
  return Math.max(0, Math.min(1, value));
}

function mapVoiceEmotion(emotion: string | null | undefined): AvatarMood | null {
  if (!emotion) return null;
  if (emotion === "startled") return "startled";
  if (emotion === "curious") return "curious";
  if (emotion === "fatigued") return "fatigued";
  if (emotion === "playful") return "playful";
  if (emotion === "warm") return "excited";
  return null;
}

export default function ProceduralAvatar({
  cognition,
  speechAmplitudeRef,
  voiceEmotion,
}: {
  cognition: CognitionState;
  speechAmplitudeRef?: MutableRefObject<number>;
  voiceEmotion?: string | null;
}) {
  const fatigue = clamp(cognition.beliefs.internal_homeostasis[1] ?? 0);
  const visionObservation = cognition.observations.vision_obs ?? 0;
  const audioObservation = cognition.observations.audio_obs ?? 0;
  const startled = visionObservation === 3 || audioObservation === 3 || voiceEmotion === "startled";
  const mappedVoiceMood = mapVoiceEmotion(voiceEmotion);
  const mood: AvatarMood = mappedVoiceMood ?? (startled
    ? "startled"
    : cognition.thought_event?.trigger === "knowledge"
      ? "curious"
    : cognition.action === "emit_curious_chirp" || cognition.motor_targets.posture === "curious"
      ? "curious"
      : fatigue > 0.65 && cognition.motor_targets.posture === "soothe"
        ? "fatigued"
        : "calm");
  const gesture: AvatarGesture = startled
    ? "defend"
    : voiceEmotion === "curious"
      ? "listen"
    : voiceEmotion === "warm" || voiceEmotion === "playful"
      ? "open"
    : cognition.action === "emit_curious_chirp"
      ? "open"
      : audioObservation >= 2 || cognition.attention_schema.focus_target === "audio_obs"
        ? "listen"
        : "idle";
  const thoughtGesture: AvatarGesture =
    cognition.thought_event?.trigger === "recall"
        ? "listen"
        : cognition.thought_event?.trigger === "knowledge"
          ? "open"
        : cognition.thought_event?.trigger === "free_energy"
          ? "defend"
          : gesture;

  return (
    <AvatarCanvas
      avatarState={{
        gazeX: cognition.motor_targets.gaze_x,
        gazeY: cognition.motor_targets.gaze_y,
        mood,
        gesture: thoughtGesture,
        arousal: Math.max(cognition.attention_schema.focus_intensity, Number(cognition.affect?.arousal ?? 0)),
        fatigue,
        surprise: startled ? 0.75 : 0,
        speechAmplitudeRef,
      }}
    />
  );
}
