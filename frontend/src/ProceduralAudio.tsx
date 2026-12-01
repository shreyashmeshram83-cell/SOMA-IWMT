import { useEffect, useRef, useState } from "react";
import type { CognitionAction } from "./types/cognition";

function playCuriosityChirp(context: AudioContext) {
  const oscillator = context.createOscillator();
  const envelope = context.createGain();
  const lowFormant = context.createBiquadFilter();
  const highFormant = context.createBiquadFilter();
  const lowGain = context.createGain();
  const highGain = context.createGain();

  oscillator.type = "sawtooth";
  oscillator.frequency.setValueAtTime(420, context.currentTime);
  oscillator.frequency.exponentialRampToValueAtTime(760, context.currentTime + 0.13);
  oscillator.frequency.exponentialRampToValueAtTime(560, context.currentTime + 0.24);
  lowFormant.type = "bandpass";
  lowFormant.frequency.value = 720;
  lowFormant.Q.value = 3;
  highFormant.type = "bandpass";
  highFormant.frequency.value = 1450;
  highFormant.Q.value = 4;
  envelope.gain.setValueAtTime(0.0001, context.currentTime);
  envelope.gain.exponentialRampToValueAtTime(0.045, context.currentTime + 0.025);
  envelope.gain.exponentialRampToValueAtTime(0.0001, context.currentTime + 0.26);
  lowGain.gain.value = 0.7;
  highGain.gain.value = 0.3;

  oscillator.connect(lowFormant);
  oscillator.connect(highFormant);
  lowFormant.connect(lowGain).connect(envelope);
  highFormant.connect(highGain).connect(envelope);
  envelope.connect(context.destination);
  oscillator.start();
  oscillator.stop(context.currentTime + 0.27);
}

export default function ProceduralAudio({ action }: { action: CognitionAction | null }) {
  const [enabled, setEnabled] = useState(false);
  const [audioError, setAudioError] = useState("");
  const context = useRef<AudioContext | null>(null);
  const previousAction = useRef<CognitionAction | null>(null);

  useEffect(() => {
    if (enabled && action === "emit_curious_chirp" && previousAction.current !== action) {
      if (context.current) playCuriosityChirp(context.current);
    }
    previousAction.current = action;
  }, [action, enabled]);

  useEffect(() => () => {
    void context.current?.close();
    context.current = null;
  }, []);

  const enableAudio = async () => {
    try {
      if (!context.current) context.current = new AudioContext();
      await context.current.resume();
      previousAction.current = null;
      setAudioError("");
      setEnabled(true);
    } catch (error) {
      setAudioError(error instanceof Error ? error.message : "Could not enable synthesized audio");
    }
  };

  return (
    <button
      className="audio-toggle"
      onClick={enableAudio}
      disabled={enabled}
      title={audioError || undefined}
    >
      {enabled ? "Synth audio enabled" : audioError || "Enable synthesized audio"}
    </button>
  );
}
