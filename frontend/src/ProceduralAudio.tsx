import { useCallback, useEffect, useRef, useState } from "react";
import type { MutableRefObject } from "react";
import type { CognitionAction, VoiceAudioChunk } from "./types/cognition";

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

function decodeBase64Chunks(chunks: string[]): ArrayBuffer {
  const byteArrays = chunks.map((b64) => {
    const binary = window.atob(b64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i += 1) {
      bytes[i] = binary.charCodeAt(i);
    }
    return bytes;
  });
  const totalLength = byteArrays.reduce((sum, arr) => sum + arr.length, 0);
  const merged = new Uint8Array(totalLength);
  let offset = 0;
  for (const arr of byteArrays) {
    merged.set(arr, offset);
    offset += arr.length;
  }
  return merged.buffer;
}

export default function ProceduralAudio({
  action,
  onSelfOutput,
  enabled,
  onEnableChange,
  onRegisterVoiceHandler,
  speechAmplitudeRef,
  onVoiceEmotion,
}: {
  action: CognitionAction | null;
  onSelfOutput?: (channel: "audio", durationMs: number) => void;
  enabled: boolean;
  onEnableChange: (next: boolean) => void;
  onRegisterVoiceHandler: (handler: ((chunk: VoiceAudioChunk) => void) | null) => void;
  speechAmplitudeRef: MutableRefObject<number>;
  onVoiceEmotion?: (emotion: string | null) => void;
}) {
  const [audioError, setAudioError] = useState("");
  const context = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const rafRef = useRef<number | null>(null);
  const activeSourceRef = useRef<AudioBufferSourceNode | null>(null);
  const previousAction = useRef<CognitionAction | null>(null);
  const chunkBuffers = useRef<Map<string, { chunks: (string | undefined)[]; received: number }>>(new Map());
  const emotionTimerRef = useRef<number | null>(null);
  const enabledRef = useRef(enabled);
  enabledRef.current = enabled;

  useEffect(() => {
    if (enabled && action === "emit_curious_chirp" && previousAction.current !== action) {
      if (context.current) {
        playCuriosityChirp(context.current);
        onSelfOutput?.("audio", 350);
      }
    }
    previousAction.current = action;
  }, [action, enabled, onSelfOutput]);

  const handleVoiceChunk = useCallback((chunk: VoiceAudioChunk) => {
    if (!enabledRef.current) return;
    const { utterance_id, chunk_index, total_chunks, audio_base64 } = chunk;
    let entry = chunkBuffers.current.get(utterance_id);
    if (!entry) {
      entry = { chunks: Array(total_chunks).fill(undefined), received: 0 };
      chunkBuffers.current.set(utterance_id, entry);
    }
    if (entry.chunks[chunk_index] === undefined) {
      entry.chunks[chunk_index] = audio_base64;
      entry.received += 1;
    }
    if (entry.received < total_chunks) return;

    chunkBuffers.current.delete(utterance_id);
    const completeChunks = entry.chunks.filter((c): c is string => typeof c === "string");
    const wavBuffer = decodeBase64Chunks(completeChunks);

    const playVoice = async () => {
      try {
        if (!context.current) context.current = new AudioContext();
        const audioCtx = context.current;
        if (audioCtx.state === "suspended") await audioCtx.resume();
        if (!analyserRef.current) {
          const analyser = audioCtx.createAnalyser();
          analyser.fftSize = 256;
          analyser.smoothingTimeConstant = 0.65;
          analyser.connect(audioCtx.destination);
          analyserRef.current = analyser;
        }
        const audioBuffer = await audioCtx.decodeAudioData(wavBuffer);
        try {
          activeSourceRef.current?.stop();
        } catch {
          // ignore already-stopped source
        }
        const source = audioCtx.createBufferSource();
        source.buffer = audioBuffer;
        source.connect(analyserRef.current);
        activeSourceRef.current = source;

        const samples = new Uint8Array(analyserRef.current.fftSize);
        const startLoop = () => {
          if (!analyserRef.current) return;
          analyserRef.current.getByteTimeDomainData(samples);
          let sumSq = 0;
          for (let i = 0; i < samples.length; i += 1) {
            const norm = (samples[i] - 128) / 128;
            sumSq += norm * norm;
          }
          const rms = Math.sqrt(sumSq / samples.length);
          speechAmplitudeRef.current = Math.min(1, rms * 4.5);
          rafRef.current = window.requestAnimationFrame(startLoop);
        };
        if (rafRef.current !== null) window.cancelAnimationFrame(rafRef.current);
        rafRef.current = window.requestAnimationFrame(startLoop);

        onVoiceEmotion?.(chunk.emotion);
        if (emotionTimerRef.current !== null) window.clearTimeout(emotionTimerRef.current);

        source.onended = () => {
          if (rafRef.current !== null) {
            window.cancelAnimationFrame(rafRef.current);
            rafRef.current = null;
          }
          speechAmplitudeRef.current = 0;
          emotionTimerRef.current = window.setTimeout(() => onVoiceEmotion?.(null), 400);
        };

        onSelfOutput?.("audio", Math.min(15_000, chunk.duration_ms + 250));
        source.start();

        if (chunk.engine === "procedural_prosody" && "speechSynthesis" in window) {
          window.speechSynthesis.cancel();
          const utterance = new SpeechSynthesisUtterance(chunk.spoken_text);
          utterance.rate = Math.max(0.75, Math.min(1.4, 1 / Math.max(0.7, chunk.length_scale)));
          utterance.onend = () => {
            speechAmplitudeRef.current = 0;
          };
          onSelfOutput?.("audio", Math.min(15_000, Math.max(chunk.duration_ms, chunk.spoken_text.length * 65)));
          window.speechSynthesis.speak(utterance);
        }
      } catch (error) {
        setAudioError(error instanceof Error ? error.message : "Could not play synthesized voice");
      }
    };
    void playVoice();
  }, [onSelfOutput, onVoiceEmotion, speechAmplitudeRef]);

  useEffect(() => {
    onRegisterVoiceHandler(handleVoiceChunk);
    return () => onRegisterVoiceHandler(null);
  }, [handleVoiceChunk, onRegisterVoiceHandler]);

  useEffect(() => () => {
    if (rafRef.current !== null) window.cancelAnimationFrame(rafRef.current);
    if (emotionTimerRef.current !== null) window.clearTimeout(emotionTimerRef.current);
    if ("speechSynthesis" in window) window.speechSynthesis.cancel();
    void context.current?.close();
    context.current = null;
  }, []);

  const toggleAudio = async () => {
    if (enabled) {
      if ("speechSynthesis" in window) window.speechSynthesis.cancel();
      speechAmplitudeRef.current = 0;
      onVoiceEmotion?.(null);
      onEnableChange(false);
      return;
    }
    try {
      if (!context.current) context.current = new AudioContext();
      await context.current.resume();
      previousAction.current = null;
      setAudioError("");
      onEnableChange(true);
    } catch (error) {
      setAudioError(error instanceof Error ? error.message : "Could not enable synthesized audio");
    }
  };

  return (
    <button
      type="button"
      className="audio-toggle"
      onClick={toggleAudio}
      title={audioError || undefined}
    >
      {enabled ? "Voice & audio enabled" : audioError || "Enable voice & audio"}
    </button>
  );
}
