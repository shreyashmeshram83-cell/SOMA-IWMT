import { useMemo, useRef } from "react";
import type { MutableRefObject } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";

export type AvatarMood =
  | "calm"
  | "curious"
  | "excited"
  | "stressed"
  | "startled"
  | "fatigued"
  | "playful";

export type AvatarGesture = "idle" | "wave" | "listen" | "defend" | "open";

export interface SomaAvatarState {
  gazeX?: number;
  gazeY?: number;
  mood?: AvatarMood;
  gesture?: AvatarGesture;
  arousal?: number;
  fatigue?: number;
  surprise?: number;
  speechAmplitudeRef?: MutableRefObject<number>;
}

interface HandProps {
  side: 1 | -1;
  curlRef: MutableRefObject<number>;
  armorMat: THREE.MeshStandardMaterial;
  jointMat: THREE.MeshStandardMaterial;
  accentMat: THREE.MeshStandardMaterial;
}

const MOOD_COLORS: Record<AvatarMood, THREE.Color> = {
  calm: new THREE.Color("#38bdf8"),
  curious: new THREE.Color("#2dd4bf"),
  excited: new THREE.Color("#fbbf24"),
  stressed: new THREE.Color("#f97316"),
  startled: new THREE.Color("#ef4444"),
  fatigued: new THREE.Color("#818cf8"),
  playful: new THREE.Color("#e879f9"),
};

const FINGERS = [
  { z: 0.026, length: 0.052, radius: 0.0085 },
  { z: 0.009, length: 0.058, radius: 0.0088 },
  { z: -0.009, length: 0.054, radius: 0.0084 },
  { z: -0.026, length: 0.044, radius: 0.0075 },
];

function dampRotation(
  group: THREE.Group | null,
  axis: "x" | "z",
  target: number,
  delta: number,
) {
  if (group) {
    group.rotation[axis] = THREE.MathUtils.damp(group.rotation[axis], target, 8, delta);
  }
}

function ArticulatedHand({
  side,
  curlRef,
  armorMat,
  jointMat,
  accentMat,
}: HandProps) {
  const fingerRefs = useRef<(THREE.Group | null)[]>([]);
  const tipRefs = useRef<(THREE.Group | null)[]>([]);
  const thumbRef = useRef<THREE.Group>(null);

  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.05);
    const curl = curlRef.current;
    FINGERS.forEach((_, index) => {
      const base = fingerRefs.current[index];
      const tip = tipRefs.current[index];
      if (base) {
        base.rotation.z = THREE.MathUtils.damp(
          base.rotation.z,
          side * (0.25 + curl * 0.95 + index * 0.06),
          10,
          dt,
        );
      }
      if (tip) {
        tip.rotation.z = THREE.MathUtils.damp(
          tip.rotation.z,
          side * (0.2 + curl * 1.05),
          10,
          dt,
        );
      }
    });
    if (thumbRef.current) {
      thumbRef.current.rotation.z = THREE.MathUtils.damp(
        thumbRef.current.rotation.z,
        side * (-0.35 + curl * 0.65),
        10,
        dt,
      );
    }
  });

  return (
    <group>
      <mesh material={jointMat}>
        <sphereGeometry args={[0.032, 16, 16]} />
      </mesh>
      <mesh position={[0, -0.05, 0]} material={armorMat} castShadow>
        <boxGeometry args={[0.026, 0.088, 0.074]} />
      </mesh>
      <mesh position={[side * 0.014, -0.048, 0]} material={accentMat}>
        <boxGeometry args={[0.004, 0.032, 0.032]} />
      </mesh>
      {FINGERS.map((finger, index) => (
        <group
          key={finger.z}
          ref={(element) => {
            fingerRefs.current[index] = element;
          }}
          position={[0, -0.092, finger.z]}
        >
          <mesh position={[0, -finger.length * 0.5, 0]} material={armorMat} castShadow>
            <capsuleGeometry args={[finger.radius, finger.length * 0.6, 6, 10]} />
          </mesh>
          <group
            ref={(element) => {
              tipRefs.current[index] = element;
            }}
            position={[0, -finger.length, 0]}
          >
            <mesh position={[0, -finger.length * 0.38, 0]} material={jointMat} castShadow>
              <capsuleGeometry args={[finger.radius * 0.88, finger.length * 0.45, 6, 10]} />
            </mesh>
          </group>
        </group>
      ))}
      <group ref={thumbRef} position={[0, -0.045, 0.042]} rotation={[0.45, 0, side * -0.35]}>
        <mesh position={[0, -0.028, 0]} material={armorMat} castShadow>
          <capsuleGeometry args={[0.01, 0.034, 6, 10]} />
        </mesh>
        <mesh position={[0, -0.058, 0.006]} material={jointMat} castShadow>
          <capsuleGeometry args={[0.0085, 0.024, 6, 10]} />
        </mesh>
      </group>
    </group>
  );
}

export function SomaAvatar({ state = {} }: { state?: SomaAvatarState }) {
  const {
    gazeX = 0,
    gazeY = 0,
    mood = "calm",
    gesture = "idle",
    arousal = 0.25,
    fatigue = 0.1,
    surprise = 0,
    speechAmplitudeRef,
  } = state;
  const rootRef = useRef<THREE.Group>(null);
  const spineRef = useRef<THREE.Group>(null);
  const chestCoreRef = useRef<THREE.Mesh>(null);
  const headRef = useRef<THREE.Group>(null);
  const leftEyeRef = useRef<THREE.Group>(null);
  const rightEyeRef = useRef<THREE.Group>(null);
  const leftPupilRef = useRef<THREE.Mesh>(null);
  const rightPupilRef = useRef<THREE.Mesh>(null);
  const upperLids = useRef<(THREE.Mesh | null)[]>([]);
  const lowerLids = useRef<(THREE.Mesh | null)[]>([]);
  const brows = useRef<(THREE.Mesh | null)[]>([]);
  const upperLips = useRef<(THREE.Mesh | null)[]>([]);
  const lowerLips = useRef<(THREE.Mesh | null)[]>([]);
  const mouthRef = useRef<THREE.Mesh>(null);
  const leftShoulderRef = useRef<THREE.Group>(null);
  const rightShoulderRef = useRef<THREE.Group>(null);
  const leftElbowRef = useRef<THREE.Group>(null);
  const rightElbowRef = useRef<THREE.Group>(null);
  const leftWristRef = useRef<THREE.Group>(null);
  const rightWristRef = useRef<THREE.Group>(null);
  const blinkTimer = useRef(2.5);
  const blinkProgress = useRef(0);
  const leftHandCurl = useRef(0.25);
  const rightHandCurl = useRef(0.25);
  const lipXs = useMemo(() => [-0.044, -0.022, 0, 0.022, 0.044], []);

  const materials = useMemo(() => ({
    armor: new THREE.MeshStandardMaterial({
      color: "#e2e8f0",
      roughness: 0.32,
      metalness: 0.2,
    }),
    body: new THREE.MeshStandardMaterial({
      color: "#1e293b",
      roughness: 0.5,
      metalness: 0.45,
    }),
    face: new THREE.MeshPhysicalMaterial({
      color: "#0f172a",
      roughness: 0.15,
      metalness: 0.35,
      clearcoat: 0.9,
    }),
    joint: new THREE.MeshStandardMaterial({
      color: "#334155",
      roughness: 0.42,
      metalness: 0.65,
    }),
    sclera: new THREE.MeshStandardMaterial({
      color: "#f8fafc",
      emissive: "#cbd5e1",
      emissiveIntensity: 0.2,
      roughness: 0.15,
    }),
    iris: new THREE.MeshStandardMaterial({
      color: "#38bdf8",
      emissive: "#38bdf8",
      emissiveIntensity: 1.4,
      roughness: 0.1,
    }),
    pupil: new THREE.MeshStandardMaterial({ color: "#020617", roughness: 0.1 }),
    accent: new THREE.MeshStandardMaterial({
      color: "#38bdf8",
      emissive: "#38bdf8",
      emissiveIntensity: 1.5,
      roughness: 0.2,
    }),
    lip: new THREE.MeshStandardMaterial({
      color: "#38bdf8",
      emissive: "#38bdf8",
      emissiveIntensity: 1.2,
      roughness: 0.2,
    }),
  }), []);

  useFrame((clockState, delta) => {
    const dt = Math.min(delta, 0.05);
    const elapsed = clockState.clock.getElapsedTime();
    const activeArousal = THREE.MathUtils.clamp(arousal, 0, 1);
    const activeFatigue = THREE.MathUtils.clamp(fatigue, 0, 1);
    const activeSurprise = THREE.MathUtils.clamp(surprise, 0, 1);
    const speechAmp = THREE.MathUtils.clamp(speechAmplitudeRef?.current ?? 0, 0, 1);
    const gx = THREE.MathUtils.clamp(gazeX, -1, 1);
    const gy = THREE.MathUtils.clamp(gazeY, -1, 1);
    const targetColor = MOOD_COLORS[mood] ?? MOOD_COLORS.calm;

    for (const material of [materials.accent, materials.iris, materials.lip]) {
      material.color.lerp(targetColor, dt * 6);
      material.emissive.lerp(targetColor, dt * 6);
    }
    materials.accent.emissiveIntensity = THREE.MathUtils.damp(
      materials.accent.emissiveIntensity,
      1 + activeArousal * 1.4 - activeFatigue * 0.45,
      6,
      dt,
    );

    const breath = Math.sin(elapsed * (1.6 + activeArousal * 2.8 - activeFatigue * 0.5));
    if (rootRef.current) {
      rootRef.current.rotation.y = THREE.MathUtils.damp(
        rootRef.current.rotation.y,
        Math.sin(elapsed * 0.5) * 0.025,
        2,
        dt,
      );
    }
    if (spineRef.current) {
      const targetSpineX =
        activeFatigue * 0.24 -
        activeSurprise * 0.14 +
        (mood === "curious" ? 0.08 : 0) +
        breath * 0.015;
      spineRef.current.rotation.x = THREE.MathUtils.damp(
        spineRef.current.rotation.x,
        targetSpineX,
        6,
        dt,
      );
      spineRef.current.rotation.y = THREE.MathUtils.damp(
        spineRef.current.rotation.y,
        Math.sin(elapsed * 0.5) * 0.03 + gx * 0.12,
        6,
        dt,
      );
      spineRef.current.position.y = 1 + breath * (0.012 + activeArousal * 0.015) -
        activeFatigue * 0.03;
    }
    if (chestCoreRef.current) {
      chestCoreRef.current.scale.setScalar(1 + breath * 0.08 + activeArousal * 0.08);
    }
    if (headRef.current) {
      const curiousTilt = mood === "curious" ? 0.18 : mood === "playful" ? -0.14 : 0;
      headRef.current.rotation.y = THREE.MathUtils.damp(
        headRef.current.rotation.y,
        gx * 0.52,
        10,
        dt,
      );
      headRef.current.rotation.x = THREE.MathUtils.damp(
        headRef.current.rotation.x,
        -gy * 0.34 + activeFatigue * 0.16 - activeSurprise * 0.14 + speechAmp * 0.05 * Math.sin(elapsed * 9),
        10,
        dt,
      );
      headRef.current.rotation.z = THREE.MathUtils.damp(
        headRef.current.rotation.z,
        curiousTilt + Math.sin(elapsed * 0.9) * 0.025,
        8,
        dt,
      );
    }

    for (const [eye, side] of [[leftEyeRef.current, 1], [rightEyeRef.current, -1]] as const) {
      if (eye) {
        eye.rotation.y = THREE.MathUtils.damp(eye.rotation.y, gx * 0.38, 22, dt);
        eye.rotation.x = THREE.MathUtils.damp(eye.rotation.x, -gy * 0.28, 22, dt);
      }
      const pupil = side === 1 ? leftPupilRef.current : rightPupilRef.current;
      if (pupil) {
        const scale = THREE.MathUtils.damp(
          pupil.scale.x,
          0.85 + activeSurprise * 0.45 + activeArousal * 0.25 - activeFatigue * 0.15,
          14,
          dt,
        );
        pupil.scale.set(scale, scale, 1);
      }
    }

    blinkTimer.current -= dt;
    if (blinkTimer.current <= 0) {
      blinkProgress.current = 1;
      blinkTimer.current = 2.2 + Math.random() * 3.4 - activeArousal * 0.8;
    }
    if (blinkProgress.current > 0) {
      blinkProgress.current = Math.max(0, blinkProgress.current - dt * 7.5);
    }
    const blink = Math.sin(blinkProgress.current * Math.PI);
    const lidClose = Math.min(1, blink + activeFatigue * 0.42 - activeSurprise * 0.25);
    upperLids.current.forEach((lid) => {
      if (!lid) return;
      lid.position.y = THREE.MathUtils.damp(lid.position.y, 0.045 - lidClose * 0.042, 25, dt);
      lid.scale.y = THREE.MathUtils.damp(lid.scale.y, 0.25 + lidClose * 1.15, 25, dt);
    });
    lowerLids.current.forEach((lid) => {
      if (lid) {
        lid.position.y = THREE.MathUtils.damp(
          lid.position.y,
          -0.045 + (blink * 0.35) * 0.024,
          18,
          dt,
        );
      }
    });

    const browY = mood === "curious" ? 0.086
      : mood === "startled" || activeSurprise > 0.4 ? 0.095 + activeSurprise * 0.015
      : mood === "fatigued" ? 0.062
      : mood === "excited" || mood === "playful" ? 0.084
      : mood === "stressed" ? 0.064 : 0.072;
    const browTilt = mood === "curious" ? 0.08
      : mood === "startled" || activeSurprise > 0.4 ? 0.14
      : mood === "fatigued" ? 0.18
      : mood === "stressed" ? -0.28
      : mood === "excited" || mood === "playful" ? 0.05 : 0;
    brows.current.forEach((brow, index) => {
      if (!brow) return;
      const asymmetry = mood === "curious" && index === 0 ? 0.012 : 0;
      brow.position.y = THREE.MathUtils.damp(
        brow.position.y,
        browY + (index === 0 ? asymmetry : -asymmetry * 0.4),
        14,
        dt,
      );
      brow.rotation.z = THREE.MathUtils.damp(
        brow.rotation.z,
        index === 0 ? -browTilt : browTilt,
        14,
        dt,
      );
    });

    const smile = mood === "calm" ? 0.006
      : mood === "excited" || mood === "playful" ? 0.018
      : mood === "curious" ? 0.004
      : mood === "stressed" || mood === "fatigued" ? -0.013 : 0;
    const mouthOpen = THREE.MathUtils.clamp(
      activeSurprise * 0.028 + (mood === "startled" ? 0.022 : 0) + speechAmp * 0.038,
      0,
      0.048,
    );
    const mouthWidth = (mood === "startled" || activeSurprise > 0.5 ? 0.72 : 1) * (1 - speechAmp * 0.14);
    lipXs.forEach((x, index) => {
      const normalized = (index - 2) / 2;
      const arch = 1 - normalized * normalized;
      const cornerCurve = normalized * normalized * smile;
      const upper = upperLips.current[index];
      const lower = lowerLips.current[index];
      if (upper) {
        upper.position.x = THREE.MathUtils.damp(upper.position.x, x * mouthWidth, 18, dt);
        upper.position.y = THREE.MathUtils.damp(
          upper.position.y,
          -0.068 + cornerCurve + arch * mouthOpen * 0.55,
          20,
          dt,
        );
      }
      if (lower) {
        lower.position.x = THREE.MathUtils.damp(lower.position.x, x * mouthWidth, 18, dt);
        lower.position.y = THREE.MathUtils.damp(
          lower.position.y,
          -0.072 + cornerCurve - arch * mouthOpen * 0.95,
          20,
          dt,
        );
      }
    });
    if (mouthRef.current) {
      mouthRef.current.scale.y = THREE.MathUtils.damp(
        mouthRef.current.scale.y,
        Math.max(0.05, mouthOpen * 26),
        20,
        dt,
      );
      mouthRef.current.scale.x = THREE.MathUtils.damp(mouthRef.current.scale.x, mouthWidth, 16, dt);
    }

    let leftShoulderX = 0.06;
    let leftShoulderZ = 0.14;
    let leftElbowX = -0.26;
    let rightShoulderX = 0.06;
    let rightShoulderZ = -0.14;
    let rightElbowX = -0.26;
    let leftCurl = 0.28 + activeFatigue * 0.2;
    let rightCurl = leftCurl;
    const sway = Math.sin(elapsed * 1.3) * 0.04;
    if (gesture === "wave") {
      rightShoulderX = -0.35;
      rightShoulderZ = -2.15;
      rightElbowX = -0.85;
    } else if (gesture === "defend" || mood === "startled" || activeSurprise > 0.65) {
      leftShoulderX = rightShoulderX = -0.75;
      leftShoulderZ = 0.45;
      rightShoulderZ = -0.45;
      leftElbowX = rightElbowX = -1.35;
      leftCurl = rightCurl = 0.05;
    } else if (gesture === "listen" || mood === "curious") {
      leftShoulderX = rightShoulderX = -0.22;
      leftShoulderZ = 0.22;
      rightShoulderZ = -0.22;
      leftElbowX = rightElbowX = -0.68;
      leftCurl = rightCurl = 0.18;
    } else if (gesture === "open" || mood === "excited") {
      leftShoulderX = rightShoulderX = -0.35;
      leftShoulderZ = 0.55;
      rightShoulderZ = -0.55;
      leftElbowX = rightElbowX = -0.55;
      leftCurl = rightCurl = 0.08;
    } else {
      leftShoulderX += sway;
      rightShoulderX -= sway;
    }

    dampRotation(leftShoulderRef.current, "x", leftShoulderX, dt);
    dampRotation(leftShoulderRef.current, "z", leftShoulderZ, dt);
    dampRotation(rightShoulderRef.current, "x", rightShoulderX, dt);
    dampRotation(rightShoulderRef.current, "z", rightShoulderZ, dt);
    dampRotation(leftElbowRef.current, "x", leftElbowX, dt);
    dampRotation(rightElbowRef.current, "x", rightElbowX, dt);
    if (leftWristRef.current) {
      leftWristRef.current.rotation.z = THREE.MathUtils.damp(leftWristRef.current.rotation.z, 0, 12, dt);
    }
    if (rightWristRef.current) {
      const wave = gesture === "wave" ? Math.sin(elapsed * 8.5) * 0.35 : 0;
      rightWristRef.current.rotation.z = THREE.MathUtils.damp(
        rightWristRef.current.rotation.z,
        wave,
        12,
        dt,
      );
    }
    leftHandCurl.current = leftCurl;
    rightHandCurl.current = rightCurl;
  });

  return (
    <group ref={rootRef}>
      <group position={[0, 0.94, 0]}>
        <mesh material={materials.body} castShadow>
          <capsuleGeometry args={[0.145, 0.08, 12, 20]} />
        </mesh>
        {([1, -1] as const).map((side) => (
          <group key={side} position={[side * 0.115, -0.06, 0]}>
            <mesh material={materials.joint}>
              <sphereGeometry args={[0.068, 16, 16]} />
            </mesh>
            <mesh position={[0, -0.22, 0]} material={materials.armor} castShadow>
              <capsuleGeometry args={[0.068, 0.28, 10, 18]} />
            </mesh>
            <mesh position={[0, -0.43, 0.01]} material={materials.joint}>
              <sphereGeometry args={[0.056, 16, 16]} />
            </mesh>
            <mesh position={[0, -0.65, 0]} material={materials.armor} castShadow>
              <capsuleGeometry args={[0.054, 0.29, 10, 18]} />
            </mesh>
            <mesh position={[0, -0.84, 0.045]} material={materials.body} castShadow>
              <boxGeometry args={[0.1, 0.06, 0.2]} />
            </mesh>
          </group>
        ))}
      </group>

      <group ref={spineRef} position={[0, 1, 0]}>
        <mesh position={[0, 0.1, 0]} material={materials.body} castShadow>
          <cylinderGeometry args={[0.135, 0.12, 0.18, 20]} />
        </mesh>
        <mesh position={[0, 0.34, 0]} material={materials.armor} castShadow>
          <capsuleGeometry args={[0.195, 0.18, 16, 28]} />
        </mesh>
        <mesh position={[0, 0.46, 0]} material={materials.body}>
          <cylinderGeometry args={[0.16, 0.22, 0.1, 24]} />
        </mesh>
        <mesh ref={chestCoreRef} position={[0, 0.36, 0.188]} material={materials.accent}>
          <torusGeometry args={[0.048, 0.012, 16, 32]} />
        </mesh>
        <mesh position={[0, 0.56, 0]} material={materials.joint} castShadow>
          <cylinderGeometry args={[0.055, 0.068, 0.12, 18]} />
        </mesh>

        <group ref={headRef} position={[0, 0.75, 0]}>
          <mesh material={materials.armor} castShadow>
            <sphereGeometry args={[0.18, 32, 32]} />
          </mesh>
          <mesh position={[0, -0.075, 0.025]} material={materials.armor} castShadow>
            <sphereGeometry args={[0.132, 24, 24]} />
          </mesh>
          <mesh
            position={[0, -0.015, 0.088]}
            scale={[0.92, 1.05, 0.65]}
            material={materials.face}
          >
            <sphereGeometry args={[0.15, 32, 24]} />
          </mesh>
          {([1, -1] as const).map((side) => (
            <group key={side} position={[side * 0.175, 0, 0]}>
              <mesh rotation={[0, 0, Math.PI / 2]} material={materials.joint}>
                <cylinderGeometry args={[0.042, 0.042, 0.03, 18]} />
              </mesh>
              <mesh
                position={[side * 0.018, 0, 0]}
                rotation={[0, Math.PI / 2, 0]}
                material={materials.accent}
              >
                <torusGeometry args={[0.026, 0.005, 10, 24]} />
              </mesh>
            </group>
          ))}
          {([
            { side: 1, eyeRef: leftEyeRef, pupilRef: leftPupilRef, index: 0 },
            { side: -1, eyeRef: rightEyeRef, pupilRef: rightPupilRef, index: 1 },
          ] as const).map(({ side, eyeRef, pupilRef, index }) => (
            <group key={side} position={[side * 0.062, 0.02, 0.168]}>
              <group ref={eyeRef}>
                <mesh material={materials.sclera}>
                  <sphereGeometry args={[0.032, 20, 20]} />
                </mesh>
                <mesh position={[0, 0, 0.027]} material={materials.iris}>
                  <circleGeometry args={[0.019, 24]} />
                </mesh>
                <mesh ref={pupilRef} position={[0, 0, 0.029]} material={materials.pupil}>
                  <circleGeometry args={[0.01, 20]} />
                </mesh>
              </group>
              <mesh
                ref={(element) => {
                  upperLids.current[index] = element;
                }}
                position={[0, 0.045, 0.026]}
                material={materials.face}
              >
                <boxGeometry args={[0.072, 0.035, 0.025]} />
              </mesh>
              <mesh
                ref={(element) => {
                  lowerLids.current[index] = element;
                }}
                position={[0, -0.045, 0.026]}
                material={materials.face}
              >
                <boxGeometry args={[0.072, 0.028, 0.025]} />
              </mesh>
              <mesh
                ref={(element) => {
                  brows.current[index] = element;
                }}
                position={[0, 0.072, 0.024]}
                material={materials.accent}
              >
                <boxGeometry args={[0.054, 0.011, 0.011]} />
              </mesh>
            </group>
          ))}
          <mesh position={[0, -0.012, 0.188]} material={materials.joint}>
            <capsuleGeometry args={[0.008, 0.024, 6, 10]} />
          </mesh>
          <group position={[0, 0, 0.182]}>
            <mesh ref={mouthRef} position={[0, -0.074, -0.008]} material={materials.pupil}>
              <circleGeometry args={[0.034, 24]} />
            </mesh>
            {lipXs.map((x, index) => (
              <group key={x}>
                <mesh
                  ref={(element) => {
                    upperLips.current[index] = element;
                  }}
                  position={[x, -0.068, 0]}
                  material={materials.lip}
                >
                  <sphereGeometry args={[0.0055, 10, 10]} />
                </mesh>
                <mesh
                  ref={(element) => {
                    lowerLips.current[index] = element;
                  }}
                  position={[x, -0.072, 0]}
                  material={materials.lip}
                >
                  <sphereGeometry args={[0.0055, 10, 10]} />
                </mesh>
              </group>
            ))}
          </group>
        </group>

        <group ref={leftShoulderRef} position={[0.255, 0.44, 0]}>
          <mesh material={materials.joint} castShadow>
            <sphereGeometry args={[0.062, 18, 18]} />
          </mesh>
          <mesh position={[0, -0.16, 0]} material={materials.armor} castShadow>
            <capsuleGeometry args={[0.048, 0.21, 10, 16]} />
          </mesh>
          <group ref={leftElbowRef} position={[0, -0.32, 0]}>
            <mesh material={materials.joint}>
              <sphereGeometry args={[0.046, 16, 16]} />
            </mesh>
            <mesh position={[0, -0.145, 0]} material={materials.armor} castShadow>
              <capsuleGeometry args={[0.04, 0.2, 10, 16]} />
            </mesh>
            <group ref={leftWristRef} position={[0, -0.29, 0]}>
              <ArticulatedHand
                side={1}
                curlRef={leftHandCurl}
                armorMat={materials.armor}
                jointMat={materials.joint}
                accentMat={materials.accent}
              />
            </group>
          </group>
        </group>

        <group ref={rightShoulderRef} position={[-0.255, 0.44, 0]}>
          <mesh material={materials.joint} castShadow>
            <sphereGeometry args={[0.062, 18, 18]} />
          </mesh>
          <mesh position={[0, -0.16, 0]} material={materials.armor} castShadow>
            <capsuleGeometry args={[0.048, 0.21, 10, 16]} />
          </mesh>
          <group ref={rightElbowRef} position={[0, -0.32, 0]}>
            <mesh material={materials.joint}>
              <sphereGeometry args={[0.046, 16, 16]} />
            </mesh>
            <mesh position={[0, -0.145, 0]} material={materials.armor} castShadow>
              <capsuleGeometry args={[0.04, 0.2, 10, 16]} />
            </mesh>
            <group ref={rightWristRef} position={[0, -0.29, 0]}>
              <ArticulatedHand
                side={-1}
                curlRef={rightHandCurl}
                armorMat={materials.armor}
                jointMat={materials.joint}
                accentMat={materials.accent}
              />
            </group>
          </group>
        </group>
      </group>
    </group>
  );
}
