import { useLayoutEffect } from "react";
import { Canvas, useThree } from "@react-three/fiber";
import { SomaAvatar, type SomaAvatarState } from "./SomaAvatar";

interface AvatarCanvasProps {
  avatarState?: SomaAvatarState;
  className?: string;
}

function AimAvatarCamera() {
  const camera = useThree((state) => state.camera);

  useLayoutEffect(() => {
    camera.position.set(0, 1, 3.8);
    camera.lookAt(0, 1, 0);
    camera.updateMatrixWorld();
  }, [camera]);

  return null;
}

export function AvatarCanvas({
  avatarState,
  className = "avatar-canvas",
}: AvatarCanvasProps) {
  return (
    <div className={className}>
      <Canvas
        dpr={1}
        gl={{ antialias: false, powerPreference: "high-performance" }}
        camera={{ position: [0, 1, 3.8], fov: 36 }}
      >
        <AimAvatarCamera />
        <color attach="background" args={["#020617"]} />
        <ambientLight intensity={0.55} />
        <directionalLight
          position={[3, 5, 4]}
          intensity={1.6}
        />

        <SomaAvatar state={avatarState} />
        <mesh
          position={[0, 0.008, 0]}
          rotation={[-Math.PI / 2, 0, 0]}
          scale={[1.3, 1, 0.55]}
        >
          <circleGeometry args={[0.48, 32]} />
          <meshBasicMaterial
            color="#000000"
            transparent
            opacity={0.3}
            depthWrite={false}
          />
        </mesh>
      </Canvas>
    </div>
  );
}
