import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { DRACOLoader } from "three/examples/jsm/loaders/DRACOLoader.js";
import { api } from "./api";

const TEX_SLOTS = ["map", "normalMap", "roughnessMap", "metalnessMap", "specularIntensityMap", "specularColorMap"] as const;

/** The exports' own materials, made to read like a photo: sharper textures at
 * grazing angles, and see-through glass — body_builder exports the glass as an
 * opaque white material in almost every model. */
function prepareTexturedMaterials(root: THREE.Object3D): void {
  root.traverse((obj) => {
    if (!(obj instanceof THREE.Mesh)) return;
    const mats: THREE.MeshStandardMaterial[] = Array.isArray(obj.material) ? obj.material : [obj.material];
    for (const m of mats) {
      for (const slot of TEX_SLOTS) {
        const t = (m as THREE.MeshPhysicalMaterial)[slot];
        if (t) t.anisotropy = 8;
      }
      if (/glass/i.test(m.name)) {
        m.map = null;
        m.color.set(0x7d8892);
        m.roughness = 0.05;
        m.roughnessMap = null;
        m.metalness = 0;
        m.transparent = true;
        m.opacity = 0.32;
        m.depthWrite = false;
        m.needsUpdate = true;
      }
    }
  });
}

/** The BAM filename gives the stem of the complete truck's WEB export. */
export async function loadReferenceModel(bamPath: string): Promise<THREE.Object3D> {
  const parts = bamPath.split("/");
  const dir = parts[1];
  const bamFile = parts[parts.length - 1];
  const base = bamFile
    .replace(/\.bam$/i, "")
    .replace(/-(?:Cuzov|Napolnitel|Other)$/i, "");
  const decoder = new DRACOLoader().setDecoderPath("/draco/").setWorkerLimit(2);
  const loader = new GLTFLoader().setDRACOLoader(decoder);
  try {
    const { scene } = await loader.loadAsync(api.modelFilesUrl(`${dir}/WEB/${base}.gltf`));
    prepareTexturedMaterials(scene);
    // GLTF is Y-up, while result.obj and the OP3D camera use Z-up.
    const zUp = new THREE.Group();
    zUp.add(scene);
    zUp.rotation.x = Math.PI / 2;
    return zUp;
  } finally {
    decoder.dispose();
  }
}
