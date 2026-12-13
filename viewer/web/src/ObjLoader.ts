import * as THREE from "three";

/** Minimal wavefront OBJ loader — vertices + triangular faces only. */
export async function loadObj(
  url: string, color = 0x8b949e,
): Promise<THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`OBJ ${url}: HTTP ${r.status}`);
  const text = await r.text();
  const vs: number[] = [];
  const ns: number[] = [];
  const positions: number[] = [];
  const normals: number[] = [];
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line || line.startsWith("#")) continue;
    const parts = line.split(/\s+/);
    if (parts[0] === "v") {
      vs.push(+parts[1], +parts[2], +parts[3]);
    } else if (parts[0] === "vn") {
      ns.push(+parts[1], +parts[2], +parts[3]);
    } else if (parts[0] === "f") {
      const face = parts.slice(1).map((tok) => {
        const bits = tok.split("/");
        return { v: +bits[0], n: bits.length > 2 ? +bits[2] : 0 };
      });
      // triangulate n-gons as a fan
      for (let i = 1; i < face.length - 1; i++) {
        for (const idx of [0, i, i + 1]) {
          const vi = (face[idx].v - 1) * 3;
          positions.push(vs[vi], vs[vi + 1], vs[vi + 2]);
          if (face[idx].n && ns.length) {
            const ni = (face[idx].n - 1) * 3;
            normals.push(ns[ni], ns[ni + 1], ns[ni + 2]);
          }
        }
      }
    }
  }
  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(positions), 3));
  if (normals.length === positions.length) {
    geom.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(normals), 3));
  } else {
    geom.computeVertexNormals();
  }
  geom.computeBoundingBox();
  const material = new THREE.MeshStandardMaterial({
    color,
    metalness: 0.05,
    roughness: 0.85,
    side: THREE.DoubleSide,
    flatShading: true,
  });
  return new THREE.Mesh(geom, material);
}
