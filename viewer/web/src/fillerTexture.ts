import * as THREE from "three";
import { api, recordTextureFileUrl, type RecordTexture } from "./api";

/**
 * Filler (наполнитель) texture for `<rec>_result.obj`, from
 * config/textures_napolnitel_config.json.
 *
 * Division of labour fixed by operation-3d-service (mesh_reconstruction.cpp):
 * the server bakes the DISPLACEMENT map into the relief itself (before the
 * boolean, so it is part of target_volume), and the client lays diffuse /
 * normal / roughness over the same world-space UV.
 */

type MapSlot = "diffuse" | "normal" | "roughness";

interface FillerTexture {
  /** Paths relative to data/ ("textures/<set>/<file>.jpg"). */
  maps: Partial<Record<MapSlot, string>>;
  repeatX: number;
  repeatY: number;
  /** DirectX-convention normal map (green channel flipped), e.g. *_nor_dx_4k.jpg. */
  normalDx: boolean;
}

const str = (v: unknown) => (typeof v === "string" && v ? v : undefined);

/** Texture of a record, picked exactly like resolve_displacement_params() on the
 * server (and the photo-to-volume preview): `napolnitel_texture` from the JSON,
 * else the config's `default`. `filler` plays no part in it. */
export function resolveFillerTexture(
  raw: Record<string, unknown>,
  cfg: Record<string, unknown>,
): { tex?: FillerTexture; error?: string } {
  const key = str(raw.napolnitel_texture) ?? str(cfg.default);
  if (!key) return { error: "В JSON нет napolnitel_texture, а в конфиге нет default." };
  const entry = cfg[key];
  if (!entry || typeof entry !== "object") return { error: `Текстуры «${key}» нет в textures_napolnitel_config.json.` };
  const e = entry as Record<string, unknown>;

  const maps: FillerTexture["maps"] = {
    diffuse: str(e.diffuse) ?? str(e.albedo) ?? str(e.basecolor),
    normal: str(e.normal),
    roughness: str(e.roughness),
  };
  return {
    tex: {
      maps,
      repeatX: Number(e.textureRepeatX) || 1,
      repeatY: Number(e.textureRepeatY) || 1,
      normalDx: /nor(mal)?_dx/i.test(maps.normal ?? ""),
    },
  };
}

interface FillerTile {
  x: number;
  y: number;
}

/** World size of one texture tile. The server writes it next to result.obj
 * (napolnitel XY-AABB / textureRepeat); older records lack it, and the mesh's
 * own XY-extent is the closest stand-in. */
export function fillerTile(raw: Record<string, unknown>, tex: FillerTexture, geom: THREE.BufferGeometry): FillerTile {
  const x = Number(raw.texture_tile_world_x), y = Number(raw.texture_tile_world_y);
  if (x > 0 && y > 0) return { x, y };
  if (!geom.boundingBox) geom.computeBoundingBox();
  const size = geom.boundingBox!.getSize(new THREE.Vector3());
  return { x: Math.max(size.x, 1e-6) / tex.repeatX, y: Math.max(size.y, 1e-6) / tex.repeatY };
}

/** World-space planar UV — the "[uv-sync]" contract of mesh_reconstruction.cpp:
 * u = x / tile_x, v = y / tile_y, in the frame the displacement was sampled in.
 * A result yawed 180° afterwards (direction_yaw_applied) is un-yawed first.
 * three's default texture flipY puts v = 0 at the image bottom, which is how the
 * server reads the displacement map — so diffuse texels land on their bumps. */
export function setWorldUv(geom: THREE.BufferGeometry, tile: FillerTile, yawed: boolean): void {
  const pos = geom.getAttribute("position") as THREE.BufferAttribute;
  const s = yawed ? -1 : 1;
  const uv = new Float32Array(pos.count * 2);
  for (let i = 0; i < pos.count; i++) {
    uv[2 * i] = (s * pos.getX(i)) / tile.x;
    uv[2 * i + 1] = (s * pos.getY(i)) / tile.y;
  }
  geom.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
}

// Texture sets are static assets shared by every record — load each file once.
const textures = new Map<string, Promise<THREE.Texture>>();
const loader = new THREE.TextureLoader();

function loadTexture(path: string, srgb: boolean): Promise<THREE.Texture> {
  return loadTextureUrl(api.downloadTextureUrl(path), srgb);
}

function loadTextureUrl(url: string, srgb: boolean): Promise<THREE.Texture> {
  const key = `${url}|${srgb ? "srgb" : "linear"}`;
  let p = textures.get(key);
  if (!p) {
    p = loader.loadAsync(url).then((t) => {
      t.wrapS = t.wrapT = THREE.RepeatWrapping;
      t.anisotropy = 8;
      if (srgb) t.colorSpace = THREE.SRGBColorSpace;
      return t;
    });
    p.catch(() => textures.delete(key)); // let a later attempt retry
    textures.set(key, p);
  }
  return p;
}

/** PBR material from the colour maps of the set. Missing or failed maps are
 * reported, not fatal: whatever loaded is still applied. */
export async function buildFillerMaterial(
  tex: FillerTexture,
): Promise<{ material: THREE.MeshStandardMaterial; loaded: MapSlot[]; failed: MapSlot[] }> {
  const slots = [
    ["diffuse", "map", true],
    ["normal", "normalMap", false],
    ["roughness", "roughnessMap", false],
  ] as const;
  const material = new THREE.MeshStandardMaterial({ metalness: 0, roughness: 0.9, side: THREE.DoubleSide });
  const loaded: MapSlot[] = [];
  const failed: MapSlot[] = [];
  const results = await Promise.allSettled(
    slots.map(([slot, , srgb]) => (tex.maps[slot] ? loadTexture(tex.maps[slot]!, srgb) : Promise.resolve(null))),
  );
  results.forEach((r, i) => {
    const [slot, prop] = slots[i];
    if (r.status === "rejected") failed.push(slot);
    else if (r.value) {
      material[prop] = r.value;
      loaded.push(slot);
    }
  });
  if (!material.map) material.color.set(0x9a8a74); // earthy fallback instead of the layer's lilac
  if (material.roughnessMap) material.roughness = 1; // the map is a multiplier
  if (tex.normalDx) material.normalScale.set(1, -1);
  return { material, loaded, failed };
}

// ---- Photo texture of a record (DeepBump maps, see RecordTexture) ------------

const AXIS_INDEX = { x: 0, y: 1 } as const;

/** u/v ∈ [0,1] of a model-space point under the record's "bbox" projection —
 * Blender's Generated coordinates: one copy of the image over the XY-extent,
 * each texture axis running along a (possibly negated) model axis. */
function bboxProjector(proj: RecordTexture["projection"], box: THREE.Box3) {
  const axis = (a: string) => {
    const i = AXIS_INDEX[a.replace("-", "") as "x" | "y"];
    const min = box.min.getComponent(i), size = Math.max(box.max.getComponent(i) - min, 1e-6);
    return a.startsWith("-") ? (p: ArrayLike<number>, o: number) => 1 - (p[o + i] - min) / size
                             : (p: ArrayLike<number>, o: number) => (p[o + i] - min) / size;
  };
  return { u: axis(proj.u_axis), v: axis(proj.v_axis) };
}

/** Box of a position buffer (millions of vertices — no per-vertex objects). */
function xyBox(pos: Float32Array): THREE.Box3 {
  const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < pos.length; i += 3) {
    for (let k = 0; k < 3; k++) {
      const c = pos[i + k];
      if (c < min[k]) min[k] = c;
      if (c > max[k]) max[k] = c;
    }
  }
  return new THREE.Box3(new THREE.Vector3(...min), new THREE.Vector3(...max));
}

export function setBboxUv(geom: THREE.BufferGeometry, proj: RecordTexture["projection"]): void {
  const pos = geom.getAttribute("position").array as Float32Array;
  const { u, v } = bboxProjector(proj, xyBox(pos));
  const uv = new Float32Array((pos.length / 3) * 2);
  for (let o = 0, k = 0; o < pos.length; o += 3, k += 2) {
    uv[k] = u(pos, o);
    uv[k + 1] = v(pos, o);
  }
  geom.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
}

/** Reflect the textured cargo across the width of its model-space bounding box. */
export function photoMirrorX(geom: THREE.BufferGeometry): THREE.Matrix4 {
  if (!geom.boundingBox) geom.computeBoundingBox();
  const { min, max } = geom.boundingBox!;
  return new THREE.Matrix4().makeScale(-1, 1, 1).setPosition(min.x + max.x, 0, 0);
}

export async function buildPhotoMaterial(
  tex: RecordTexture,
): Promise<{ material: THREE.MeshStandardMaterial; loaded: string[]; failed: string[] }> {
  const material = new THREE.MeshStandardMaterial({
    roughness: tex.roughness ?? 0.9,
    metalness: tex.metalness ?? 0,
    side: THREE.DoubleSide,
  });
  const loaded: string[] = [];
  const failed: string[] = [];
  const slots = [["color", "map", true], ["normal", "normalMap", false], ["ao", "aoMap", false]] as const;
  await Promise.all(slots.map(async ([slot, prop, srgb]) => {
    const file = tex.maps[slot];
    if (!file) return;
    try {
      const t = await loadTextureUrl(recordTextureFileUrl(tex, file), srgb);
      t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping; // one copy over the box, no tiling
      t.needsUpdate = true;
      material[prop] = t;
      loaded.push(slot);
    } catch {
      failed.push(slot);
    }
  }));
  const s = tex.normal_strength ?? 1;
  material.normalScale.set(s, s);
  material.color.setScalar(tex.color_gain ?? 1);
  return { material, loaded, failed };
}

export interface HeightMap { w: number; h: number; data: Uint8ClampedArray }

const heightMaps = new Map<string, Promise<HeightMap>>();

/** Height map pixels for CPU displacement — raw values, no colour management. */
export function loadHeightMap(url: string): Promise<HeightMap> {
  let p = heightMaps.get(url);
  if (!p) {
    p = (async () => {
      const r = await fetch(url);
      if (!r.ok) throw new Error(`height map: HTTP ${r.status}`);
      const bmp = await createImageBitmap(await r.blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
      const c = document.createElement("canvas");
      c.width = bmp.width;
      c.height = bmp.height;
      const ctx = c.getContext("2d", { willReadFrequently: true })!;
      ctx.drawImage(bmp, 0, 0);
      bmp.close();
      return { w: c.width, h: c.height, data: ctx.getImageData(0, 0, c.width, c.height).data };
    })();
    p.catch(() => heightMaps.delete(url));
    heightMaps.set(url, p);
  }
  return p;
}

/** Ramp (m) above the load's floor over which displacement fades in: the
 * bottom of result.obj sits on the body floor and must not move. */
const FLOOR_RAMP = 0.3;

/** Blender's Displacement node, Object Space: z += (h − midlevel)·scale, with h
 * sampled bilinearly at the vertex's bbox UV. Pure function of position, so
 * every copy of a shared vertex in the non-indexed mesh moves alike — no cracks.
 * Writes into `geom` from the untouched `base` positions. */
export function displaceRelief(
  geom: THREE.BufferGeometry,
  base: Float32Array,
  hm: HeightMap,
  proj: RecordTexture["projection"],
  midlevel: number,
  scale: number,
): void {
  const box = xyBox(base);
  const { u, v } = bboxProjector(proj, box);
  const zFloor = box.min.z;
  const out = geom.getAttribute("position") as THREE.BufferAttribute;
  const arr = out.array as Float32Array;
  const { w, h, data } = hm;
  const px = (x: number, y: number) => data[(y * w + x) * 4] / 255;
  for (let o = 0; o < base.length; o += 3) {
    arr[o] = base[o];
    arr[o + 1] = base[o + 1];
    const z = base[o + 2];
    const t = Math.min(Math.max((z - zFloor) / FLOOR_RAMP, 0), 1);
    if (t === 0) { arr[o + 2] = z; continue; }
    // image row 0 is the top, v = 1 (texture flipY)
    const fx = Math.min(Math.max(u(base, o), 0), 1) * (w - 1);
    const fy = (1 - Math.min(Math.max(v(base, o), 0), 1)) * (h - 1);
    const x0 = Math.floor(fx), y0 = Math.floor(fy);
    const x1 = Math.min(x0 + 1, w - 1), y1 = Math.min(y0 + 1, h - 1);
    const ax = fx - x0, ay = fy - y0;
    const hv = (px(x0, y0) * (1 - ax) + px(x1, y0) * ax) * (1 - ay) + (px(x0, y1) * (1 - ax) + px(x1, y1) * ax) * ay;
    arr[o + 2] = z + t * t * (3 - 2 * t) * (hv - midlevel) * scale;
  }
  out.needsUpdate = true;
  geom.computeVertexNormals();
  geom.computeBoundingBox();
  geom.computeBoundingSphere();
}
