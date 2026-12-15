import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { api, recordTextureFileUrl, type RecordMeta } from "./api";
import { loadReferenceModel } from "./GltfLoader";
import { loadObj } from "./ObjLoader";
import {
  buildFillerMaterial, buildPhotoMaterial, displaceRelief, fillerTile, loadHeightMap,
  photoMirrorX, resolveFillerTexture, setBboxUv, setWorldUv,
} from "./fillerTexture";

type Mode = "standard" | "photo";
type Cargo = Awaited<ReturnType<typeof loadObj>>;

async function loadTruck(meta: RecordMeta): Promise<THREE.Object3D> {
  const models = await api.models();
  const cfg = [meta.model, meta.detected_model, meta.client_model]
    .filter((name): name is string => typeof name === "string" && name.trim() !== "")
    .map((name) => models[name] ?? Object.values(models).find((model) =>
      typeof model?.model === "string" && model.model.toLowerCase() === name.trim().toLowerCase()))
    .find((model) => typeof model?.cuzov === "string" && model.cuzov);
  if (!cfg?.cuzov) throw new Error("Для записи не найдена 3D-модель самосвала.");
  return loadReferenceModel(cfg.cuzov);
}

async function loadCargo(id: string, meta: RecordMeta, mode: Mode): Promise<Cargo> {
  if (mode === "photo") {
    const photo = await api.recordTexture(id);
    if (!photo) throw new Error(`У записи ${id} пока нет готовой фототекстуры. Доступен режим standard.`);
    const [mesh, { material, loaded }] = await Promise.all([
      fetchCargo(meta),
      buildPhotoMaterial(photo),
    ]);
    if (!loaded.includes("color")) throw new Error("API не отдал цветовую карту фототекстуры.");
    setBboxUv(mesh.geometry, photo.projection);
    const heightFile = photo.maps.detail_height ?? photo.maps.height;
    if (photo.displacement && heightFile && photo.displacement.scale !== 0) {
      const { scale, midlevel } = photo.displacement;
      const base = mesh.geometry.getAttribute("position").array as Float32Array;
      const height = await loadHeightMap(recordTextureFileUrl(photo, heightFile));
      displaceRelief(mesh.geometry, base.slice(), height, photo.projection, midlevel, scale);
    }
    mesh.material.dispose();
    mesh.material = material;
    if (photo.mesh_transform?.mirror_x) mesh.applyMatrix4(photoMirrorX(mesh.geometry));
    return mesh;
  }

  const [mesh, textures] = await Promise.all([fetchCargo(meta), api.textures()]);
  const { tex, error } = resolveFillerTexture(meta, textures);
  if (!tex) throw new Error(error ?? "API не отдал конфигурацию стандартной текстуры.");
  const { material, loaded } = await buildFillerMaterial(tex);
  if (!loaded.includes("diffuse")) throw new Error("API не отдал цветовую карту стандартной текстуры.");
  const tile = fillerTile(meta, tex, mesh.geometry);
  const yaw = meta.direction_yaw_applied;
  setWorldUv(mesh.geometry, tile, yaw === true || (typeof yaw === "string" && yaw.toLowerCase() === "true"));
  mesh.material.dispose();
  mesh.material = material;
  return mesh;
}

function fetchCargo(meta: RecordMeta): Promise<Cargo> {
  return loadObj(api.resultUrl(meta.result_obj));
}

function showTruck(truck: THREE.Object3D, cargo: Cargo): void {
  const stage = new THREE.Group();
  stage.add(truck, cargo);
  const bounds = new THREE.Box3().setFromObject(stage);
  const sphere = bounds.getBoundingSphere(new THREE.Sphere());
  if (!Number.isFinite(sphere.radius) || sphere.radius <= 0 ||
      cargo.geometry.getAttribute("position").count === 0) {
    throw new Error("API вернул пустую геометрию модели или груза.");
  }

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xdce1e6);
  scene.add(stage);

  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.toneMapping = THREE.NeutralToneMapping;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.shadowMap.autoUpdate = false;
  renderer.shadowMap.needsUpdate = true;

  const pmrem = new THREE.PMREMGenerator(renderer);
  const room = new RoomEnvironment();
  scene.environment = pmrem.fromScene(room, 0.05).texture;
  scene.environmentIntensity = 0.55;
  room.dispose();
  pmrem.dispose();

  const sun = new THREE.DirectionalLight(0xfff4e3, 2.8);
  sun.position.copy(sphere.center).addScaledVector(new THREE.Vector3(-0.7, -0.5, 1), sphere.radius * 2);
  sun.target.position.copy(sphere.center);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  const shadowSize = sphere.radius;
  Object.assign(sun.shadow.camera, {
    left: -shadowSize, right: shadowSize, top: shadowSize, bottom: -shadowSize,
    near: 0.1, far: shadowSize * 5,
  });
  sun.shadow.camera.updateProjectionMatrix();
  sun.shadow.normalBias = 0.015;
  scene.add(sun, sun.target, new THREE.HemisphereLight(0xf1f6ff, 0x727780, 0.9));
  stage.traverse((object) => {
    if (!(object instanceof THREE.Mesh)) return;
    const materials = Array.isArray(object.material) ? object.material : [object.material];
    object.castShadow = materials.some((material) => !material.transparent);
    object.receiveShadow = true;
  });

  const camera = new THREE.PerspectiveCamera(37, 1, 0.03, sphere.radius * 16);
  camera.up.set(0, 0, 1);
  const direction = new THREE.Vector3(1, -0.75, 0.78).normalize();
  const verticalHalf = THREE.MathUtils.degToRad(camera.fov) / 2;
  const horizontalHalf = Math.atan(Math.tan(verticalHalf) * window.innerWidth / window.innerHeight);
  const distance = sphere.radius / Math.sin(Math.min(verticalHalf, horizontalHalf)) * 1.07;
  camera.position.copy(sphere.center).addScaledVector(direction, distance);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.copy(sphere.center);
  controls.minDistance = Math.max(sphere.radius * 0.06, 0.12);
  controls.maxDistance = Math.max(distance * 1.5, sphere.radius * 8);
  camera.far = controls.maxDistance + sphere.radius * 4;
  controls.update();

  const draw = () => renderer.render(scene, camera);
  const resize = () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
    draw();
  };
  controls.addEventListener("change", draw);
  window.addEventListener("resize", resize);
  document.body.append(renderer.domElement);
  resize();
}

function report(ok: boolean, message: string): Promise<Response> {
  return fetch("/viewer-status", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ok, message }),
  });
}

async function main(): Promise<void> {
  const params = new URLSearchParams(location.search);
  const record = params.get("record");
  const mode = params.get("mode");
  if (!record || (mode !== "standard" && mode !== "photo")) {
    throw new Error("Запустите viewer.cmd с UUID записи и режимом standard или photo.");
  }
  const { id, raw } = await api.record(record);
  const [truck, cargo] = await Promise.all([loadTruck(raw), loadCargo(id, raw, mode)]);
  showTruck(truck, cargo);
  await report(true, `Открыта запись ${id} [${mode}].`);
}

main().catch((error: unknown) => {
  const message = error instanceof Error ? error.message : String(error);
  console.error(error);
  return report(false, message);
});
