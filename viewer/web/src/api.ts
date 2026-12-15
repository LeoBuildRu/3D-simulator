export interface RecordMeta extends Record<string, unknown> {
  result_obj: string;
}

export interface RecordTexture {
  maps: { color: string; normal?: string; height?: string; detail_height?: string; ao?: string };
  projection: { mode: "bbox"; u_axis: "x" | "-x" | "y" | "-y"; v_axis: "x" | "-x" | "y" | "-y" };
  mesh_transform?: { mirror_x: boolean };
  normal_strength?: number;
  roughness?: number;
  metalness?: number;
  color_gain?: number;
  displacement?: { midlevel: number; scale: number };
  base_url: string;
  version: number;
}

interface ModelConfig {
  model?: string;
  cuzov?: string;
}

async function decode<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const body = await response.json().catch(() => undefined);
    throw new Error(body?.detail ?? `Ошибка API. HTTP ${response.status}.`);
  }
  return response.json();
}

async function get<T>(path: string): Promise<T> {
  return decode(await fetch(`/api${path}`));
}

export const recordTextureFileUrl = (texture: RecordTexture, file: string) =>
  `${texture.base_url}${encodeURIComponent(file)}?v=${texture.version}`;

export const api = {
  record: (id: string) => get<{ id: string; raw: RecordMeta }>(`/viewer/record/${encodeURIComponent(id)}`),
  models: () => get<Record<string, ModelConfig>>("/models"),
  textures: () => get<Record<string, unknown>>("/textures"),
  async recordTexture(id: string): Promise<RecordTexture | null> {
    const response = await fetch(`/api/record-texture/${encodeURIComponent(id)}`);
    return response.status === 404 ? null : decode(response);
  },
  resultUrl: (name: string) => `/api/result/${encodeURIComponent(name)}`,
  downloadTextureUrl: (path: string) => `/api/download/texture?path=${encodeURIComponent(path)}`,
  modelFilesUrl: (path: string) => `/api/model_files/${path.split("/").map(encodeURIComponent).join("/")}`,
};
