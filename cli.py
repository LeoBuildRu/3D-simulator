#!/usr/bin/env python
"""CLI для генерации датасетов без Qt-интерфейса.

Пример:
    python cli.py --model FAW-J6-8x4-tall --preset 2 --mode seg-random-bg-cloth -n 5

ПОЧЕМУ ОТДЕЛЬНЫЙ ВХОД, А НЕ КНОПКА В UI
---------------------------------------
Генерация датасета через Qt-окно ломалась структурно, по трём независимым
причинам — и все три здесь отсутствуют по построению:

1) ОКНО PANDA ВСТРОЕНО ДОЧЕРНИМ HWND В QT-ВИДЖЕТ (main_window: winId() +
   SetWindowPos). Чтение такого окна через win.getScreenshot() возвращает не
   GL-поверхность, а ПИКСЕЛИ РАБОЧЕГО СТОЛА под областью окна — отсюда
   «захватывает GitHub, VSCode, проводник — что угодно, кроме сцены».
   Здесь окно создаётся БЕЗ родителя (parent_hwnd=0) — обычное top-level окно
   Panda, чтение которого корректно (проверено тестами).

2) RECURSIVE poll(). В UI кадры гонит QTimer -> taskMgr.step(), а датасетный
   цикл внутри себя звал QApplication.processEvents(), который повторно
   входил в тот же taskMgr.step(). Panda ругалась «Ignoring recursive poll()
   within another task» и ПРОПУСКАЛА кадр — сцена переставала обновляться.
   Здесь Qt нет вообще: кадры гонит только наш цикл, ровно в одном месте,
   рекурсия невозможна.

3) Никаких QTimer'ов, дёргающих сцену параллельно съёмке (depth-overlay,
   телеметрия, color-mirror).

Итог: тот же код рендера (RendererUtils.save_single_render), но в среде, где
захват кадра достоверен.
"""

import argparse
import os
import random
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Консоль Windows по умолчанию cp1251 — русские сообщения превращаются в
# мусор. Переключаем потоки на UTF-8 (Python 3.7+).
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Режимы датасета: имя -> флаги, которые уходят в save_single_render.
DATASET_MODES = {
    "seg": dict(dataset_type="segmentation",
                random_background=False, cloth=False),
    "seg-bg": dict(dataset_type="segmentation",
                   random_background=True, cloth=False),
    "seg-cloth": dict(dataset_type="segmentation",
                      random_background=False, cloth=True),
    # то, что просили: случайная сегментация + случайный фон + ткань
    "seg-random-bg-cloth": dict(dataset_type="segmentation",
                                random_background=True, cloth=True),
    "depth": dict(dataset_type="depth",
                  random_background=False, cloth=False),
}

# Рамки случайной вариации позы камеры — те же, что в UI-датасете
# (_run_random_seg_dataset), чтобы выборки были сопоставимы.
OFFSET_M = 0.05
ANG_DEG = 10.0

# Стационарная установка — та же поза, что у режима «Стационарная камера» в UI
# (MainWindow._STATIONARY_*). Поза мировая: все кузова стоят в начале
# координат, поэтому вид одинаково годится для любой модели.
STATIONARY_POS = (1.0, 1.1, 8.0)
STATIONARY_HPR = (-627.9, -74.1, 0.0)
STATIONARY_FOV = 100.0

# Дневное окно освещения — как MainWindow._DATASET_DAY_WINDOW (10:00–16:00).
DAY_WINDOW = (600, 960)


def log(msg):
    print(f"[cli] {msg}", flush=True)


# ----------------------------------------------------------------------
# Перечисление доступных моделей / пресетов (для --list)
# ----------------------------------------------------------------------
def list_models():
    from src.ui.panel_data import load_model_sets
    return load_model_sets()


def load_camera_presets():
    import json
    path = os.path.join(PROJECT_ROOT, "presets", "camera_presets.json")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("presets", [])


def do_list():
    print("\nМодели (--model <ключ>):")
    for key, display in list_models():
        print(f"  {key:<45} {display}")

    print("\nКамерные пресеты (--preset <N>, нумерация с 1):")
    for i, p in enumerate(load_camera_presets(), start=1):
        if not p:
            print(f"  {i}: <пусто>")
            continue
        pos = p.get("pos", [])
        fov = p.get("fov")
        pos_s = ", ".join(f"{v:.2f}" for v in pos) if pos else "?"
        print(f"  {i}: pos=({pos_s}) fov={fov} model={p.get('model')}")

    print("\nРежимы датасета (--mode):")
    for name, flags in DATASET_MODES.items():
        print(f"  {name:<22} {flags}")

    from src.rendering import lidar_presets
    print("\nЛидар (--lidar <пресет>, облако .ply рядом с кадром):")
    print(f"  {'config':<22} раздел lidar из config/dataset.json (как в UI)")
    for name in lidar_presets.PRESET_ORDER[1:]:
        print(f"  {name:<22} {lidar_presets.preset_title(name)}")
    print()


def lidar_settings_for(choice):
    """Настройки лидара для --lidar: пресет поверх конфига UI или сам
    конфиг. Вывод (система координат, цвет, двоичный ply) берётся из
    конфига — пресет описывает сенсор, а не формат файла."""
    from src.rendering import lidar_presets
    from src.ui import dataset_config
    base = dict(dataset_config.load().get("lidar") or {})
    if choice == "config":
        return base
    return lidar_presets.apply_preset(base, choice)


# ----------------------------------------------------------------------
# Запуск приложения БЕЗ Qt
# ----------------------------------------------------------------------
def build_app(graphics_preset, size):
    """Создать MyApp с СОБСТВЕННЫМ top-level окном (parent_hwnd=0).

    Именно отсутствие родительского HWND делает захват кадра достоверным —
    см. заголовок модуля, пункт (1).
    """
    import main as main_module

    # Активный сервер берём ИЗ КОНФИГА, как это делает main.main(). Значения по
    # умолчанию в MyApp (порт 9998) указывают на другой сервис — с ними все
    # запросы моделей/текстур возвращают 503, модель не скачивается и
    # perform_AABB_plane падает.
    tls_host, tls_port = main_module.load_tls_config(main_module.base_path)
    log(f"сервер: {tls_host}:{tls_port}")

    w, h = size
    app = main_module.MyApp(
        parent_hwnd=0,                 # 0 => окно верхнего уровня, не встроенное
        init_size=(w, h),
        tls_host=tls_host,
        tls_port=tls_port,
        graphics_preset=graphics_preset,
    )

    # Текстурные наборы: тот же путь, что и в main.main().
    app.texture_sets = {}
    try:
        from src.ui import panel_data as _panel_data
        tex_cfg = app.tls_client.get_textures_config()
        if isinstance(tex_cfg, dict) and tex_cfg:
            app.texture_sets = tex_cfg
            _panel_data.set_texture_sets_cache(tex_cfg)
            log(f"текстурные наборы с сервера: {len(tex_cfg)}")
    except Exception as exc:
        log(f"текстурные наборы недоступны: {exc}")

    return app


def step(app, frames):
    """Прогнать N РЕАЛЬНЫХ кадров. Единственное место в CLI, где крутится
    taskMgr — поэтому рекурсивный poll() невозможен."""
    for _ in range(max(1, int(frames))):
        app.taskMgr.step()


def wait_ready(app, seconds=20.0):
    """Дождаться, пока поднимутся отложенные подсистемы.

    depth_renderer создаётся через taskMgr.do_method_later(0.5) — без реальных
    кадров он не появится никогда, а save_single_render его требует.
    """
    start = time.perf_counter()
    while time.perf_counter() - start < seconds:
        step(app, 10)
        if getattr(app, "depth_renderer", None) is not None:
            log(f"подсистемы готовы за {time.perf_counter() - start:.1f} c")
            return True
    log("ВНИМАНИЕ: depth_renderer не поднялся за отведённое время")
    return False


# ----------------------------------------------------------------------
# Сборка сцены (порт _on_run_simulation без Qt)
# ----------------------------------------------------------------------
def build_scene(app, model_key, texture_key, target_volume):
    """Загрузить модель, задать объём/текстуру, построить наполнение.

    Возвращает True, если наполнение реально сгенерировано.
    """
    from src.ui.panel_data import (get_model_set_config,
                                   get_texture_set_config)

    cfg = get_model_set_config(model_key)
    if not cfg:
        log(f"ОШИБКА: модель '{model_key}' не найдена в конфиге")
        return False

    if not app.cache_and_load_model_set(model_key, cfg):
        log("ОШИБКА: cache_and_load_model_set вернул False")
        return False

    app.Target_Volume = float(target_volume)

    # Что РЕАЛЬНО применено — уходит в метаданные. Писать запрошенный ключ
    # нельзя: при откате на локальный набор он бы врал о содержимом кадра.
    app._cli_texture_applied = None
    applied_tex = False
    if texture_key:
        tex_cfg = get_texture_set_config(str(texture_key))
        if tex_cfg:
            try:
                materialized = _materialize_textures(app, tex_cfg)
                # Принимаем серверный набор, только если диффуз реально лежит
                # на диске — иначе loadTexture упадёт внутри генератора.
                # sand_4k и подобные описаны ключом albedo — set_texture_set
                # сам переложит его в diffuse.
                diffuse = (materialized.get("diffuse")
                           or materialized.get("albedo"))
                if diffuse and os.path.exists(diffuse):
                    app.current_texture_set_raw = dict(tex_cfg)
                    app.set_texture_set(materialized)
                    app._cli_texture_applied = f"server:{texture_key}"
                    applied_tex = True
                else:
                    log(f"серверный набор '{texture_key}' неполон "
                        f"(нет диффуза на диске)")
            except Exception as exc:
                log(f"текстурный набор не применён: {exc}")

    if not applied_tex:
        local = find_local_texture_set()
        if local:
            local_dir = local.pop("_local_dir")
            log(f"использую локальный набор текстур: assets/textures/{local_dir}")
            try:
                app.set_texture_set(local)
                app._cli_texture_applied = f"local:{local_dir}"
                applied_tex = True
            except Exception as exc:
                log(f"локальный набор не применён: {exc}")
        else:
            log("ВНИМАНИЕ: подходящий набор текстур не найден")

    if target_volume <= 0.0:
        # Пустой кузов — как в MainWindow._on_run_simulation: объём 0 сервер
        # понимает как «не задан», поэтому снимаем меш наполнения сами.
        gen = getattr(app, "perlin_generator", None)
        if gen is None or not hasattr(gen, "clear_fill_mesh"):
            log("ОШИБКА: perlin_generator не подключён — пустой кузов не снять")
            return False
        gen.clear_fill_mesh()
        gen.hide_napolnitel_proxy()
        gp = getattr(app, "ground_plane", None)
        if gp is not None and not gp.is_empty():
            gp.hide()
        return True

    try:
        app.create_ground_plane()
        if hasattr(app, "current_ground_plane_z"):
            app.ground_plane.setPos(0, 0, app.current_ground_plane_z)
    except Exception as exc:
        log(f"create_ground_plane: {exc}")

    if not app.perform_AABB_plane():
        log("ОШИБКА: perform_AABB_plane вернул False")
        return False

    app.Perlin_Seed = random.randint(0, 10_000_000)
    gen = getattr(app, "perlin_generator", None)
    if gen is None or not gen.generate_perlin_mesh_from_csg():
        log("ОШИБКА: генерация наполнения не удалась")
        return False

    return True


def _materialize_textures(app, tex_cfg):
    """Подменить относительные пути текстур на локальные (порт
    MainWindow._materialize_texture_set, без Qt)."""
    from src.ui.panel_data import TEXTURE_PATH_KEYS, ensure_texture_cached
    out = dict(tex_cfg)
    tls = getattr(app, "tls_client", None)
    missing = 0
    for key in TEXTURE_PATH_KEYS:
        val = tex_cfg.get(key)
        if not isinstance(val, str) or not val:
            continue
        local = ensure_texture_cached(tls, val)
        if local:
            out[key] = local
        else:
            missing += 1
    if missing:
        log(f"с сервера не скачалось текстур: {missing}")
    return out


# Локальные наборы текстур из assets/textures — страховка на случай, когда
# серверные файлы недоступны (404/503). Без валидного набора генерация
# наполнения падает на loadTexture, т.к. дефолт MyApp ссылается на
# assets/textures/stones_8k, которого в репозитории нет.
_LOCAL_TEX_SUFFIXES = {
    "diffuse":      ("_diff_", "_albedo", "_basecolor"),
    "normal":       ("_nor_dx_", "_nor_gl_", "_normal"),
    "displacement": ("_disp_", "_height"),
    "roughness":    ("_rough_",),
}


def find_local_texture_set():
    """Собрать набор текстур из assets/textures/<dir>. None, если нет полного."""
    tex_root = os.path.join(PROJECT_ROOT, "assets", "textures")
    if not os.path.isdir(tex_root):
        return None
    for entry in sorted(os.listdir(tex_root)):
        d = os.path.join(tex_root, entry)
        if not os.path.isdir(d):
            continue
        try:
            files = os.listdir(d)
        except OSError:
            continue
        found = {}
        for slot, suffixes in _LOCAL_TEX_SUFFIXES.items():
            for f in sorted(files):
                low = f.lower()
                if low.endswith((".jpg", ".png", ".jpeg")) and \
                        any(s in low for s in suffixes):
                    found[slot] = os.path.join(d, f)
                    break
        # diffuse — минимально необходимое; остальное желательно.
        if "diffuse" in found and len(found) >= 3:
            cfg = dict(app_defaults_texture_params())
            cfg.update(found)
            cfg["_local_dir"] = entry
            return cfg
    return None


def app_defaults_texture_params():
    """Числовые параметры набора (тайлинг/сила) — как в MyApp по умолчанию."""
    return {
        "textureRepeatX": 1.35,
        "textureRepeatY": 3.2,
        "strength": 0.14,
        "textureRepeatU": 160.0,
        "textureRepeatV": 160.0,
    }


def apply_camera_preset(app, preset):
    """Поставить камеру в позу пресета (pos/hpr/fov)."""
    from panda3d.core import PerspectiveLens
    cam = app.camera
    px, py, pz = preset.get("pos", [0.0, 0.0, 0.0])
    h, p, r = preset.get("hpr", [0.0, 0.0, 0.0])
    cam.set_pos(float(px), float(py), float(pz))
    cam.set_hpr(float(h), float(p), float(r))
    fov = preset.get("fov")
    if fov is not None:
        lens = app.cam.node().get_lens()
        if isinstance(lens, PerspectiveLens):
            lens.set_fov(float(fov))
    return (float(px), float(py), float(pz)), (float(h), float(p), float(r))


def stationary_preset():
    return {"pos": list(STATIONARY_POS), "hpr": list(STATIONARY_HPR),
            "fov": STATIONARY_FOV}


def volume_ceiling(args, max_volume, nap_volume):
    """Потолок объёма: ceiling_k * max_volume, но не больше nap_cap доли
    объёма призмы-наполнителя.

    Груз — это наполнитель минус ландшафт, поэтому выше призмы он не
    поднимется. У кузовов из bodygen призма всего в 1.5–1.7 раза больше
    паспорта: 135% паспорта заполняют её на 80–90%, и груз принимает форму
    призмы — плоский «ящик» с вертикальными стенками над бортами. До ~70%
    призмы куча выглядит естественно (проверено видом сбоку).
    """
    ceiling = float(args.ceiling_k) * float(max_volume)
    if nap_volume and args.nap_cap > 0:
        ceiling = min(ceiling, float(args.nap_cap) * float(nap_volume))
    return ceiling


def pick_volume(args, ceiling):
    """Объём наполнения и класс кадра — логика MainWindow._dataset_volume_for
    (режим random): доля полных под потолок, доля пустых, остальное равномерно."""
    if ceiling is None:
        return 10.0, "random"
    roll = random.uniform(0.0, 100.0)
    if roll < args.full_pct:
        return random.uniform(0.95, 1.0) * ceiling, "full"
    if roll < args.full_pct + args.empty_pct:
        return 0.0, "empty"
    return random.uniform(0.02 * ceiling, ceiling), "random"


_NAP_VOLUMES = {}


def napolnitel_volume(app, model_key, cfg):
    """Объём призмы-наполнителя набора, м³ (None, если не посчитать)."""
    if model_key in _NAP_VOLUMES:
        return _NAP_VOLUMES[model_key]
    vol = None
    try:
        import numpy as np
        import trimesh
        from panda3d.core import Filename, GeomVertexReader
        path = os.path.join(app.get_cache_dir(),
                            os.path.basename(cfg["napolnitel"]))
        if not os.path.exists(path):
            app.tls_client.download_model_file(model_key, "napolnitel", path)
        model = app.loader.loadModel(Filename.fromOsSpecific(path))
        verts, faces = [], []
        for gnp in model.findAllMatches("**/+GeomNode"):
            mat = gnp.getNetTransform().getMat()
            for geom in gnp.node().getGeoms():
                geom = geom.decompose()     # tristrips -> треугольники
                reader = GeomVertexReader(geom.getVertexData(), "vertex")
                base = len(verts)
                while not reader.isAtEnd():
                    p = mat.xformPoint(reader.getData3())
                    verts.append((p.x, p.y, p.z))
                for prim in geom.getPrimitives():
                    prim = prim.decompose()
                    for k in range(prim.getNumPrimitives()):
                        s, e = prim.getPrimitiveStart(k), prim.getPrimitiveEnd(k)
                        faces.append([base + prim.getVertex(j)
                                      for j in range(s, e)])
        model.removeNode()
        mesh = trimesh.Trimesh(np.array(verts), np.array(faces), process=True)
        vol = (abs(float(mesh.volume)) if mesh.is_watertight
               else float(mesh.convex_hull.volume))
    except Exception as exc:
        log(f"объём наполнителя {model_key} не посчитан: {exc}")
    _NAP_VOLUMES[model_key] = vol
    return vol


def check_frame(out_dir, prefix):
    """Проверить записанный кадр: (ok, файлы кадра).

    На AMD 780M GL-контекст изредка ломается, и save_single_render честно
    пишет ЧЁРНЫЕ цвет и маску. Брак: цвет почти чёрный или в маске нет ни
    одного пикселя классов (кузов виден со стационарной камеры всегда).
    """
    import glob
    import numpy as np
    from PIL import Image
    files = glob.glob(os.path.join(out_dir, glob.escape(prefix) + "_*"))
    color = [f for f in files if f.endswith(".png")
             and not f.endswith(("_seg.png", "_depth.png"))]
    seg = [f for f in files if f.endswith("_seg.png")]
    try:
        if color and np.asarray(Image.open(color[0])).mean() < 8.0:
            return False, files
        if seg and not np.asarray(Image.open(seg[0])).any():
            return False, files
    except Exception as exc:
        log(f"проверка кадра не удалась: {exc}")
        return False, files
    return True, files


def volume_mismatch(out_dir, prefix):
    """Сервер изредка отдаёт битый меш груза: при цели 20 м³ — плита на
    49 м³ поверх всего кузова. Такой кадр не годится, но GL при этом цел —
    достаточно пересобрать сцену. True, если факт ушёл от цели больше чем на
    max(15%, 1 м³)."""
    import glob
    import json
    for f in glob.glob(os.path.join(out_dir, glob.escape(prefix) + "_*.json")):
        try:
            meta = json.load(open(f, encoding="utf-8"))
        except Exception:
            return False
        target = float(meta.get("target_volume") or 0.0)
        actual = meta.get("actual_volume")
        if target > 0 and actual is not None:
            return abs(float(actual) - target) > max(0.15 * target, 1.0)
    return False


def existing_indices(out_dir):
    """Номера уже записанных кадров (r0123_….json -> 123)."""
    import re
    found = set()
    if os.path.isdir(out_dir):
        for name in os.listdir(out_dir):
            m = re.match(r"r(\d{4,})_.*\.json$", name)
            if m:
                found.add(int(m.group(1)))
    return found


def random_model_pool(exclude):
    """Серверные модели с паспортным max_volume (локальным его не хватает)."""
    from src.ui.panel_data import get_model_set_config
    pool = []
    for key, _display in list_models():
        if key.startswith("local:") or key in exclude:
            continue
        cfg = get_model_set_config(key) or {}
        if cfg.get("max_volume"):
            pool.append(key)
    return pool


# ----------------------------------------------------------------------
# Основной цикл
# ----------------------------------------------------------------------
def run(args):
    if args.camera == "stationary":
        preset = stationary_preset()
    else:
        presets = load_camera_presets()
        idx = args.preset - 1
        if not (0 <= idx < len(presets)) or not presets[idx]:
            log(f"ОШИБКА: пресет {args.preset} отсутствует "
                f"(доступно 1..{len(presets)})")
            return 2
        preset = presets[idx]

    mode = DATASET_MODES[args.mode]
    outputs = ({o.strip() for o in args.outputs.split(",") if o.strip()}
               if args.outputs else None)
    log(f"модель={args.model} камера={args.camera} пресет={args.preset} "
        f"режим={args.mode} свет={args.light} кадров={args.count}")

    model_pool = None
    if args.model == "random":
        exclude = {m.strip() for m in (args.exclude_models or "").split(",")
                   if m.strip()}
        model_pool = random_model_pool(exclude)
        if not model_pool:
            log("ОШИБКА: пул моделей для --model random пуст")
            return 2
        log(f"пул моделей: {len(model_pool)}")

    # Набор файлов: по-старому от режима, плюс облако лидара по --lidar.
    from src.rendering.renderer_utils import RendererUtils
    outputs = RendererUtils.resolve_outputs(None, mode["dataset_type"],
                                            also_depth=True)
    lidar_settings = None
    if args.lidar:
        lidar_settings = lidar_settings_for(args.lidar)
        outputs = ({"lidar", "json"} if args.lidar_only
                   else outputs | {"lidar"})
        log(f"лидар: {lidar_settings.get('preset')} "
            f"({lidar_settings.get('pattern')}), файлы: {sorted(outputs)}")

    app = build_app(args.graphics, (args.width, args.height))
    wait_ready(app)

    texture_pool = None
    if args.texture == "random":
        # Только наборы наполнения: генератору груза нужны diffuse (или
        # albedo) И normal. Отсекает строку-ссылку "default" и groundPerlin
        # (текстура земли: один диффуз, на ней генерация падает).
        texture_pool = sorted(
            k for k, v in (getattr(app, "texture_sets", {}) or {}).items()
            if isinstance(v, dict) and v.get("normal")
            and (v.get("diffuse") or v.get("albedo")))
        if not texture_pool:
            log("ОШИБКА: текстурные наборы с сервера недоступны")
            return 2
        log(f"пул текстур: {len(texture_pool)}")

    # Текстурный набор ОБЯЗАТЕЛЕН. По умолчанию MyApp.current_texture_set
    # ссылается на assets/textures/stones_8k/*, которого в репозитории нет —
    # без явного выбора генерация наполнения падает на loadTexture. В UI набор
    # всегда выбран в правой панели; здесь берём первый доступный с сервера.
    elif not args.texture:
        try:
            from src.ui.panel_data import load_texture_sets
            sets = load_texture_sets()
            if sets:
                args.texture = sets[0][0]
                log(f"текстурный набор не задан — беру первый: "
                    f"{args.texture!r} ({sets[0][1]})")
            else:
                log("ВНИМАНИЕ: текстурные наборы недоступны")
        except Exception as exc:
            log(f"выбор текстурного набора не удался: {exc}")

    ru = app.renderer_utils
    from src.ui.panel_data import get_model_set_config

    ok_count = 0
    skipped = 0
    out_dir = args.out or "renders/dataset_cli"
    ang = args.angle_deg
    off = args.offset_m

    end = args.start + args.count
    todo = list(range(args.start, end))
    if args.resume:
        # -n — ИТОГОВЫЙ размер каталога: доснимаем недостающие номера,
        # включая дыры от удалённых при отбраковке кадров.
        done = existing_indices(out_dir)
        todo = [k for k in range(args.count) if k not in done]
        end = args.count
        args.start = todo[0] if todo else end
        log(f"продолжение: недостаёт {len(todo)} кадров, первый {args.start}")
    if args.seed is not None:
        # Сдвиг на start: продолжение не должно повторять уже снятые сцены.
        # При --resume добавляем время: перезапуск после сбоя на том же
        # кадре иначе повторил бы ту же сцену и тот же сбой.
        random.seed(args.seed + args.start
                    + (int(time.time()) if args.resume else 0))

    # Подряд идущие неудачи (сцена не собралась / кадр брак). После
    # MAX_FAILS выходим с кодом 3 — GL-контекст, скорее всего, сломан, и
    # внешний цикл перезапускает процесс с --resume.
    MAX_FAILS = 3
    fails = 0
    pos = 0
    while pos < len(todo):
        i = todo[pos]
        if fails >= MAX_FAILS:
            log(f"{fails} неудачи подряд — выхожу для перезапуска (код 3)")
            return 3
        model_key = random.choice(model_pool) if model_pool else args.model
        texture_key = (random.choice(texture_pool) if texture_pool
                       else args.texture)
        model_cfg = get_model_set_config(model_key) or {}
        max_volume = model_cfg.get("max_volume")
        nap_volume = (napolnitel_volume(app, model_key, model_cfg)
                      if max_volume and model_cfg.get("napolnitel") else None)
        ceiling = (volume_ceiling(args, max_volume, nap_volume)
                   if max_volume else None)
        target, fill_class = pick_volume(args, ceiling)
        log(f"--- {i + 1}/{end}  {model_key}  "
            f"tex={texture_key}  target_volume={target:.2f} ({fill_class}) ---")

        try:
            built = build_scene(app, model_key, texture_key, target)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            log(f"сборка сцены упала: {exc}")
            built = False
        if not built:
            skipped += 1
            fails += 1
            continue

        # Кадры на доезд свежего меша и 8K-текстур до GPU.
        step(app, 60)

        base_pos, base_hpr = apply_camera_preset(app, preset)

        # Случайная вариация позы вокруг базовой.
        dh = random.uniform(-ang, ang)
        dp = random.uniform(-ang, ang)
        lat = random.uniform(-off, off)
        vert = random.uniform(-off, off)
        cam = app.camera
        cam.set_hpr(base_hpr[0] + dh, base_hpr[1] + dp, base_hpr[2])
        cam.set_pos(cam, lat, 0.0, vert)

        daytime = None
        try:
            if args.light == "day":
                # Обычное дневное солнце (10:00–16:00), не зенит.
                app.set_sun_overhead(False)
                daytime = random.randint(*DAY_WINDOW)
                app.set_time_of_day(daytime)
            else:
                # Солнце в зенит — как в датасетном режиме UI.
                app.set_sun_overhead(True)
        except Exception as exc:
            log(f"освещение не выставлено: {exc}")

        step(app, 60)

        extra_meta = {
            "render_type": "dataset",
            "dataset_type": mode["dataset_type"],
            "dataset_mode": "cli_" + args.mode,
            "random_background": mode["random_background"],
            "light_mode": args.light,
            "sun_overhead": args.light == "overhead",
            "applied_daytime_minutes": daytime,
            "iteration": i,
            "iteration_total": end,
            "camera_mode": args.camera,
            "camera_preset": (args.preset if args.camera == "preset"
                              else None),
            "variant_params": {"dh": dh, "dp": dp,
                               "lat": lat, "vert": vert},
            "base_camera_position": {"x": base_pos[0], "y": base_pos[1],
                                     "z": base_pos[2]},
            "base_camera_rotation": {"h": base_hpr[0], "p": base_hpr[1],
                                     "r": base_hpr[2]},
            "target_volume": float(target),
            "fill_class": fill_class,
            "max_volume": (float(max_volume)
                           if max_volume is not None else None),
            "napolnitel_volume": nap_volume,
            "volume_ceiling": ceiling,
            "model_key": model_key,
            "texture_key": texture_key,
            # Фактически применённый набор — может отличаться от запрошенного
            # (откат на локальный, если серверные файлы недоступны).
            "texture_applied": getattr(app, "_cli_texture_applied", None),
            "source": "cli",
        }
        if fill_class == "empty":
            # final_model в сцене нет — save_single_render записал бы null.
            extra_meta["actual_volume"] = 0.0
        if lidar_settings is not None:
            extra_meta["lidar_settings"] = dict(lidar_settings)

        prefix = f"r{i:04d}_vol{target:07.2f}_cli"
        try:
            ok = ru.save_single_render(
                output_dir=out_dir,
                filename_prefix=prefix,
                extra_metadata=extra_meta,
                dataset_type=mode["dataset_type"],
                random_background=mode["random_background"],
                gemini=False,
                shadow_band=False,
                also_depth=True,
                cloth=mode["cloth"],
                outputs=outputs,
                lidar_settings=lidar_settings,
            )
        except Exception as exc:
            import traceback
            traceback.print_exc()
            log(f"save_single_render упал: {exc}")
            ok = False

        if ok:
            valid, files = check_frame(out_dir, prefix)
            if not valid:
                for f in files:
                    os.remove(f)
                # Чёрный кадр не лечится в этом же процессе: все следующие
                # тоже будут чёрными. Сразу выходим на перезапуск.
                log(f"{i + 1}/{end} БРАК (чёрный кадр/пустая маска) — "
                    f"удалён, выхожу для перезапуска (код 3)")
                return 3
            if volume_mismatch(out_dir, prefix):
                for f in files:
                    os.remove(f)
                log(f"{i + 1}/{end} БРАК (объём груза не совпал с целью) — "
                    f"удалён, переснимаю")
                ok = False
        if ok:
            ok_count += 1
            fails = 0
            log(f"{i + 1}/{end} сохранён")
            pos += 1
        else:
            skipped += 1
            fails += 1
            log(f"{i + 1}/{end} не снят, повтор")

    log(f"ИТОГО: сохранено {ok_count}, пропущено {skipped}, "
        f"каталог: {out_dir}")
    return 0


def main():
    ap = argparse.ArgumentParser(
        description="Генерация датасетов 3D-симулятора без UI.")
    ap.add_argument("--list", action="store_true",
                    help="показать модели, пресеты и режимы, затем выйти")
    ap.add_argument("--model", default="FAW-J6-8x4-tall",
                    help="ключ модели (см. --list) или random — своя "
                         "серверная модель на каждый кадр")
    ap.add_argument("--exclude-models", default="",
                    help="ключи через запятую, исключаемые из --model random")
    ap.add_argument("--camera", default="preset",
                    choices=["preset", "stationary"],
                    help="базовая поза: камерный пресет или стационарная "
                         "установка (как «Стационарная камера» в UI)")
    ap.add_argument("--preset", type=int, default=2,
                    help="номер камерного пресета, с 1 (по умолчанию 2)")
    ap.add_argument("--angle-deg", type=float, default=ANG_DEG,
                    help="разброс рысканья/тангажа камеры, ± градусы")
    ap.add_argument("--offset-m", type=float, default=OFFSET_M,
                    help="разброс смещения камеры вбок/вверх, ± метры")
    ap.add_argument("--light", default="overhead",
                    choices=["overhead", "day"],
                    help="overhead — солнце в зените; day — случайное "
                         "время 10:00–16:00")
    ap.add_argument("--ceiling-k", type=float, default=1.25,
                    help="потолок объёма в долях max_volume")
    ap.add_argument("--nap-cap", type=float, default=0.70,
                    help="потолок объёма в долях призмы-наполнителя "
                         "(выше груз становится плоским «ящиком»); 0 — "
                         "без ограничения")
    ap.add_argument("--full-pct", type=float, default=0.0,
                    help="%% кадров с объёмом 95–100%% потолка")
    ap.add_argument("--empty-pct", type=float, default=0.0,
                    help="%% кадров с пустым кузовом")
    ap.add_argument("--outputs", default=None,
                    help="выходы через запятую (color,segmentation,depth,"
                         "lidar,json); по умолчанию — по --mode")
    ap.add_argument("--start", type=int, default=0,
                    help="номер первого кадра (для продолжения прогона)")
    ap.add_argument("--resume", action="store_true",
                    help="продолжить в --out: начать после последнего "
                         "записанного кадра; -n — итоговое число кадров")
    ap.add_argument("--mode", default="seg-random-bg-cloth",
                    choices=sorted(DATASET_MODES),
                    help="режим датасета")
    ap.add_argument("-n", "--count", type=int, default=5,
                    help="сколько кадров снять")
    ap.add_argument("--texture", default=None,
                    help="ключ текстурного набора или random — свой набор "
                         "с сервера на каждый кадр")
    ap.add_argument("--out", default=None, help="каталог вывода")
    # По умолчанию — пресет из config/graphics.json, как у UI: на слабых GPU
    # (AMD 780M) ultra ломает GL-контекст после загрузки модели, и цвет с
    # маской снимаются целиком чёрными.
    ap.add_argument("--graphics", default=None,
                    choices=["ultra", "medium", "performance"],
                    help="графический пресет (по умолчанию из "
                         "config/graphics.json, иначе ultra)")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--seed", type=int, default=None)
    from src.rendering.lidar_presets import PRESET_ORDER
    ap.add_argument("--lidar", default=None,
                    choices=["config"] + list(PRESET_ORDER[1:]),
                    help="снимать облако точек .ply: пресет сенсора или "
                         "'config' — раздел lidar из config/dataset.json")
    ap.add_argument("--lidar-only", action="store_true",
                    help="с --lidar: сохранять только облако и json")
    args = ap.parse_args()
    if args.lidar_only and not args.lidar:
        ap.error("--lidar-only требует --lidar")

    if args.list:
        do_list()
        return 0

    if args.graphics is None:
        from src.core import graphics_settings
        args.graphics = graphics_settings.load_saved() or "ultra"

    return run(args)


if __name__ == "__main__":
    sys.exit(main())
