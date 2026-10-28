# lidar_patterns.py
#
# Развёртки виртуального лидара: КАКИЕ лучи сенсор выпускает, В КАКОМ
# порядке и В КАКОЕ ВРЕМЯ.
#
# Каждая развёртка — это «план» (ScanPlan): по номеру отсчёта i он отдаёт
# направление луча в системе сенсора (x — вправо, y — вперёд, нулевой
# азимут, z — вверх, ось вращения / купол), время выстрела в секундах от
# начала кадра и, если у развёртки есть каналы, номер кольца/линии. Номер
# отсчёта — это слот дальномера: отсчёты идут с частотой point_rate, и
# часть из них может не излучаться вовсе (вне сектора, ниже купола) —
# поэтому план иногда возвращает меньше лучей, чем у него попросили.
#
# Пять механик:
#
#   rosette   — розетка Ризли (два встречно вращающихся клина), схема Livox;
#   spin      — голова + быстрый элемент, ведущий луч по КОНУСУ вокруг её
#               оси. Исторически подавалась как механика L2, но руководство
#               L2 описывает другое (см. mirror) — оставлена ради старых
#               конфигов и как самостоятельная схема;
#   mirror    — Unitree L2: зеркало ведёт луч по большому кругу в
#               вертикальной плоскости, голова медленно её поворачивает;
#   multibeam — механический многолучевой лидар (HESAI JT128, RoboSense Airy
#               и любой «равномерный»): фиксированные углы места каналов,
#               выстрел на каждом шаге азимута;
#   raster    — направленный растровый лидар (Seyond Robin W1G): полосы
#               линий, которые грани многогранника кладут одну под другой.
#
# Таблицы каналов и полос — в lidar_presets, там же источники.
from __future__ import annotations

import math

import numpy as np

from src.rendering import lidar_presets as presets

PATTERNS = ("rosette", "spin", "mirror", "multibeam", "raster")


def _unit(az, el):
    """Луч по азимуту (от «вперёд» к «вправо», по часовой при взгляде
    сверху — как у HESAI) и углу места, оба в радианах."""
    ce = np.cos(el)
    return np.stack([ce * np.sin(az), ce * np.cos(az), np.sin(el)], axis=1)


def _sector(dirs, t, ring, half_h):
    """Секторный сенсор: лучи вне сектора по азимуту не излучаются.
    Азимут берём с ГОТОВОГО луча — за полюсом он развёрнут на 180°."""
    if half_h >= math.pi - 1e-6 or len(dirs) == 0:
        return dirs, t, ring
    keep = np.abs(np.arctan2(dirs[:, 0], dirs[:, 1])) <= half_h
    return dirs[keep], t[keep], (ring[keep] if ring is not None else None)


class ScanPlan:
    """Общий интерфейс развёртки.

    rate  — слотов дальномера в секунду (включая те, что не излучаются);
    rings — число каналов/линий; 0 — у развёртки колец нет.
    """

    rings = 0

    def __init__(self, cfg, rng):
        self.cfg = cfg
        self.rng = rng
        self.rate = float(cfg["point_rate"])
        self.half_h = math.radians(float(cfg["fov_h_deg"])) * 0.5
        self.jitter = math.radians(float(cfg["jitter_deg"]))
        self.walk = bool(cfg["trajectory"])

    def samples_for_time(self, seconds):
        return max(1, int(round(self.rate * float(seconds))))

    def emit(self, index0, count):
        """(dirs (M,3) float64, t (M,) секунды, ring (M,) int | None)."""
        raise NotImplementedError

    def near_field(self):
        """[(граница в метрах, маска разрешённых колец)] — каналы, которые
        ближе границы возвратов не дают. Пусто — ограничений нет."""
        return ()

    def describe(self):
        """Что развёртка насчитала из настроек — в метаданные кадра."""
        return {}

    def _jitter(self, *angles):
        if self.jitter <= 0.0:
            return angles
        return tuple(a + self.rng.normal(0.0, self.jitter, size=a.shape)
                     for a in angles)


# ---------------------------------------------------------------------------
class _RosettePlan(ScanPlan):
    """Розетка Ризли (два встречно вращающихся клина), схема Livox.

    Луч отклоняется от оси сенсора на угол

        theta = half_v * |cos((a1 - a2) / 2)|,  азимут вокруг оси = (a1+a2)/2,

    то есть узор рисуется окружностями, стягивающимися к оси взгляда:
    плотность точек на единицу телесного угла максимальна ровно там, куда
    смотрит сенсор. Это КОНУСНЫЙ сенсор — его ширина задаётся вертикальным
    полем зрения, а обзор по азимуту к нему не применяется (360° по кругу и
    сгущение в одну точку — вещи несовместимые).

    ПОЧЕМУ ФАЗЫ СЛУЧАЙНЫЕ, А НЕ ПО ПОРЯДКУ. Развёртка — это ОДНА кривая на
    сфере, и если идти по ней подряд, точки ложатся ниткой; глаз читает это
    как линии сканирования, которых на живых снимках, копившихся секундами,
    нет. Клинья крутятся с несоизмеримыми скоростями, поэтому их фазы
    равномерны и НЕЗАВИСИМЫ — сумма двух равномерных фаз даёт то же
    распределение радиуса, что и обход. «trajectory» возвращает обход.
    """

    def emit(self, index0, count):
        cfg = self.cfg
        rng = self.rng
        half_v = math.radians(float(cfg["fov_v_deg"])) * 0.5
        i = np.arange(index0, index0 + count, dtype=np.float64)
        ratio = float(cfg["circle_ratio"])
        if self.walk:
            per_circle = max(8.0, float(cfg["beams_per_circle"]))
            w1 = 2.0 * math.pi / per_circle
            a1 = i * w1
            a2 = -i * w1 * ratio
        else:
            a1 = rng.uniform(0.0, 2.0 * math.pi, size=count)
            a2 = rng.uniform(0.0, 2.0 * math.pi, size=count)

        u = np.cos(a1) + np.cos(a2)
        v = np.sin(a1) + np.sin(a2)
        # Нормируем на 2 (максимум суммы двух единичных векторов) — радиус
        # приходит в долях половины поля зрения.
        r = np.hypot(u, v) * 0.5
        psi = np.arctan2(v, u)

        # Сгущение к центру: r' = r^bias. Показатель >1 подтягивает окружности
        # к оси, <1 растаскивает их к краю. Физическая розетка — это bias = 1.
        bias = float(cfg["center_bias"])
        if abs(bias - 1.0) > 1e-3:
            r = np.power(np.clip(r, 0.0, 1.0), max(0.05, bias))

        # theta до 180° — конус, раскрытый в полную сферу; формула
        # (sin t cos p, cos t, sin t sin p) верна на всём диапазоне.
        theta = r * half_v
        if self.jitter > 0.0:
            theta = theta + rng.normal(0.0, self.jitter, size=theta.shape)
            # Поперёк луча дрожание тоже равно jitter: sin(theta)*dpsi.
            psi = psi + rng.normal(0.0, self.jitter, size=psi.shape) / \
                np.maximum(np.sin(np.abs(theta)), 1e-3)
        theta = np.clip(theta, 0.0, half_v)

        st = np.sin(theta)
        dirs = np.stack([st * np.cos(psi), np.cos(theta), st * np.sin(psi)],
                        axis=1)
        return dirs, i / self.rate, None


# ---------------------------------------------------------------------------
class _SpinPlan(ScanPlan):
    """Голова крутится вокруг оси «вверх» с частотой spin_hz, быстрый
    элемент гоняет луч по КОНУСУ вокруг оси головы с частотой vertical_hz.
    Половина угла конуса — половина вертикального поля зрения: 45° дают
    полосу 360°x90° вокруг горизонта сенсора.

    Вертикальный обзор шире полусферы (>180°) означает, что луч переваливает
    через полюс: конусом его не выразить (при половине угла больше 90° конус
    раскрывается назад и полоса начинает СУЖАТЬСЯ), поэтому там механика
    другая — луч идёт по большому кругу в вертикальной плоскости, угол
    отсчитывается от оси головы. На 180° обе ветки совпадают тождественно,
    шва нет.
    """

    def emit(self, index0, count):
        cfg = self.cfg
        rng = self.rng
        half_v = math.radians(float(cfg["fov_v_deg"])) * 0.5
        jitter = self.jitter
        i = np.arange(index0, index0 + count, dtype=np.float64)
        t = i / self.rate

        if self.walk:
            alpha = 2.0 * math.pi * float(cfg["spin_hz"]) * t
            psi = 2.0 * math.pi * float(cfg["vertical_hz"]) * t
        else:
            # Голова крутится равномерно -> азимут равновероятен; фаза
            # вертикальной развёртки тоже равномерна. Плотность по углу
            # места при этом получается ТА ЖЕ, что и у обхода.
            alpha = rng.uniform(-math.pi, math.pi, size=count)
            psi = rng.uniform(0.0, 2.0 * math.pi, size=count)

        sa = np.sin(alpha)
        ca = np.cos(alpha)

        if half_v <= 0.5 * math.pi + 1e-9:
            # Конус вокруг оси головы h = (sin a, cos a, 0). Луч =
            # h*cos(beta) + (u1*cos(psi) + u2*sin(psi))*sin(beta).
            beta = np.full(len(alpha), half_v)
            if jitter > 0.0:
                beta = beta + rng.normal(0.0, jitter, size=len(alpha))
                psi = psi + rng.normal(0.0, jitter, size=len(alpha))
            sb = np.sin(beta)
            cb = np.cos(beta)
            dirs = np.stack([sa * cb + ca * np.sin(psi) * sb,
                             ca * cb - sa * np.sin(psi) * sb,
                             np.cos(psi) * sb], axis=1)
        else:
            if self.walk:
                frac = (psi / (2.0 * math.pi)) % 1.0
                phi = -half_v + 2.0 * half_v * frac
            else:
                phi = rng.uniform(-half_v, half_v, size=len(alpha))
            if jitter > 0.0:
                phi = phi + rng.normal(0.0, jitter, size=len(alpha))
                alpha = alpha + rng.normal(0.0, jitter, size=len(alpha))
                sa = np.sin(alpha)
                ca = np.cos(alpha)
            cp = np.cos(phi)
            dirs = np.stack([sa * cp, ca * cp, np.sin(phi)], axis=1)

        return _sector(dirs, t, None, self.half_h)


# ---------------------------------------------------------------------------
class _MirrorPlan(ScanPlan):
    """Unitree 4D LiDAR L2 — по руководству (раздел «Effective FOV»).

    Быстрый мотор крутит зеркало, и луч описывает ПОЛНЫЙ большой круг в
    вертикальной плоскости, проходящей через ось сенсора: от горизонта с
    одной стороны через зенит к горизонту с другой. Медленный мотор
    поворачивает эту плоскость вокруг оси. Нижняя половина круга упирается
    в основание и не излучается — отсюда 128 000 отсчётов/с и только 64 000
    полезных. Режим NEGA открывает ещё 6° под горизонтом с каждой стороны
    (в 2D это 192° вместо 180°), то есть обзор по вертикали 96° — это угол
    места от −6° до +90°, а не ±48°.

    Следствия, которые и делают узор узнаваемым:
      * каждый взмах проходит через зенит — меридианы сходятся, плотность
        растёт к зениту как 1/cos(угла места) («плотнее в центре», рисунок
        в руководстве);
      * за оборот головы укладывается 216/5.55 = 38.9 взмаха, и каждый даёт
        ДВА меридиана (по обе стороны зенита) — линии через 4.6° по азимуту;
        отношение нецелое, следующий оборот кладёт их в промежутки, и за 1 с
        шаг на горизонте сужается до ~0.83°;
      * вдоль взмаха отсчёты идут через 360·216/128000 ≈ 0.61°.

    В траекторном режиме (trajectory) это ровно та развёртка, с
    произвольными начальными фазами моторов. Без него фазы случайны:
    распределение углов то же, но линий нет — так выглядит облако, копившееся
    минутами на дрожащей платформе.
    """

    def __init__(self, cfg, rng):
        super().__init__(cfg, rng)
        fov_v = min(180.0, float(cfg["fov_v_deg"]))
        self.el_min = math.radians(90.0 - fov_v)
        self.sin_min = math.sin(self.el_min)
        # Моторы крутятся непрерывно — кадр начинается с любой их фазы.
        self.a0 = float(rng.uniform(0.0, 2.0 * math.pi))
        self.p0 = float(rng.uniform(0.0, 2.0 * math.pi))

    def emit(self, index0, count):
        cfg = self.cfg
        i = np.arange(index0, index0 + count, dtype=np.float64)
        t = i / self.rate
        if self.walk:
            alpha = self.a0 + 2.0 * math.pi * float(cfg["spin_hz"]) * t
            psi = self.p0 + 2.0 * math.pi * float(cfg["vertical_hz"]) * t
        else:
            alpha = self.rng.uniform(0.0, 2.0 * math.pi, size=count)
            psi = self.rng.uniform(0.0, 2.0 * math.pi, size=count)
        alpha, psi = self._jitter(alpha, psi)

        sp = np.sin(psi)
        keep = sp >= self.sin_min - 1e-12
        cp = np.cos(psi[keep])
        sp = sp[keep]
        alpha = alpha[keep]
        dirs = np.stack([cp * np.sin(alpha), cp * np.cos(alpha), sp], axis=1)
        return _sector(dirs, t[keep], None, self.half_h)

    def describe(self):
        cfg = self.cfg
        return {
            "elevation_min_deg": round(math.degrees(self.el_min), 3),
            "sweeps_per_revolution": round(
                float(cfg["vertical_hz"]) / float(cfg["spin_hz"]), 4),
            "step_along_sweep_deg": round(
                360.0 * float(cfg["vertical_hz"]) / self.rate, 4),
        }


# ---------------------------------------------------------------------------
class _MultibeamPlan(ScanPlan):
    """Механический многолучевой лидар: каналы с фиксированными углами места
    стоят на вращающейся голове и стреляют на каждом шаге азимута.

    Порядок отсчётов — выстрел за выстрелом, внутри выстрела каналы по
    номеру; время = номер выстрела * период + задержка канала. Шаг по
    азимуту не задаётся отдельно, а следует из паспорта:

        выстрелов за оборот = point_rate / (частота * каналов)

    — у JT128 это 1 152 000 / (10 * 128) = 900, то есть 0.4°; на 20 Гц те же
    отсчёты дают 0.8°, как в руководстве.

    Кадры повторяются. Если выстрел привязан к углу (HESAI по умолчанию,
    «trajectory»), следующий оборот стреляет ровно туда же — накопление
    уплотняет только шум. Если выстрел по времени, частота мотора плавает, и
    сетка азимутов каждого кадра сдвинута на случайную долю шага: накопление
    заполняет промежутки по азимуту, но кольца по углу места остаются
    кольцами — как у живого сенсора.
    """

    def __init__(self, cfg, rng):
        super().__init__(cfg, rng)
        layout = cfg["layout"]
        self.layout = layout
        self.fire_shift = False
        self._near = ()
        if layout == "hesai_jt128":
            table = np.asarray(presets.HESAI_JT128_CHANNELS, dtype=np.float64)
            az_off, elev, fire_us = table[:, 0], table[:, 1], table[:, 2]
            self._near = presets.HESAI_JT128_NEAR_FIELD
        elif layout == "robosense_airy96":
            n = presets.ROBOSENSE_AIRY_CHANNELS
            elev = np.linspace(0.0, 90.0, n)
            az_off = np.zeros(n)
            groups = np.asarray(presets.ROBOSENSE_AIRY_FIRING_US)
            fire_us = groups[np.minimum(np.arange(n) // 8, len(groups) - 1)]
            # rs_driver: азимут канала = азимут блока + доля блока до его
            # выстрела (CHAN_AZIS = tss / blk_ts).
            self.fire_shift = True
        else:
            n = max(1, int(cfg["channels"]))
            lo = float(cfg["elev_min_deg"])
            hi = lo + float(cfg["fov_v_deg"])
            elev = np.linspace(lo, hi, n) if n > 1 else np.array([lo])
            elev = np.clip(elev, -90.0, 90.0)
            az_off = np.zeros(n)
            fire_us = np.zeros(n)

        self.n = len(elev)
        self.rings = self.n
        self.elev = np.radians(elev)
        self.az_off = np.radians(az_off)
        self.fire_s = fire_us * 1e-6
        spin = float(cfg["spin_hz"])
        self.steps = max(1, int(round(float(cfg["point_rate"])
                                      / (spin * self.n))))
        self.step = 2.0 * math.pi / self.steps
        self.cycle_t = 1.0 / (spin * self.steps)
        self.rate = self.steps * spin * self.n
        self._phases = np.zeros(0)
        self._phase_rng = np.random.default_rng(int(rng.integers(2 ** 62)))

    def _frame_phase(self, frames):
        if self.walk:
            return 0.0
        need = int(frames.max()) + 1
        if need > len(self._phases):
            extra = self._phase_rng.uniform(0.0, self.step,
                                            size=need - len(self._phases))
            self._phases = np.concatenate([self._phases, extra])
        return self._phases[frames]

    def emit(self, index0, count):
        i = np.arange(index0, index0 + count, dtype=np.int64)
        cyc = i // self.n
        ch = i % self.n
        frame = cyc // self.steps
        az = cyc * self.step + self.az_off[ch] + self._frame_phase(frame)
        if self.fire_shift:
            az = az + 2.0 * math.pi * float(self.cfg["spin_hz"]) * \
                self.fire_s[ch]
        el = self.elev[ch]
        az, el = self._jitter(az, el)
        t = cyc * self.cycle_t + self.fire_s[ch]
        return _sector(_unit(az, el), t, ch.astype(np.int32), self.half_h)

    def near_field(self):
        out = []
        for limit, channels in self._near:
            mask = np.zeros(self.n, dtype=bool)
            mask[list(channels)] = True
            out.append((float(limit), mask))
        return out

    def describe(self):
        return {
            "channels": int(self.n),
            "firings_per_revolution": int(self.steps),
            "azimuth_step_deg": round(math.degrees(self.step), 5),
            "elevation_range_deg": [round(float(np.degrees(self.elev.min())), 3),
                                    round(float(np.degrees(self.elev.max())), 3)],
            "angle_locked": bool(self.walk),
        }


# ---------------------------------------------------------------------------
class _RasterPlan(ScanPlan):
    """Направленный растровый лидар со сканированием по одной оси (Seyond
    Robin W1G).

    Линейка каналов отражается от вращающегося многогранника: пока грань
    проходит мимо луча, вся линейка заметает полосу по азимуту; следующая
    грань наклонена иначе и кладёт свою полосу ниже. Порядок отсчётов —
    грань за гранью, внутри грани выстрел за выстрелом (выстрел — вся
    линейка разом), время идёт равномерно.

    Линейка — две подлинейки, A (чётные линии полосы) и B (нечётные):
    каждая через две линии, B сдвинута на полшага по углу места и ложится
    правее A на свой угол (SEYOND_ROBIN_W1G_SUBARRAY_SHIFT). Отсюда
    «кирпичная» кладка точек и зубчатые края полос — ровно как на рисунке
    в руководстве. Пара A/B центрирована на расчётном азимуте выстрела,
    чтобы край полосы обтрёпывался симметрично.

    Шаг выстрелов по азимуту общий для полос (у рисунка период пар не
    зависит от ширины полосы; нижняя прорежена на 10% сильнее —
    SEYOND_ROBIN_W1G_STEP_SCALE), а их число на полосу — пропорционально её
    ширине. Шаг следует из паспорта: отсчётов за кадр = point_rate /
    кадров в секунду, и они делятся на суммарную ширину полос — у Robin
    128 000 точек на 4 полосы шириной 121, 111, 101 и 83° по 48 линий дают
    0.154° (у нижней 0.169°; паспортные 0.15).

    Кадр повторяется; без «trajectory» выстрелы каждого кадра сдвинуты на
    случайную долю шага (так же, как азимуты у выстрела по времени).
    """

    def __init__(self, cfg, rng):
        super().__init__(cfg, rng)
        bands = presets.SEYOND_ROBIN_W1G_BANDS
        lines = presets.SEYOND_ROBIN_W1G_LINES_PER_BAND
        self.lines = lines
        self.n = len(bands) * lines
        self.rings = self.n
        spin = float(cfg["spin_hz"])

        # Ширина полосы — по её средней линии; шаг выстрела общий, с
        # поправкой полосы.
        width = np.array([hw_t + hw_b for _t, _b, hw_t, hw_b, _s, _q in bands])
        scale = np.asarray(presets.SEYOND_ROBIN_W1G_STEP_SCALE,
                           dtype=np.float64)
        per_frame = float(cfg["point_rate"]) / spin
        self.step_deg = lines * float((width / scale).sum()) / \
            max(1.0, per_frame)
        self.cols = np.maximum(
            2, np.round(width / (self.step_deg * scale))).astype(np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(self.cols * lines)])
        self.per_frame = int(self.offsets[-1])
        self.rate = self.per_frame * spin
        self.shift = np.radians(np.asarray(
            presets.SEYOND_ROBIN_W1G_SUBARRAY_SHIFT, dtype=np.float64))

        v = np.linspace(0.0, 1.0, lines)
        el_c, hw, sag = [], [], []
        for top, bot, hw_t, hw_b, sag_t, sag_b in bands:
            el_c.append(top + (bot - top) * v)
            hw.append(hw_t + (hw_b - hw_t) * v)
            sag.append(sag_t + (sag_b - sag_t) * v)
        self.el_c = np.radians(np.concatenate(el_c))
        self.hw = np.radians(np.concatenate(hw))
        self.sag = np.radians(np.concatenate(sag))
        self._phases = np.zeros(0)
        self._phase_rng = np.random.default_rng(int(rng.integers(2 ** 62)))

    def _frame_phase(self, frames):
        if self.walk:
            return 0.0
        need = int(frames.max()) + 1
        if need > len(self._phases):
            extra = self._phase_rng.uniform(-0.5, 0.5,
                                            size=need - len(self._phases))
            self._phases = np.concatenate([self._phases, extra])
        return self._phases[frames]

    def emit(self, index0, count):
        i = np.arange(index0, index0 + count, dtype=np.int64)
        frame = i // self.per_frame
        k = i % self.per_frame
        band = np.searchsorted(self.offsets, k, side="right") - 1
        r = k - self.offsets[band]
        col = r // self.lines
        line = r % self.lines
        ring = band * self.lines + line
        cols = self.cols[band]
        u = (col + 0.5 + self._frame_phase(frame)) / cols * 2.0 - 1.0
        # Подлинейка: A — чётные линии, B — нечётные, правее на свой угол.
        sub = (line % 2) - 0.5
        hw = self.hw[ring]
        az = u * hw + sub * self.shift[band]
        uu = az / hw
        el = self.el_c[ring] - self.sag[ring] * uu * uu
        az, el = self._jitter(az, el)
        return _unit(az, el), i / self.rate, ring.astype(np.int32)

    def describe(self):
        return {
            "lines": int(self.n),
            "firing_step_deg": round(float(self.step_deg), 5),
            "firings_per_band": [int(c) for c in self.cols],
            "points_per_frame": int(self.per_frame),
            "angle_locked": bool(self.walk),
        }


_PLANS = {
    "rosette": _RosettePlan,
    "spin": _SpinPlan,
    "mirror": _MirrorPlan,
    "multibeam": _MultibeamPlan,
    "raster": _RasterPlan,
}


def make_plan(cfg, rng):
    """План развёртки для нормализованных настроек (см. normalize_settings)."""
    return _PLANS.get(cfg["pattern"], _SpinPlan)(cfg, rng)
