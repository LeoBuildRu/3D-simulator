#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
colorset_config.py
==================
Четвёртый датасет — РАЗНОЦВЕТНЫЕ НАПОЛНЕНИЯ. Подключается флагом --dataset colorset.

Задача с реальных кадров IQoko: один и тот же груз имеет разный цвет на разных
участках своей площади. На эталонных снимках видно три типичных случая:

  * половина кузова жёлто-охристая, половина белёсо-серая, граница рваная —
    как будто сыпали из двух разных мест (variant two_tone);
  * охристая основа с крупными белёсыми пятнами и комьями по всей площади
    (variant patchy);
  * тёмно-серый щебень с более светлыми серыми, ржавыми и бетонными кусками
    (variant stone_mixed).

Отдельно пользователь просил белый и серый песок: он похож на тент, который в
прежних датасетах генерировался как белое покрывало, и сегментатор на этом
путается. Поэтому есть вариант white_grey, а во всех песочных промптах стоит
явный запрет на гладкую ткань, складки и кромки полога — белый груз обязан
читаться как сыпучий зернистый материал.

Пустые кузова сюда не берём: без груза вариант расцветки нечему показать.
Источник — свободная часть пула D:\\IQoko\\datasets\\dataset (кадры, не занятые
датасетом newset).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np

import dataset_ai_batch as base

ROOT = Path(r"D:\IQoko\datasets\colorset")
TOTAL = 300

SRC = Path(r"D:\IQoko\datasets\dataset")
# Кадры, уже занятые предыдущим датасетом на этом же пуле, исключаем.
EXCLUDE_PLANS = [Path(r"D:\IQoko\datasets\newset\result\plan.json")]

N_FULL, N_PARTIAL = 230, 70
EMPTY_CARGO_PX = 3000
PARTIAL_MAX_FRAC = 0.30        # доля груза в силуэте, ниже которой кадр частичный
SEED = 20261013

CARGO_RGB, BODY_RGB = (253, 2, 2), (40, 85, 243)

# Сколько кадров на каждый вариант расцветки. Песка намеренно большинство.
# Имя варианта несёт и расцветку, и тон: "<расцветка>_<muted|warm>".
# Охристые расцветки идут в двух уровнях насыщенности, чтобы датасет покрывал
# весь разброс реальных кадров — от бледного (кадр 1) до заметно тёплого (кадр 2).
VARIANT_SHARE = {
    "two_tone_muted": 50,
    "two_tone_warm": 40,
    "patchy_muted": 45,
    "patchy_warm": 40,
    "white_grey": 65,     # белый/светло-серый песок — спорный с тентом случай
    "stone_mixed": 60,    # разноцветный щебень, всегда приглушённый
}
STONE_VARIANTS = {"stone_mixed"}

def _split(variant: str) -> tuple[str, str]:
    """'two_tone_warm' -> ('two_tone', 'warm'); у остальных тон приглушённый."""
    for tone in ("muted", "warm"):
        if variant.endswith("_" + tone):
            return variant[: -len(tone) - 1], tone
    return variant, "muted"


# ─────────────────────────── РАСЦВЕТКИ ГРУЗА ───────────────────────────
# Сдержанность цвета. Первый прогон дал кислотно-жёлтый песок: насыщенность
# внутри груза вышла 84-93 против 18-80 на реальных снимках IQoko (в среднем
# вдвое выше эталона). Поэтому к каждой расцветке добавляется явный потолок по
# насыщенности и прямой запрет на яркую жёлтую/оранжевую подачу.
TONES = {
    # Приглушённый: уровень реальных кадров 1 и 3 (насыщенность 18-22).
    "muted": (
        "COLOUR RESTRAINT — important: these colours are MUTED, DUSTY and DESATURATED, as a cheap "
        "outdoor camera records real quarry material under a film of its own dust. The difference "
        "between the colour zones stays clearly visible, but every colour is greyed-down and pale. "
        "No vivid, bright, golden or saturated colour: the sand must never look like yellow paint, "
        "mustard, turmeric, orange or a children's sandbox. If in doubt, make it paler, greyer and "
        "dustier rather than more colourful. "
    ),
    # Тёплый: уровень реального кадра 2 (насыщенность 80), но на ступень сдержаннее —
    # пользователь просил «почти как было, но чуть приглушённее».
    "warm": (
        "COLOUR — important: this load is genuinely WARM in colour, a solid earthy ochre that reads "
        "clearly yellow-beige against the grey steel, as damp quarry sand does in open sunlight. It "
        "is noticeably warmer and more colourful than plain grey sand. But it is still REAL DIRTY "
        "SAND, not paint: the colour stays earthy and slightly dusty, one step short of fully "
        "saturated. Never neon, never golden-metallic, never orange, never the flat vivid yellow of "
        "a paint swatch or a children's sandbox — think wet builder's sand on an overcast-bright "
        "day, rich but still grounded in grey. "
    ),
}

# Общая часть: разброс цвета живёт ТОЛЬКО внутри груза и не трогает ни борта,
# ни силуэт. Это важно — иначе маска разойдётся с картинкой.
_ZONE_RULE = (
    "IMPORTANT about the colour variation: it lives ENTIRELY INSIDE the load. The colour zones "
    "are a property of the material itself, not of the lighting, and they must not spill onto the "
    "steel of the body, must not cross the outline of the heap, and must not shift that outline "
    "by a single pixel. Everything IMAGE 2 marks blue stays plain steel of one consistent colour; "
    "everything it marks black stays background. "
)

# Белый песок — самое проблемное место: модель легко рисует гладкое полотно.
_NOT_FABRIC = (
    "CRITICAL — the pale material is BULK SAND, never fabric: it must read as loose granular sand "
    "with visible grain, crumbling clods, angle-of-repose slopes, loader-bucket gouges, small "
    "avalanche runnels and a rough broken surface. It must NOT look like a tarpaulin, a sheet, a "
    "cover or any draped cloth: no smooth continuous surface, no folds, no creases, no hemmed "
    "edges, no ropes, straps or eyelets, no fabric sheen, no soft rounded drape over the rails. "
    "If a viewer could mistake it for a cover thrown over the load, it is wrong. "
)

LOADS = {
    "two_tone": (
        "Load material: quarry sand dumped from two different pits, so the heap is split into two "
        "clearly different colours across its area. One part of the load is a pale, dusty, muted "
        "ochre — a greyed-down sandy beige, the colour of dry dirty sand, never a bright or "
        "golden yellow; the other part is pale whitish-grey, almost chalky sand. The boundary "
        "between them runs across the heap as a ragged, irregular, interlocking line — never a "
        "straight edge and never a soft gradient across the whole heap — with a band of mixed, "
        "streaky material along it where the two were pushed together. Both colours are clearly "
        "sand of the same coarse texture, differing in colour only. "
        + _NOT_FABRIC
    ),
    "patchy": (
        "Load material: pale dusty ochre quarry sand — a muted, greyed sandy beige, never bright or "
        "golden — covered unevenly with large irregular "
        "patches and clods of pale whitish-grey sand, scattered over the whole area of the heap — "
        "some patches a metre across, some only a bucket-wide, with ragged edges and crumbling "
        "lumps where the pale material broke up. Between the patches the ochre base shows through, "
        "and a few darker damp streaks run down the slopes. The result is a mottled, blotchy load "
        "whose colour changes many times across its surface. "
        + _NOT_FABRIC
    ),
    "white_grey": (
        "Load material: pale sand — white to light cool grey, chalky and dusty, with only faint "
        "veins and smears of warm ochre running through it in places and a few darker grey damp "
        "zones. The load reads almost white in the bright areas and light grey in the hollows, so "
        "its colour still changes noticeably across the heap. "
        + _NOT_FABRIC
    ),
    "stone_mixed": (
        "Load material: crushed rock of mixed origin, so its colour changes across the area of the "
        "heap: a dark grey, almost black base of fresh crushed basalt, with zones of lighter grey "
        "limestone chippings, muted dull rust-brown patches (dark and earthy, never orange or "
        "vivid), and scattered pale concrete "
        "and brick fragments. Pale rock dust powders some zones and not others, so the heap is "
        "visibly blotchy. The stones are angular and of mixed size, with crushed fines filling the "
        "gaps; the surface is rough and broken, never a smooth sheet. "
    ),
}

BACKGROUNDS = {
    "road": (
        "Background: the truck stands on a two-lane asphalt road running along the frame — worn "
        "grey asphalt with faded markings, a steel crash barrier or a line of posts along the "
        "verge, a few cars and lorries passing, a concrete retaining wall on one side and dense "
        "green roadside trees and bushes on the other, with a utility pole at the frame edge. "
    ),
    "quarry": (
        "Background: an open sand quarry — pale worked ground and low sandy ridges behind the "
        "truck, patches of dry grass and scrub along their tops, a distant excavator or conveyor, "
        "a strip of forest on the horizon and a wide bright sky. "
    ),
}
BG_WEIGHTS = [("road", 0.6), ("quarry", 0.4)]

# Свет обычный дневной: плоская пасмурность из прошлого датасета здесь вредна —
# она съела бы ровно те цветовые различия, ради которых датасет и делается.
_LIGHT = (
    "Lighting: ordinary bright daylight, sun fairly high, with soft natural shadows and good "
    "colour rendition — the different colours within the load must stay clearly readable as "
    "colour differences of the material, not be washed out or hidden by glare or deep shadow. "
)

_NOCOLOR = (
    "COLOUR WARNING about IMAGE 2: its red and blue are labels, not paint. Never reproduce the "
    "flat saturated red or the pure electric blue of IMAGE 2 anywhere in your output, and never "
    "let the photograph take a colour cast from it. The load takes only the natural material "
    "colours described below and is never red; the truck body is plain weathered steel. "
)


def build_prompt(engine: str, material: str, fill: str, scene: str = "road") -> str:
    """`material` здесь несёт вариант расцветки, `scene` — фон."""
    base_variant, tone = _split(material)
    fill_text = (base.FILL_TEXT["full"].format(spill="loose grains and pale dust ")
                 if fill == "full" else base.FILL_TEXT[fill])
    return (
        base._GUIDE
        + _NOCOLOR
        + base._CREST
        + base.ENGINE_HEAD[engine]
        + base._GEOMETRY
        + fill_text
        + LOADS[base_variant]
        + TONES[tone]
        + _ZONE_RULE
        + base._BODY
        + BACKGROUNDS[scene]
        + _LIGHT
        + base._STYLE
        + base.ENGINE_TAIL[engine]
    )


# ─────────────────────────── ПЛАН ───────────────────────────
def _used_stems() -> set[str]:
    used: set[str] = set()
    for p in EXCLUDE_PLANS:
        if p.exists():
            used |= {r["stem"] for r in json.loads(p.read_text(encoding="utf-8"))}
    return used


def _frames() -> list[Path]:
    out = []
    for p in sorted(SRC.glob("*.png")):
        if p.stem.endswith(("_seg", "_depth")) or "_ai" in p.stem:
            continue
        if p.with_name(p.stem + "_seg.png").is_file() and p.with_suffix(".json").is_file():
            out.append(p)
    return out


def _cargo_fraction(seg_path: Path) -> tuple[int, float]:
    seg = cv2.imread(str(seg_path))
    if seg is None:
        return 0, 0.0
    c = int(np.all(seg[:, :, ::-1] == CARGO_RGB, axis=-1).sum())
    b = int(np.all(seg[:, :, ::-1] == BODY_RGB, axis=-1).sum())
    return c, (c / (c + b) if c + b else 0.0)


def build_plan() -> list[dict]:
    rng = random.Random(SEED)
    used = _used_stems()

    loaded: list[tuple[Path, float]] = []
    for p in _frames():
        if p.stem in used:
            continue
        c, frac = _cargo_fraction(p.with_name(p.stem + "_seg.png"))
        if c >= EMPTY_CARGO_PX:
            loaded.append((p, frac))

    fulls = [t for t in loaded if t[1] >= PARTIAL_MAX_FRAC]
    partials = [t for t in loaded if t[1] < PARTIAL_MAX_FRAC]
    if len(fulls) < N_FULL or len(partials) < N_PARTIAL:
        raise SystemExit(f"не хватает кадров: полных {len(fulls)}/{N_FULL}, "
                         f"частичных {len(partials)}/{N_PARTIAL}")
    rng.shuffle(fulls)
    rng.shuffle(partials)
    picked = ([(p, "full") for p, _ in fulls[:N_FULL]]
              + [(p, "partial") for p, _ in partials[:N_PARTIAL]])
    rng.shuffle(picked)

    # Варианты расцветки раздаём ровно по заданным долям.
    bag: list[str] = []
    for variant, n in VARIANT_SHARE.items():
        bag += [variant] * n
    if len(bag) != TOTAL:
        raise SystemExit(f"сумма долей вариантов {len(bag)} != {TOTAL}")
    rng.shuffle(bag)

    plan: list[dict] = []
    for (p, fill), variant in zip(picked, bag):
        scene = rng.choices([b for b, _ in BG_WEIGHTS], [w for _, w in BG_WEIGHTS])[0]
        plan.append({
            "stem": p.stem,
            "src": str(p),
            "scene": scene,
            "fill": fill,
            "material": variant,       # пайплайн зовёт это material; тут это расцветка
            "engine": "seedream",
        })
    plan.sort(key=lambda r: (r["material"], r["stem"]))
    return plan
