#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
clothset_config.py
==================
Пятый датасет — ТКАНЬ, укрывающая кузов. Подключается флагом --dataset clothset.

Переделка старого датасета D:\\IQoko\\datasets\\dataset_segmentation_random_cloth.
Его ИИ-обработка не годится: прежний промпт просил «coarse brown burlap like a
potato sack», и ткань выходила тёплой коричневой мешковиной с зернистой
фактурой. Замер старых кадров: желтизна (R-B) +40..+49, насыщенность 95..106.
Такая ткань визуально неотличима от песка, и детектирование песка у модели
просело.

Эталоны пользователя дают ровно обратную картину — все четыре ухода в синий
и зелёный:

  тип                   BGR              sat  желтизна  текстура
  зелёная сетка     152,150,108          77     -44      23.8
  серый брезент     110,114,104          21      -6       6.0
  тёмный гладкий    133,113, 90          83     -43       2.5
  серый в складках  138,130,121          38     -17      14.9

Отсюда жёсткое правило приёмки: желтизна ткани обязана быть НЕ ВЫШЕ НУЛЯ.
Любой тёплый бежевый, песочный или коричневый — брак по определению.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np

import dataset_ai_batch as base

ROOT = Path(r"D:\IQoko\datasets\clothset")
SRC = Path(r"D:\IQoko\datasets\dataset_segmentation_random_cloth")
TOTAL = 499

SEED = 20261022
CARGO_RGB, BODY_RGB, CLOTH_RGB = (253, 2, 2), (40, 85, 243), (255, 128, 0)
CLOTH_MIN_FRAC = 0.005        # меньше этого доли кадра — считаем, что ткани нет

# Типы ткани и их доли среди кадров, где ткань есть.
CLOTH_SHARE = {
    "green_net": 95,
    "grey_canvas": 95,
    "dark_smooth": 92,
    "grey_folded": 92,
}

# ─────────────────────────── ГАЙД-МАСКА ───────────────────────────
# В этом датасете классов четыре, поэтому гайд свой, с оранжевым.
_GUIDE = (
    "You are given TWO images. IMAGE 1 is the photograph to edit. IMAGE 2 is a flat colour layout "
    "map of IMAGE 1, at the same size and perfectly aligned with it: ORANGE marks exactly where "
    "the covering cloth is, RED marks exactly where loose load material is, BLUE marks exactly "
    "where the steel truck body is, BLACK marks the background. IMAGE 2 is a geometry guide "
    "ONLY — never copy its colours, its flatness or its hard edges into your output. Use it to "
    "place the boundaries: every pixel ORANGE in IMAGE 2 must show cloth, every pixel RED must "
    "show load material, every pixel BLUE must show truck body steel, every pixel BLACK must show "
    "background. Never add cloth where IMAGE 2 has no orange, and never remove it where it has. "
)

# Замер проверочных кадров показал обе утечки цвета метки: кузов на dark_smooth
# вышел красным (BGR 72,67,114 при sat 113), на остальных синил (+15 и +29).
# Поэтому запрет расписан поклассово и дополнен прямым описанием цвета кузова.
_NOCOLOR = (
    "COLOUR WARNING about IMAGE 2 — its orange, red and blue are CLASS LABELS, not paint, and this "
    "is a frequent failure: do not let any of them tint your output. The cloth is never orange. "
    "The load is never red, pink or maroon — it is grey crushed stone. The truck body is never "
    "blue, never red: it is plain weathered steel, dark grey-brown, with rust streaks, scuffs and "
    "dried dirt, the colour of bare and painted metal that has worked for years. If any large "
    "surface in your output comes out blue, red or orange, you have copied the labels and the "
    "image is wrong. The photograph keeps natural, muted, realistic colour throughout. "
)

# Подмена ткани грузом — вторая найденная проблема: 5.7% площади ткани на
# проверочном кадре получили каменную фактуру.
_CLOTH_ONLY = (
    "THE CLOTH REGION IS CLOTH ALL THE WAY: every single pixel that IMAGE 2 marks orange shows "
    "the covering and nothing else — never stones, never gravel, never bulk material, not even in "
    "a corner, along an edge or in a shadow. The covering is one continuous sheet across that "
    "whole region. Where the load lies under an opaque covering it is completely hidden; only a "
    "see-through net lets what is underneath show, and even then the mesh of the net is visible "
    "over it everywhere. "
)

# Главное требование датасета. Прошлая версия провалилась именно здесь.
# Замер показал, что модель красит ткань в 1.4-2.2 раза насыщеннее эталона
# (хуже всего серый брезент: 22 у эталона против 49). Отсюда отдельный блок.
_DESATURATE = (
    "SATURATION — read this twice: the cloth is FAR less colourful than you would instinctively "
    "paint it. Whatever hue it has is only a whisper over neutral grey, as if the photograph had "
    "most of its saturation removed. The fabric is faded, chalky, dusty and worn out by weather; "
    "its colour is a tint, not a paint. Err strongly on the side of grey: a covering that looks "
    "flat, drab and almost colourless is correct, and anything that looks vivid, rich, glossy, "
    "candy-coloured or freshly manufactured is wrong. "
)

_NOT_SAND = (
    "CRITICAL — THE CLOTH MUST NEVER LOOK LIKE SAND OR GRAVEL. This is the single most important "
    "rule of this image: a previous attempt made the covering out of coarse brown burlap, and the "
    "result was indistinguishable from a heap of sand, which is unacceptable. Therefore: the cloth "
    "is NEVER warm beige, NEVER tan, NEVER sandy, NEVER ochre, NEVER brown, NEVER golden. It never "
    "has a granular, grainy or crumbly surface. It is never hessian, burlap, sacking or jute. Its "
    "colour always leans COOL — grey, blue-grey, slate or green — never warm. It must read "
    "unmistakably as a manufactured textile sheet: a continuous surface that bends and creases "
    "instead of crumbling, with hemmed edges, stitched seams, metal grommets or eyelets, "
    "tie-down ropes or straps, and the slight sheen of coated fabric. If a viewer could mistake "
    "any part of the covering for bulk material, the image is wrong. "
)

CLOTHS = {
    # фото 1: полупрозрачная зелёная сетка поверх щебня
    "green_net": (
        "The covering is a SEMI-TRANSPARENT GREEN MESH NET — a knitted polypropylene debris net in "
        "a DUSTY SAGE SEA-GREEN. The net is clearly and recognisably GREEN at a glance — that is its "
        "defining feature — but the green is soft and weathered, like a net that has worked a few "
        "seasons outdoors: never emerald, never neon, never vivid, yet never drained to plain grey "
        "either. It is stretched over the load and lashed down at "
        "the rails. It is see-through: the crushed stone underneath shows clearly through the mesh "
        "everywhere, its individual stones readable but veiled and tinted green by the net, with "
        "the weave pattern visible as a fine regular grid lying over them. The net is tight over "
        "the crest and sags slightly into the hollows; its edges are bound with webbing and tied "
        "with cord. The green is clearly green-blue in cast, never yellow-green and never olive. "
    ),
    # фото 2: плотный серый брезент, темнее и холоднее прежнего ИИ-результата
    "grey_canvas": (
        "The covering is a HEAVY OPAQUE GREY CANVAS TARPAULIN — thick, stiff, dirty workwear "
        "canvas in a flat neutral mid-grey that is COMPLETELY COLOURLESS — the grey of worn "
        "concrete or a dirty cement sack, with NO BLUE IN IT AT ALL (a blue-grey tarpaulin is "
        "wrong), no green, "
        "no green and no warm cast whatsoever, like a black-and-white photograph of cloth, with "
        "darker grey patches where it is damp or soiled. It is fully opaque: nothing of "
        "what lies under it is visible. The surface is dense and matte with a fine tight weave "
        "that reads as cloth, not as grain, plus dirt smears, old stains, creases pressed in from "
        "folding, frayed hems, stitched edge bands and rope loops. Keep it DARK and NEUTRAL — "
        "distinctly darker and far less yellow than a beige tarpaulin; if it looks sandy or tan, "
        "it is wrong. "
    ),
    # фото 3: гладкий тёмный сине-серый тент почти без складок
    "dark_smooth": (
        "The covering is a SMOOTH GREY TARPAULIN WITH ONLY A HINT OF BLUE — a coated PVC sheet that "
        "is overwhelmingly plain grey at a MEDIUM tone — about as light or dark as the dry asphalt of the yard around the truck, and clearly darker than the overcast sky. Not a pale pastel sheet, and not a near-black one either: a plain mid-grey with only a faint cool tinge, dull and chalky, with no richness and no glow. Never baby-blue, never icy, never deep navy or charcoal. "
        "The blue in it is a faint cool tinge and nothing more: it must look like weathered grey "
        "vinyl, NOT like blue or teal plastic. Never saturated, never glossy, never rich, never "
        "navy. It is pulled tight and nearly flat over the whole load, with only a few soft broad "
        "creases and a gentle sag between the tie points. The surface is smooth and faintly "
        "sheened, almost without texture, like heavy vinyl; it shows a factory-welded seam line, "
        "hemmed edges with metal eyelets and a tensioning strap. Colour is clearly blue-leaning "
        "and desaturated, from charcoal to dusty slate; it must never warm up towards brown. "
    ),
    # фото 4: серо-зелёный тент с продольными складками
    "grey_folded": (
        "The covering is a GREY-GREEN TARPAULIN GATHERED INTO STRONG LENGTHWISE FOLDS — a heavy "
        "coated sheet pulled along the body so that deep parallel pleats and ridges run the length "
        "of the load, catching light on their tops and going dark in the gullies between them. The "
        "fabric is GREY FIRST, with green only as a faint tinge on top of it — never olive, never khaki, never army-green; think a grey tarp that has gone slightly green with age. It is dusty, chalky and worn, "
        "clearly darker than a pale tarp, with a seam running "
        "across it, hemmed edges and tie-downs at the sides. The folds are soft and fabric-like, "
        "wide and rounded, never sharp, never crumbly, and the colour stays cool and neutral. "
    ),
}

_NO_CLOTH = (
    "There is NO cloth in this frame: IMAGE 2 has no orange at all. Do not add any tarpaulin, net, "
    "sheet or cover anywhere. "
)

_LOAD = (
    "Load material (where IMAGE 2 is red): crushed grey stone and broken concrete rubble, angular "
    "pieces of mixed size with dusty fines between them — muted and cool in colour, re-textured in "
    "place with the same outline, crest and relief, exactly the same pixels. "
)

_BACKGROUND = (
    "Background: a heavy-industry transfer yard — worn asphalt and packed dirt, concrete barrier "
    "blocks, other dump trucks, stacks of material, portacabins and sheds, a weighbridge with its "
    "control box, metal guardrails along the road. "
)

# Солнце задирало насыщенность ткани в полтора-два раза против эталона,
# поэтому свет здесь плоский: он и соответствует реальным кадрам, и сам по себе
# гасит цвет.
_LIGHT = (
    "Lighting: flat, overcast daylight — a dull grey-white sky, no direct sun, no bright "
    "highlights and no hard shadows, only soft shading that reveals the folds of the cloth. This "
    "dull light drains colour out of everything in the frame: the whole photograph is low in "
    "saturation and slightly hazy, as a cheap camera records a working yard on a grey day. "
)


# На кадрах, где ткань занимает почти весь кадр, модель отказывалась рисовать
# крупный план полотна и подставляла двор с тентом в углу — маска расходилась
# целиком (cloth -96). Для таких кадров fill = "closeup" и отдельная подсказка.
_CLOSEUP = (
    "FRAMING — this shot is an EXTREME CLOSE-UP OF THE COVERING: the cloth fills almost the entire "
    "frame, edge to edge, and there is little or no background, sky, ground or truck visible "
    "anywhere. Do not invent a wide view of a yard with a small tarpaulin in it. Fill the frame "
    "with the fabric itself, exactly as IMAGE 2 shows, so that its folds and weave are seen from "
    "very close, and show background only in whatever narrow sliver IMAGE 2 leaves black. "
)


# Зеркальный отказ к _CLOSEUP: когда ткань в маске — небольшой лоскут, модель
# достраивает из него целый тент и укрывает им борт, который размечен как кузов.
# Метрика этого не видит (силуэт кузова на месте, меняется только заливка),
# поэтому лечим промптом: fill == "smallcloth".
_SMALL_CLOTH = (
    "SIZE OF THE COVERING — this is the usual mistake here, read it carefully: the cloth in this "
    "frame is only a SMALL PIECE, a loose scrap or a narrow strip lying where IMAGE 2 marks "
    "orange, and nothing more. Do NOT grow it into a full tarpaulin. Do NOT drape it down over "
    "the side walls, the far wall or the load. Do NOT let any fabric appear below or beyond the "
    "orange area. Every wall of the body outside that small orange patch is BARE STEEL — dark, "
    "ribbed, rusty, scratched metal — and every part of the load outside it is bare material. The "
    "covering ends exactly at the edge of the orange region, abruptly, and the steel continues "
    "from there. "
)


def build_prompt(engine: str, material: str, fill: str, scene: str = "yard") -> str:
    """`material` несёт тип ткани либо 'none' для кадров без неё,
    `fill` == "closeup" помечает кадры, где ткань заполняет почти весь кадр."""
    cloth = (_NO_CLOTH if material == "none"
             else CLOTHS[material] + _DESATURATE + _NOT_SAND)
    return (
        _GUIDE
        + _NOCOLOR
        + base.ENGINE_HEAD[engine]
        + base._GEOMETRY
        + "The cloth, if present, keeps every fold, wrinkle and edge exactly where it is: do not "
          "smooth it, do not re-drape it, do not move it. Only its material and colour change. "
        + cloth
        + (_CLOTH_ONLY if material != "none" else "")
        + (_CLOSEUP if fill == "closeup" else "")
        + (_SMALL_CLOTH if fill == "smallcloth" else "")
        + _LOAD
        + base._BODY
        + _BACKGROUND
        + _LIGHT
        + base._STYLE
        + base.ENGINE_TAIL[engine]
    )


# ─────────────────────────── ПЛАН ───────────────────────────
def _frames() -> list[Path]:
    out = []
    for p in sorted(SRC.glob("*.png")):
        if p.stem.endswith(("_seg", "_depth")) or "_ai" in p.stem:
            continue
        if p.with_name(p.stem + "_seg.png").is_file() and p.with_suffix(".json").is_file():
            out.append(p)
    return out


def _cloth_fraction(seg_path: Path) -> float:
    seg = cv2.imread(str(seg_path))
    if seg is None:
        return 0.0
    m = np.all(seg[:, :, ::-1] == CLOTH_RGB, axis=-1)
    return float(m.sum()) / m.size


def build_plan() -> list[dict]:
    rng = random.Random(SEED)
    with_cloth, without = [], []
    for p in _frames():
        frac = _cloth_fraction(p.with_name(p.stem + "_seg.png"))
        (with_cloth if frac >= CLOTH_MIN_FRAC else without).append((p, frac))

    bag: list[str] = []
    for t, n in CLOTH_SHARE.items():
        bag += [t] * n
    if len(bag) < len(with_cloth):
        bag += [rng.choice(list(CLOTH_SHARE)) for _ in range(len(with_cloth) - len(bag))]
    bag = bag[:len(with_cloth)]
    rng.shuffle(bag)
    rng.shuffle(with_cloth)

    plan = [{"stem": p.stem, "src": str(p), "scene": "yard",
             "fill": "full", "material": t, "engine": "seedream",
             "cloth_frac": round(f, 4)}
            for (p, f), t in zip(with_cloth, bag)]
    plan += [{"stem": p.stem, "src": str(p), "scene": "yard",
              "fill": "full", "material": "none", "engine": "seedream",
              "cloth_frac": round(f, 4)}
             for p, f in without]
    plan.sort(key=lambda r: (r["material"], r["stem"]))
    return plan
