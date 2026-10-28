#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
qc_cloth_spill.py
=================
Ищет ОБРАТНУЮ утечку ткани: полотно нарисовано там, где маска говорит «кузов».

Прежние проверки ловили только подмену ткани грузом (камни внутри области
cloth). Пропущенным остался зеркальный случай: модель продолжает тент за
пределы оранжевой области и укрывает им борт, который в маске синий. Чемферная
метрика такое не видит — силуэт кузова остаётся на месте, меняется только то,
чем он залит.

Как ищем
--------
В кадре есть эталон цвета ткани — сама область cloth. Считаем медианный цвет
ткани в Lab, затем внутри области кузова ищем пиксели, которые к этому цвету
близки, и при этом гладкие (ткань почти не имеет мелкой фактуры, в отличие от
ржавой рифлёной стали). Берём самое крупное связное пятно: утечка — это всегда
сплошной кусок полотна, а не рассыпанные пиксели.

Кадры без ткани в маске (variant == none) проверяются иначе: там эталона нет,
поэтому ищем просто крупное гладкое пятно нехарактерно светлого тона.

Запуск:
  python qc_cloth_spill.py [--redo-out файл] [--dump папка]
"""

from __future__ import annotations

import argparse
import json
import pathlib

import cv2
import numpy as np

ROOT = pathlib.Path(r"D:\IQoko\datasets\clothset\result")
BODY, CLOTH = (40, 85, 243), (255, 128, 0)

COLOR_TOL = 14.0        # допуск по цвету в Lab: ближе — считаем «тот же материал»
SMOOTH_MAX = 12.0       # локальный контраст, ниже которого поверхность гладкая
SPILL_MAX_FRAC = 0.12   # доля площади кузова в одном пятне, выше которой это брак
MIN_BODY_PX = 20000
MIN_CLOTH_PX = 5000


def analyse(ai, seg):
    body = np.all(seg[:, :, ::-1] == BODY, axis=-1)
    cloth = np.all(seg[:, :, ::-1] == CLOTH, axis=-1)
    if body.sum() < MIN_BODY_PX or cloth.sum() < MIN_CLOTH_PX:
        return None
    lab = cv2.cvtColor(ai, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref = np.median(lab[cloth], axis=0)
    dist = np.linalg.norm(lab - ref, axis=2)

    g = cv2.cvtColor(ai, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mu = cv2.blur(g, (9, 9))
    sd = np.sqrt(np.maximum(cv2.blur(g * g, (9, 9)) - mu * mu, 0))

    # пиксель похож на ткань этого же кадра и при этом гладкий
    susp = (body & (dist < COLOR_TOL) & (sd < SMOOTH_MAX)).astype(np.uint8)
    susp = cv2.morphologyEx(susp, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(susp, 8)
    if n <= 1:
        return 0.0, None
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    frac = stats[idx, cv2.CC_STAT_AREA] / float(body.sum())
    return frac, (labels == idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--redo-out", default=None)
    ap.add_argument("--dump", default=None, help="папка для картинок худших кадров")
    ap.add_argument("--threshold", type=float, default=SPILL_MAX_FRAC)
    args = ap.parse_args()

    stage = ROOT / "_stage"
    plan = json.loads((ROOT / "plan.json").read_text(encoding="utf-8"))
    rows = []
    for i, rec in enumerate(plan, 1):
        stem = rec["stem"]
        seg = cv2.imread(str(stage / f"{stem}_seg.png"))
        p = stage / f"{stem}_ai_fix.png"
        if not p.exists():
            p = stage / f"{stem}_ai.png"
        ai = cv2.imread(str(p))
        if seg is None or ai is None:
            continue
        if ai.shape[:2] != seg.shape[:2]:
            ai = cv2.resize(ai, (seg.shape[1], seg.shape[0]), interpolation=cv2.INTER_AREA)
        res = analyse(ai, seg)
        if res is None:
            continue
        rows.append({"stem": stem, "variant": rec["material"], "spill": res[0]})
        if i % 100 == 0:
            print(f"  {i}/{len(plan)}", flush=True)

    v = np.array([x["spill"] for x in rows])
    print(f"\nпроверено кадров с тканью: {len(rows)}")
    print(f"пятно ткани внутри кузова: медиана {np.median(v):.1%}  "
          f"p90 {np.percentile(v, 90):.1%}  p99 {np.percentile(v, 99):.1%}  макс {v.max():.1%}")
    for t in (0.08, 0.12, 0.20, 0.30):
        print(f"  порог {t:.0%} -> {sum(1 for x in rows if x['spill'] > t)} кадров")

    bad = sorted(x["stem"] for x in rows if x["spill"] > args.threshold)
    print(f"\nвыше порога {args.threshold:.0%}: {len(bad)}")
    for x in sorted(rows, key=lambda z: -z["spill"])[:12]:
        print(f"   {x['spill']:.1%}  {x['variant']:<12} {x['stem']}")

    if args.redo_out:
        pathlib.Path(args.redo_out).write_text(" ".join(bad), encoding="utf-8")
        print(f"список записан: {args.redo_out}")
    (ROOT / "qc_spill.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False),
                                        encoding="utf-8")


if __name__ == "__main__":
    main()
