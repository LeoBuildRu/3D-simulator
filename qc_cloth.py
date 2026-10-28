#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
qc_cloth.py
===========
Приёмка датасета с тканью по двум специфичным для него отказам.

1) ПОДМЕНА ТКАНИ ГРУЗОМ. Модель иногда рисует внутри области cloth кусок
   щебня. На проверочном кадре так ушло 5.7% площади ткани. Ловим по локальному
   контрасту: сыпучий материал даёт резкую мелкую фактуру, полотно — плавную.
   Исключение — green_net: он полупрозрачный, сквозь него намеренно видны камни,
   и высокий контраст там норма, поэтому сетка этой проверкой не меряется.

2) ПРОТЕЧКА ЦВЕТА МЕТКИ. Красный из cargo и синий из cuzov подмешивались в
   соседние классы: на одном кадре кузов вышел красным (BGR 72,67,114, sat 113).
   Меряем насыщенность и знак разницы каналов по каждому классу.

Цвет и оттенок самой ткани здесь НЕ проверяются: разброс по тону — ожидаемое
свойство датасета, браковать по нему не нужно.

Запуск:
  python qc_cloth.py [--dataset clothset] [--redo-out файл]
"""

from __future__ import annotations

import argparse
import json
import pathlib

import cv2
import numpy as np

ROOTS = {"clothset": pathlib.Path(r"D:\IQoko\datasets\clothset\result")}
CARGO, BODY, CLOTH = (253, 2, 2), (40, 85, 243), (255, 128, 0)

ROUGH_THRESHOLD = 18      # локальный контраст, выше которого пиксель «каменный»
# Считаем не общую долю шероховатых пикселей (её задирает плетение холста), а
# размер самого крупного СВЯЗНОГО пятна такой фактуры: подмена ткани грузом —
# это всегда компактный кусок щебня, а не равномерная зернистость полотна.
BLOB_MAX_FRAC = 0.06      # доля площади ткани в одном пятне, выше которой брак
MIN_PX = 3000

# Пороги насыщенности разведены по классам: ржавый кузов законно насыщеннее,
# чем серый щебень, который не должен быть цветным вовсе.
LEAK_SAT = {"cargo": 110, "body": 130, "cloth": 115}


def masks(seg):
    return {name: np.all(seg[:, :, ::-1] == rgb, axis=-1)
            for name, rgb in (("cargo", CARGO), ("body", BODY), ("cloth", CLOTH))}


def final_path(stage: pathlib.Path, stem: str):
    for suf in ("_ai_fix", "_ai"):
        p = stage / f"{stem}{suf}.png"
        if p.exists():
            return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(ROOTS), default="clothset")
    ap.add_argument("--redo-out", default=None)
    args = ap.parse_args()

    root = ROOTS[args.dataset]
    stage = root / "_stage"
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))

    rows = []
    for i, rec in enumerate(plan, 1):
        stem, variant = rec["stem"], rec["material"]
        p = final_path(stage, stem)
        seg = cv2.imread(str(stage / f"{stem}_seg.png"))
        if p is None or seg is None:
            continue
        ai = cv2.imread(str(p))
        if ai is None:
            continue
        if ai.shape[:2] != seg.shape[:2]:
            ai = cv2.resize(ai, (seg.shape[1], seg.shape[0]), interpolation=cv2.INTER_AREA)
        m = masks(seg)
        hsv = cv2.cvtColor(ai, cv2.COLOR_BGR2HSV)
        g = cv2.cvtColor(ai, cv2.COLOR_BGR2GRAY).astype(np.float32)
        mu = cv2.blur(g, (9, 9))
        sd = np.sqrt(np.maximum(cv2.blur(g * g, (9, 9)) - mu * mu, 0))

        r = {"stem": stem, "variant": variant}
        # сетка полупрозрачна — камни под ней видны намеренно
        if m["cloth"].sum() > MIN_PX and variant != "green_net":
            rough = (m["cloth"] & (sd > ROUGH_THRESHOLD)).astype(np.uint8)
            rough = cv2.morphologyEx(rough, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
            n, _, stats, _ = cv2.connectedComponentsWithStats(rough, 8)
            biggest = int(stats[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0
            r["blob"] = biggest / float(m["cloth"].sum())
        for name in ("cargo", "body", "cloth"):
            if m[name].sum() <= MIN_PX:
                continue
            px = ai[m[name]]
            b, gg, rr = (px[:, k].astype(float).mean() for k in range(3))
            r[f"{name}_sat"] = float(hsv[:, :, 1][m[name]].mean())
            r[f"{name}_rb"] = float(rr - b)        # + красный, − синий
        rows.append(r)
        if i % 100 == 0:
            print(f"  {i}/{len(plan)}", flush=True)

    print(f"\nпроверено кадров: {len(rows)}")

    rough = [x for x in rows if "blob" in x]
    if rough:
        v = np.array([x["blob"] for x in rough])
        print("\n=== подмена ткани грузом (без green_net) ===")
        print(f"  крупнейшее пятно каменной фактуры: медиана {np.median(v):.1%}  "
              f"p95 {np.percentile(v, 95):.1%}  макс {v.max():.1%}")
        bad_rough = [x for x in rough if x["blob"] > BLOB_MAX_FRAC]
        print(f"  кадров выше {BLOB_MAX_FRAC:.0%}: {len(bad_rough)}")
        for x in sorted(bad_rough, key=lambda z: -z["blob"])[:10]:
            print(f"     {x['blob']:.1%}  {x['variant']:<12} {x['stem']}")
    else:
        bad_rough = []

    print("\n=== протечка цвета метки ===")
    leaks = []
    for name, label in (("cargo", "красный в груз"), ("body", "синий/красный в кузов"),
                        ("cloth", "оранжевый в ткань")):
        q = [x for x in rows if f"{name}_sat" in x]
        if not q:
            continue
        s = np.array([x[f"{name}_sat"] for x in q])
        thr = LEAK_SAT[name]
        over = [x for x in q if x[f"{name}_sat"] > thr]
        leaks += [x["stem"] for x in over]
        print(f"  {label:<24} насыщенность медиана {np.median(s):3.0f} "
              f"макс {s.max():3.0f} | выше {thr}: {len(over)}")
        for x in sorted(over, key=lambda z: -z[f"{name}_sat"])[:5]:
            print(f"     sat {x[f'{name}_sat']:3.0f}  R-B {x[f'{name}_rb']:+4.0f}  "
                  f"{x['variant']:<12} {x['stem']}")

    bad = sorted({x["stem"] for x in bad_rough} | set(leaks))
    print(f"\nвсего на перегенерацию: {len(bad)}")
    if args.redo_out:
        pathlib.Path(args.redo_out).write_text(" ".join(bad), encoding="utf-8")
        print(f"список записан: {args.redo_out}")
    (root / "qc_cloth.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False),
                                        encoding="utf-8")


if __name__ == "__main__":
    main()
