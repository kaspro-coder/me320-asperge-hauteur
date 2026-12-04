#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Test sans caméra du mode main libre : planche rendue en perspective, stylo vertical
(ou penché), caméra qui tourne autour avec des tremblements de main.

    ./.venv-ia/bin/python test_main_libre.py
"""
import math
import numpy as np
import cv2
import asperge_hauteur as ah
import main_libre as ml

K = np.array([[1000.0, 0, 640], [0, 1000.0, 360], [0, 0, 1]])
D = np.zeros(5)
DPI_MM = 8.0
PLANCHE = ml.image_planche("DICT_4X4_50", dpi=DPI_MM * 25.4)


def pose_regard(C, cible, rng):
    z = cible - C
    z /= np.linalg.norm(z)
    haut = np.array([0.0, -1.0, 0.0]) + rng.normal(0, 0.05, 3)
    x = np.cross(haut, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, -R @ C


def rendre(R, t, h, inclinaison_deg, rng, couleur=(60, 160, 90)):
    A = np.array([[1 / DPI_MM, 0, -105], [0, 1 / DPI_MM, -148.5 + ml.CENTRE_FEUILLE_Y], [0, 0, 1]])
    Hm = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ A
    img = cv2.warpPerspective(cv2.cvtColor(PLANCHE, cv2.COLOR_GRAY2BGR), Hm, (1280, 720),
                              flags=cv2.INTER_AREA, borderValue=(150, 160, 170))
    a = math.radians(inclinaison_deg)
    for zh in np.linspace(0, h, 700):
        r = 4.0 if zh < h - 12 else max(0.2, 4.0 * (h - zh) / 12)
        X = np.array([zh * math.sin(a), 0.0, -zh * math.cos(a)])
        Xc = R @ X + t
        p = K @ Xc
        p = p[:2] / p[2]
        cv2.circle(img, tuple(np.int32(p * 16)), max(1, int(1000 * r / Xc[2] * 16)), couleur, -1,
                   cv2.LINE_AA, shift=4)
    img = cv2.GaussianBlur(img, (3, 3), 0.8)
    return np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)


def essai(h, inclinaison=0.0, graine=0, n=60):
    rng = np.random.default_rng(graine)
    cfg = dict(ah.CONFIG_DEFAUT)
    pl = ml.Planche(cfg, K, D, 1.0)
    frames, raisons = [], {}
    for k in range(n):
        az = math.radians(60 + 60 * k / n) + rng.normal(0, 0.02)      # côté marqueurs (y > 0)
        th = math.radians(28 + 6 * math.sin(k / 7)) + rng.normal(0, 0.01)
        dist = 210 + rng.normal(0, 4)
        C = np.array([dist * math.sin(th) * math.cos(az), dist * math.sin(th) * math.sin(az), -dist * math.cos(th)])
        R, t = pose_regard(C, np.array([0, 0, -35.0]) + rng.normal(0, 3, 3), rng)
        img = rendre(R, t, h, inclinaison, rng)
        pose, vus, raison = pl.pose(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        if pose is None:
            raisons[raison] = raisons.get(raison, 0) + 1
            continue
        res, raison, diag = ml.mesurer_image(img, pl, pose)
        if res is None:
            raisons[raison[:40]] = raisons.get(raison[:40], 0) + 1
        else:
            frames.append(res)
    r = ml.resultat(frames)
    etat, txt = ah.decider(r, cfg)
    return r, etat, txt, raisons


if __name__ == "__main__":
    print(f"{'cas':28s} {'hauteur':>14s} {'triang.':>8s} {'vert.':>7s} {'penche':>6s} {'ouv.':>5s}  etat")
    dangers = 0
    for nom, h, inc, att in [("77.5 vertical", 77.5, 0, "COURT"), ("80.0 vertical", 80.0, 0, "COURT|INC"),
                             ("82.5 vertical", 82.5, 0, "OK"), ("80.0 penche 3 deg", 80.0, 3.0, "COURT|INC"),
                             ("100 vertical", 100.0, 0, "OK")]:
        r, etat, txt, raisons = essai(h, inc)
        g = lambda k: "—" if r.get(k) is None else f"{r[k]:.2f}"
        hm = "—" if r["h"] is None else f"{r['h']:.2f}±{r['sigma']:.2f}"
        dangers += etat == "OK" and h <= 80
        print(f"{nom:28s} {hm:>14s} {g('h_tri'):>8s} {g('h_vert'):>7s} {g('inclinaison'):>6s} "
              f"{r.get('ouverture', 0):5.0f}  {etat:5s} (attendu {att}) {r['raison'][:45]} "
              f"N={r['N']} rejets={raisons}")
    print(f"\nRécoltes à tort : {dangers}")
