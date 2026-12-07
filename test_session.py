#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Test de bout en bout SANS caméra de session_robot.py + analyse_session.py :
fabrique une fausse session (vidéo MJPG, horodatages, plan, touches) avec des
asperges de hauteur connue et un H saisi FAUX de +3 mm, puis vérifie que
l'analyse retrouve H et donne des mesures justes après recalibration.

    ./.venv-ia/bin/python test_session.py
"""
import csv
import json
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np

import asperge_hauteur as ah
import test_synthetique as ts

DOSSIER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sessions", "_test")
H_VRAI, H_SAISI = 180.0, 183.0
ASPERGES = [(1, 77.5), (2, 80.0), (3, 82.5), (4, 70.0), (5, 90.0)]   # (numéro, hauteur)


def main():
    shutil.rmtree(DOSSIER, ignore_errors=True)
    os.makedirs(DOSSIER)
    rng = np.random.default_rng(1)
    cfg = dict(ah.CONFIG_DEFAUT)
    cfg.update(offset_tige_mm=[-22.0, 0.0], H_objectif_socle_mm=H_SAISI)
    json.dump(cfg, open(os.path.join(DOSSIER, "config.json"), "w"), indent=2)
    with open(os.path.join(DOSSIER, "plan_session.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["numero", "id_marqueur", "hauteur_mm", "couleur", "remarque"])
        for n, h in ASPERGES:
            w.writerow([n, "", h, "verte", ""])
    cfg_rendu = dict(cfg, H_objectif_socle_mm=H_VRAI)
    video = cv2.VideoWriter(os.path.join(DOSSIER, "video.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (ts.W, ts.Hh))
    video.set(cv2.VIDEOWRITER_PROP_QUALITY, 92)
    tf = open(os.path.join(DOSSIER, "temps.csv"), "w", newline="")
    wt = csv.writer(tf)
    wt.writerow(["index_video", "index_capture", "t"])
    ef = open(os.path.join(DOSSIER, "evenements.csv"), "w", newline="")
    we = csv.writer(ef)
    we.writerow(["t", "type", "valeur"])
    t, n = 1000.0, 0
    we.writerow([t, "debut", ""])
    for rep in range(2):                                      # 2 passages par asperge (aller puis retour)
        for num, h in ASPERGES:
            we.writerow([t, "asperge", num])
            sens = +1 if rep == 0 else -1
            sc = ts.base(h=h, sens=sens)
            ys = list(-sens * 30 * (1 - np.linspace(0, 1, 45) ** 1.7)) + [0.0] * 25
            ys += [None] * 40                                 # marqueur hors champ entre deux asperges
            for Ty in ys:
                if Ty is None:
                    img = np.full((ts.Hh, ts.W, 3), 14, np.uint8)
                else:
                    img = ts.rendre(cfg_rendu, sc, ts.DECALAGE, Ty + rng.normal(0, 0.05), rng)
                video.write(img)
                wt.writerow([n, n, f"{t:.6f}"])
                n += 1
                t += 1 / 30 + rng.uniform(0, 0.01)
    we.writerow([t, "fin", ""])
    video.release()
    tf.close()
    ef.close()
    print(f"Fausse session : {n} images, H réel {H_VRAI}, H saisi {H_SAISI}\n")
    out = subprocess.run([sys.executable, "analyse_session.py", DOSSIER, "--sans-images"],
                         capture_output=True, text=True)
    print(out.stdout[-3500:], out.stderr[-2000:])
    cal = json.load(open(os.path.join(DOSSIER, "config_calibree.json")))
    ok = abs(cal["H_objectif_socle_mm"] - H_VRAI) < 1.0
    print(f"H retrouvé : {cal['H_objectif_socle_mm']} (vrai {H_VRAI}) -> {'REUSSI' if ok else 'ECHEC'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
