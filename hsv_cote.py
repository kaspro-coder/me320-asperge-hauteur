#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Mesure de hauteur d'asperge en VUE DE CÔTÉ par seuillage HSV.

La caméra regarde l'asperge de côté (fixe). On sélectionne à la souris une zone
qui contient l'asperge ET le haut de son socle. Dans cette zone, les pixels de la
couleur de l'asperge (HSV) forment une silhouette ; sa longueur en pixels, le long
de son axe principal, est médiane sur les ~20 dernières images.

Étalonnage : asperges de hauteur connue dans le MÊME socle -> touche c, taper la
hauteur. 1 point = facteur d'échelle ; >= 2 points = droite h = a*px + b (absorbe la
partie cachée dans le socle et la perspective). Sauvé dans hsv_calib.json.

    ./.venv-ia/bin/python hsv_cote.py              # caméra de config_asperge.json
    ./.venv-ia/bin/python hsv_cote.py --video sessions/.../video.avi

Touches : i inverser pointe/base (si la ligne 80 mm est du mauvais côté)
          z nouvelle zone | v asperge verte | n asperge noire | c étalonner (hauteur connue)
          e effacer l'étalonnage | m enregistrer la mesure (vraie hauteur demandée) | s photo | q quitter
Les curseurs de la fenêtre "HSV" règlent les seuils (masque affiché en petit).
"""
import argparse
import csv
import json
import os
import time
from collections import deque

import cv2
import numpy as np

import asperge_hauteur as ah

DOSSIER = os.path.dirname(os.path.abspath(__file__))
F_CALIB = os.path.join(DOSSIER, "hsv_calib.json")
F_MES = os.path.join(DOSSIER, "mesures_hsv.csv")
SEUILS = {   # Hmin Hmax Smin Smax Vmin Vmax  (OpenCV : H 0-179)
    "verte": [35, 95, 60, 255, 40, 255],
    "noire": [0, 179, 0, 120, 0, 70],
}
NOMS = ["H min", "H max", "S min", "S max", "V min", "V max"]
FEN, FEN_HSV = "HAUTEUR VUE DE COTE (HSV)", "HSV"


def charger_calib():
    if os.path.exists(F_CALIB):
        return json.load(open(F_CALIB))
    return {"points": []}


SOCLE_MM = {"verte": 0.0, "noire": 0.0}   # socle compté dans la silhouette (même couleur)


def modele(calib):
    """Longueur de silhouette (mm) = a*px + b ; hauteur = a*px + b - socle(couleur)."""
    pts = calib["points"]
    if not pts:
        return None
    px = np.array([p[0] for p in pts], float)
    mm = np.array([p[1] + SOCLE_MM.get(p[2] if len(p) > 2 else "verte", 0.0) for p in pts], float)
    if len(pts) == 1 or np.ptp(px) < 5:
        a = float(np.mean(mm / px))
        return a, 0.0, None
    A = np.column_stack([px, np.ones_like(px)])
    (a, b), *_ = np.linalg.lstsq(A, mm, rcond=None)
    res = mm - (a * px + b)
    rms = float(np.sqrt(np.mean(res ** 2))) if len(pts) > 2 else None
    return float(a), float(b), rms


def mesurer(img, zone, s):
    mesurer.raison = "aucune silhouette de cette couleur"
    """Retourne (longueur_px, haut, bas, masque_zone) ou None."""
    x, y, w, h = zone
    sous = img[y:y + h, x:x + w]
    hsv = cv2.cvtColor(sous, cv2.COLOR_BGR2HSV)
    if s[0] <= s[1]:
        m = cv2.inRange(hsv, (s[0], s[2], s[4]), (s[1], s[3], s[5]))
    else:                                   # teinte qui passe par 0 (rouge)
        m = cv2.inRange(hsv, (s[0], s[2], s[4]), (179, s[3], s[5])) | \
            cv2.inRange(hsv, (0, s[2], s[4]), (s[1], s[3], s[5]))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None, m
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[i, cv2.CC_STAT_AREA] < 80:
        return None, m
    ys, xs = np.nonzero(lab == i)
    pts = np.column_stack([xs, ys]).astype(np.float32)
    # axe robuste (Huber) : les pixels parasites collés au bord pèsent peu
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    c = np.array([x0, y0], np.float32)
    u = np.array([vx, vy], np.float32)
    u = u if (u[1] > 0 or (u[1] == 0 and u[0] > 0)) else -u
    perp = np.abs((pts - c) @ np.array([-u[1], u[0]]))
    rayon = np.percentile(perp, 90)
    pts = pts[perp <= rayon * 1.5 + 2]       # on ne garde que la bande de l'asperge
    t = (pts - c) @ u
    # extrémités robustes : on ignore 0,2 % des pixels isolés de chaque côté
    t0, t1 = np.percentile(t, 0.2), np.percentile(t, 99.8)
    haut = c + t0 * u + np.array([x, y])
    bas = c + t1 * u + np.array([x, y])
    masque = np.zeros(lab.shape, np.uint8)
    masque[lab == i] = 255
    # une extrémité collée au bord de la zone = silhouette coupée (socle, pince… de même couleur)
    for nom, p in (("haut/gauche", c + t0 * u), ("bas/droite", c + t1 * u)):
        if p[0] < 3 or p[1] < 3 or p[0] > w - 4 or p[1] > h - 4:
            mesurer.raison = (f"COUPE au bord de la zone ({nom}) : la silhouette continue "
                              f"(socle ou piece de meme couleur collee) -> fond blanc ou zone plus large")
            return None, masque
    mesurer.raison = ""
    # la pointe est l'extrémité la plus FINE (moins de pixels dans les 12 % du bout)
    d = 0.04 * (t1 - t0)
    if np.count_nonzero(t < t0 + d) < np.count_nonzero(t > t1 - d):
        return (float(t1 - t0), haut, bas), masque          # pointe, base
    return (float(t1 - t0), bas, haut), masque


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", help="rejouer une vidéo au lieu de la caméra")
    ap.add_argument("--couleur", choices=list(SEUILS), default="verte")
    ap.add_argument("--socle-mm", type=float, default=0.0, help="épaisseur du socle noir (mm)")
    ap.add_argument("--n", type=int, default=20, help="images pour la médiane")
    a = ap.parse_args()
    SOCLE_MM["noire"] = a.socle_mm
    cfg = ah.charger_config()
    cap = cv2.VideoCapture(a.video) if a.video else \
        ah.ouvrir_camera(cfg["camera_index"], cfg["largeur_image"], cfg["hauteur_image"])
    if cap is None:
        raise SystemExit("Caméra introuvable")
    calib = charger_calib()
    couleur = a.couleur
    s = list(SEUILS[couleur])
    cv2.namedWindow(FEN, cv2.WINDOW_NORMAL)
    cv2.namedWindow(FEN_HSV, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(FEN_HSV, 400, 300)

    def poser_curseurs():
        for k, nom in enumerate(NOMS):
            cv2.setTrackbarPos(nom, FEN_HSV, s[k])
    for k, nom in enumerate(NOMS):
        cv2.createTrackbar(nom, FEN_HSV, s[k], 179 if k < 2 else 255, lambda v: None)
    ok, img = cap.read()
    print("Sélectionne la zone (asperge + haut du socle) puis ENTRÉE")
    zone = cv2.selectROI(FEN, img, showCrosshair=False)
    hist = deque(maxlen=a.n)
    nouveau = not os.path.exists(F_MES)
    fcsv = open(F_MES, "a", newline="")
    w = csv.writer(fcsv)
    if nouveau:
        w.writerow(["date", "couleur", "longueur_px", "sigma_px", "h_mm", "vraie_mm", "erreur_mm", "a", "b"])
    inverser = False
    base_ref = np.array(calib["base_ref"]) if "base_ref" in calib else None
    saisie = None            # (action, texte tapé) : la hauteur se tape DANS la fenêtre
    while True:
        ok, img = cap.read()
        if not ok:
            if a.video:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            break
        s = [cv2.getTrackbarPos(nom, FEN_HSV) for nom in NOMS]
        aff = img.copy()
        x, y, wz, hz = zone
        cv2.rectangle(aff, (x, y), (x + wz, y + hz), (255, 255, 0), 1)
        res, masque = (None, None) if wz == 0 else mesurer(img, zone, s)
        if res:
            L, haut, bas = res                  # haut = POINTE, bas = BASE
            # base stable : le bout le plus proche de la base précédente (ou de celle choisie avec i)
            if base_ref is not None and np.linalg.norm(haut - base_ref) < np.linalg.norm(bas - base_ref):
                haut, bas = bas, haut
            if inverser:
                haut, bas = bas, haut
                inverser = False
            base_ref = bas.copy()
            calib["base_ref"] = [float(bas[0]), float(bas[1])]
            hist.append(L)
            cv2.line(aff, tuple(np.int32(haut)), tuple(np.int32(bas)), (0, 0, 255), 2)
            cv2.drawMarker(aff, tuple(np.int32(haut)), (0, 255, 255), cv2.MARKER_CROSS, 20, 2)
            cv2.drawMarker(aff, tuple(np.int32(bas)), (255, 0, 255), cv2.MARKER_CROSS, 20, 2)
        else:
            hist.clear()
        if masque is not None and wz:
            vignette = cv2.cvtColor(masque, cv2.COLOR_GRAY2BGR)
            hh = 240
            ww = max(1, int(vignette.shape[1] * hh / vignette.shape[0]))
            vignette = cv2.resize(vignette, (min(ww, 400), hh))
            aff[aff.shape[0] - hh:, aff.shape[1] - vignette.shape[1]:] = vignette
        mod = modele(calib)
        if res and mod and mod[0] > 0:
            u = (haut - bas) / max(np.linalg.norm(haut - bas), 1e-6)
            nrm = np.array([-u[1], u[0]])
            for hmm, ep, coul_l, lg in ((77.5, 1, (200, 200, 200), 18), (82.5, 1, (200, 200, 200), 18),
                                        (80.0, 3, (0, 0, 255), 45)):
                p = bas + (hmm + SOCLE_MM[couleur] - mod[1]) / mod[0] * u
                cv2.line(aff, tuple(np.int32(p - lg * nrm)), tuple(np.int32(p + lg * nrm)), coul_l, ep, cv2.LINE_AA)
                if hmm == 80.0:
                    q = tuple(np.int32(p + (lg + 10) * nrm))
                    for ep2, c2 in ((5, (0, 0, 0)), (2, coul_l)):
                        cv2.putText(aff, "80 mm : au-dela = RECOLTE", q, cv2.FONT_HERSHEY_SIMPLEX, 0.6, c2, ep2)
        lignes = [f"couleur : {couleur} (socle {SOCLE_MM[couleur]:g} mm retire)   etalonnage : {len(calib['points'])} point(s)"
                  + (f"  (rms {mod[2]:.2f} mm)" if mod and mod[2] is not None else "")]
        h_mm = sig_mm = None
        if len(hist) >= max(5, a.n // 2):
            Lm = float(np.median(hist))
            sig = float(1.2533 * np.std(hist) / np.sqrt(len(hist)))
            lignes.append(f"longueur : {Lm:.1f} px  (+/- {sig:.2f})")
            if mod:
                h_mm = mod[0] * Lm + mod[1] - SOCLE_MM[couleur]
                sig_mm = abs(mod[0]) * max(sig, 0.3)
                if h_mm - 2 * sig_mm > 81.25:
                    etat, coul = "RECOLTER (> 80)", (0, 200, 0)
                elif h_mm + 2 * sig_mm < 81.25:
                    etat, coul = "LAISSER (<= 80)", (0, 0, 230)
                else:
                    etat, coul = "INCERTAIN", (0, 165, 255)
                lignes.append(f"HAUTEUR : {h_mm:.2f} +/- {sig_mm:.2f} mm   {etat}")
            else:
                coul = (0, 165, 255)
                lignes.append("pas etalonne : asperge connue + touche c")
        else:
            coul = (0, 165, 255)
            lignes.append(getattr(mesurer, "raison", "") or "pas de silhouette stable : zone (z), couleur (v/n), curseurs HSV")
        if saisie:
            lignes.insert(0, f"{'ETALONNAGE' if saisie[0] == 'c' else 'MESURE'} - vraie hauteur en mm : "
                             f"{saisie[1]}_   (ENTREE valider, ECHAP annuler"
                             f"{', ENTREE vide = inconnue' if saisie[0] == 'm' else ''})")
        for k, t in enumerate(lignes):
            ah.texte(aff, t, 30 + 32 * k, coul if k == len(lignes) - 1 else (255, 255, 255), 0.8)
        cv2.imshow(FEN, aff)
        k = cv2.waitKey(1 if not a.video else 30) & 0xFF
        if saisie and k != 255:
            if k in (13, 10):
                act, txt = saisie
                saisie = None
                Lm = float(np.median(hist)) if len(hist) >= 5 else None
                try:
                    v = float(txt.replace(",", ".")) if txt else None
                except ValueError:
                    print("  saisie invalide")
                    continue
                if act == "c" and v and Lm:
                    calib["points"].append([Lm, v, couleur])
                    json.dump(calib, open(F_CALIB, "w"), indent=2)
                    print(f"  étalonnage : {Lm:.1f} px = {v} mm ; modèle {modele(calib)}")
                elif act == "m" and h_mm is not None:
                    w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), couleur, f"{Lm:.2f}", f"{np.std(hist):.2f}",
                                f"{h_mm:.2f}", v if v else "", f"{h_mm - v:+.2f}" if v else "", mod[0], mod[1]])
                    fcsv.flush()
                    print(f"  mesure {h_mm:.2f} mm" + (f", vraie {v}, erreur {h_mm - v:+.2f} mm" if v else ""))
            elif k == 27:
                saisie = None
            elif k == 8:
                saisie = (saisie[0], saisie[1][:-1])
            elif chr(k) in "0123456789.,":
                saisie = (saisie[0], saisie[1] + chr(k))
            continue
        if k == ord("q"):
            break
        elif k == ord("z"):
            zone = cv2.selectROI(FEN, img, showCrosshair=False)
            hist.clear()
        elif k in (ord("v"), ord("n")):
            couleur = "verte" if k == ord("v") else "noire"
            s = list(SEUILS[couleur])
            poser_curseurs()
            hist.clear()
        elif k == ord("c") and len(hist) >= 5:
            saisie = ("c", "")
        elif k == ord("i"):
            inverser = True
            print("  pointe et base inversées")
        elif k == ord("e"):
            calib = {"points": [], **({"base_ref": calib["base_ref"]} if "base_ref" in calib else {})}
            json.dump(calib, open(F_CALIB, "w"))
            print("  étalonnage effacé")
        elif k == ord("m") and h_mm is not None:
            saisie = ("m", "")
        elif k == ord("s"):
            f = os.path.join(DOSSIER, f"photo_cote_{time.strftime('%H%M%S')}.png")
            cv2.imwrite(f, img)
            print("  photo", f)
    fcsv.close()
    json.dump(calib, open(F_CALIB, "w"), indent=2)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
