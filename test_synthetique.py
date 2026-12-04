#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Test sans caméra : génère des images en perspective exacte (marqueur ArUco sur
le socle + tige verticale à pointe fine) pendant un déplacement du chariot à
vitesse irrégulière, puis vérifie que asperge_hauteur.py retrouve la hauteur.

    ~/webcam-test/bin/python test_synthetique.py
"""
import math
import numpy as np
import cv2
import asperge_hauteur as ah

F, W, Hh = 1000.0, 1280, 720
C = np.array([W / 2, Hh / 2])


def rendre(cfg, h_tige, Tx, Ty, rng, ident=3):
    H = cfg["H_objectif_socle_mm"]
    s = cfg["taille_marqueur_mm"]
    blanc = cfg["couleur_socle"] == "blanc"
    img = np.full((Hh, W, 3), 225 if blanc else 14, np.uint8)  # fond (feutrine noire / carton blanc)
    proj = lambda X, Y, Z: C + F * np.array([X - Tx, Y - Ty]) / Z
    # stem axis at (0,0) ; marker centre at -offset (marker not rotated)
    ox, oy = cfg["offset_tige_mm"]
    Xm, Ym = -ox, -oy
    # socle (dessus noir) 40 x 50 mm
    a = proj(min(Xm, 0) - 15, -18, H); b = proj(max(Xm, 0) + 15, 18, H)
    cv2.rectangle(img, tuple(np.int32(a)), tuple(np.int32(b)), (240, 240, 240) if blanc else (28, 28, 28), -1)
    # marqueur avec bord blanc
    n = 600
    dico = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    mk = cv2.aruco.generateImageMarker(dico, ident, n)
    bord = int(n * 4 / s)
    mk = cv2.copyMakeBorder(mk, bord, bord, bord, bord, cv2.BORDER_CONSTANT, value=255)
    sc = F / H * s / n                                        # px image par px marqueur
    ctr = proj(Xm, Ym, H)
    half = mk.shape[0] / 2
    Maff = np.array([[sc, 0, ctr[0] - sc * half], [0, sc, ctr[1] - sc * half]])
    warped = cv2.warpAffine(cv2.cvtColor(mk, cv2.COLOR_GRAY2BGR), Maff, (W, Hh),
                            flags=cv2.INTER_AREA, borderValue=(0, 0, 0))
    msk = cv2.warpAffine(np.full(mk.shape, 255, np.uint8), Maff, (W, Hh), borderValue=0)
    img[msk > 128] = warped[msk > 128]
    # tige : cylindre r = 5 mm + cône de 15 mm jusqu'à une pointe fine
    for zh in np.linspace(0, h_tige, 600):
        r = 5.0 if zh < h_tige - 15 else max(0.25, 5.0 * (h_tige - zh) / 15)
        Z = H - zh
        p = proj(0, 0, Z)
        teinte = 120 + int(80 * zh / h_tige)
        cv2.circle(img, tuple(np.int32(p * 16)), max(1, int(F * r / Z * 16)),
                   (60, teinte, 90), -1, cv2.LINE_AA, shift=4)
    img = cv2.GaussianBlur(img, (3, 3), 0.8)
    img = np.clip(img.astype(float) + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    return img


def un_essai(cfg, h_tige, rng, decalage=40.0):
    """Rail dans le sens de la PETITE dimension de l'image (y) ; l'axe de la caméra
    passe à `decalage` mm de l'axe des tiges, côté marqueur."""
    mes = ah.Mesureur(cfg)
    t = 0.0
    # vitesse irrégulière (poussé à la main), puis arrêt
    ys = list(-30 + 30 * (np.linspace(0, 1, 45) ** 1.7)) + [0.0] * 25
    resultat = None
    for Ty in ys:
        Ty += rng.normal(0, 0.05)
        img = rendre(cfg, h_tige, decalage, Ty, rng)
        actif, infos = mes.traiter(img, t)
        p = mes.passages.get(actif)
        if p and mes.est_arrete(p, t) and not p.evalue_a_cet_arret:
            p.evalue_a_cet_arret = True
            resultat = mes.evaluer(p)
        t += 1 / 30 + rng.uniform(0, 0.01)
    return resultat


if __name__ == "__main__":
    import sys
    cfg = dict(ah.CONFIG_DEFAUT)
    cfg["offset_tige_mm"] = [-22.0, 0.0]      # tige à 22 mm à gauche du marqueur
    dec = float(sys.argv[1]) if len(sys.argv) > 1 else 45.0
    cfg["couleur_socle"] = sys.argv[2] if len(sys.argv) > 2 else "noir"
    print(f"socle {cfg['couleur_socle']}")
    rng = np.random.default_rng(1)
    print(f"H = {cfg['H_objectif_socle_mm']} mm, f = {F} px, decalage camera/tige = {dec} mm")
    for h in [60.0, 77.5, 80.0, 82.5, 100.0]:
        out = un_essai(cfg, h, rng, dec)
        if out is None:
            print(f"vraie {h:5.1f} : pas de mesure !")
            continue
        r, etat, txt = out
        hm = "—" if r["h"] is None else f"{r['h']:.2f} ± {r['sigma']:.2f}"
        print(f"vraie {h:5.1f} mm -> mesurée {hm} mm  (N={r['N']}, étendue {r['etendue']:.0f} px, "
              f"rms {r['rms'] or 0:.2f} px) -> {etat} : {txt}")
