#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Mesure de hauteur avec la caméra TENUE À LA MAIN (mode de test).

Principe : une planche A4 imprimée porte des marqueurs ArUco autour d'une zone noire
où l'on plante le stylo. À chaque image, les marqueurs donnent la POSITION et
l'ORIENTATION exactes de la caméra (en mm) : la main peut bouger et pencher.

  1. Le stylo est planté au centre (0, 0) de la planche. Sa verticale est connue ;
     on la projette dans l'image et on y cherche la pointe (fin de la silhouette).
  2. Chaque image donne un rayon caméra -> pointe ; on TRIANGULE la pointe avec tous
     les rayons : sa coordonnée z = hauteur au-dessus de la planche. La position
     horizontale de la pointe indique si le stylo penche.
  3. Hauteur "verticale" image par image (pointe sur la verticale du pied) : sert de
     contrôle de cohérence.

Étapes (Linux : remplacer ~/webcam-test/bin/python par ./.venv-ia/bin/python) :
    python main_libre.py --generer-planche       # imprimer planche_main_libre_A4.png à 100 %
    python main_libre.py --calibrer              # 15 vues de la planche, une seule fois
    python main_libre.py --echelle 100.3 --vrai 80
"""
import argparse
import csv
import math
import os
import sys
import time

import cv2
import numpy as np

import asperge_hauteur as ah

DOSSIER = os.path.dirname(os.path.abspath(__file__))
FICHIER_PLANCHE = os.path.join(DOSSIER, "planche_main_libre_A4.png")
FICHIER_MESURES = os.path.join(DOSSIER, "mesures_main_libre.csv")

# --- planche A4 portrait (mm). Origine = PIED DU STYLO, x vers la droite, y vers le bas
# de la feuille. Le centre de la feuille est en (0, -55). La caméra se tient du côté
# BAS de la feuille (rangée de marqueurs) et regarde vers le haut : le fond derrière la
# pointe est alors la grande zone noire.
CENTRE_FEUILLE_Y = -55.0
NOIR = (-70.0, 70.0, -196.0, 40.0)        # xmin, xmax, ymin, ymax de la zone noire
COTE_MARQ = 26.0
MARQUEURS = {                              # id -> centre (x, y) : deux colonnes sur les côtés
    20: (-88, 28), 21: (-88, -32), 22: (-88, -92), 23: (-88, -152),
    24: (88, 28), 25: (88, -32), 26: (88, -92), 27: (88, -152),
}

P = {
    "rayon_stylo_mm": 4.0,
    "ecart_couleur_min": 22.0,     # différence de couleur (Lab) stylo / fond
    "pas_mm": 0.5,
    "trou_max_mm": 2.0,
    "h_min": 55.0, "h_max": 110.0, "tol_h": 15.0,
    "angle_min": 12.0, "angle_max": 55.0,   # angle de vue par rapport à la verticale
    "reproj_max_px": 1.5,
    "n_min": 25, "ouverture_min_deg": 12.0,
    "coherence_max_mm": 2.0, "inclinaison_max_mm": 4.0,
}


def coins_objet(echelle=1.0):
    """id -> coins 3D (TL, TR, BR, BL) en mm, z = 0."""
    s = COTE_MARQ / 2
    return {i: np.array([[x - s, y - s, 0], [x + s, y - s, 0], [x + s, y + s, 0], [x - s, y + s, 0]],
                        np.float64) * echelle
            for i, (x, y) in MARQUEURS.items()}


# ---------------------------------------------------------------------------
def image_planche(dict_name, dpi=600):
    mm = dpi / 25.4
    W, H = int(210 * mm), int(297 * mm)
    img = np.full((H, W), 255, np.uint8)
    P_ = lambda x, y: (int(round((x + 105) * mm)), int(round((y - CENTRE_FEUILLE_Y + 148.5) * mm)))
    x0n, x1n, y0n, y1n = NOIR
    cv2.rectangle(img, P_(x0n, y0n), P_(x1n, y1n), 0, -1)
    # repères blancs sur les bords de la zone noire : le pied du stylo va à leur croisement
    for xa, ya, xb, yb in ((0, y1n - 6, 0, y1n), (x0n, 0, x0n + 6, 0), (x1n - 6, 0, x1n, 0)):
        cv2.line(img, P_(xa, ya), P_(xb, yb), 255, int(0.8 * mm))
    dico = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    s = int(round(COTE_MARQ * mm))
    for i, (x, y) in MARQUEURS.items():
        m = cv2.aruco.generateImageMarker(dico, i, s) if hasattr(cv2.aruco, "generateImageMarker") \
            else cv2.aruco.drawMarker(dico, i, s)
        x0, y0 = P_(x - COTE_MARQ / 2, y - COTE_MARQ / 2)
        img[y0:y0 + s, x0:x0 + s] = m
    # barre de 100 mm pour vérifier l'échelle d'impression
    cv2.line(img, P_(-50, 60), P_(50, 60), 0, int(0.5 * mm))
    for x in (-50, 50):
        cv2.line(img, P_(x, 57.5), P_(x, 62.5), 0, int(0.5 * mm))
    cv2.putText(img, "100 mm (--echelle)", P_(-25, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.2 * mm / 23.6, 0,
                max(1, int(mm / 8)))
    cv2.putText(img, "camera de CE cote, stylo au croisement des reperes blancs", P_(-95, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2 * mm / 23.6, 0, max(1, int(mm / 8)))
    return img


def generer_planche(dict_name, dpi=600):
    cv2.imwrite(FICHIER_PLANCHE, image_planche(dict_name, dpi), [cv2.IMWRITE_PNG_COMPRESSION, 9])
    print(f"Créé : {FICHIER_PLANCHE}  (imprimer à 100 %, sans 'ajuster à la page')")


# ---------------------------------------------------------------------------
class Planche:
    def __init__(self, cfg, K, D, echelle=1.0):
        self.detect = ah.creer_detecteur_aruco(cfg["aruco_dict"])
        self.obj = coins_objet(echelle)
        self.echelle = echelle
        self.K, self.D = K, D

    def correspondances(self, gris):
        coins, ids = self.detect(gris)
        O, I, vus = [], [], []
        if ids is not None:
            for c, i in zip(coins, ids.flatten()):
                if int(i) in self.obj:
                    O.append(self.obj[int(i)])
                    I.append(c.reshape(4, 2))
                    vus.append((int(i), c.reshape(4, 2)))
        return O, I, vus

    def pose(self, gris):
        O, I, vus = self.correspondances(gris)
        if len(O) < 2:
            return None, vus, f"planche non vue ({len(O)} marqueur(s))"
        O = np.concatenate(O)
        I = np.concatenate(I).astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(O, I, self.K, self.D, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            return None, vus, "pose impossible"
        rvec, tvec = cv2.solvePnPRefineLM(O, I, self.K, self.D, rvec, tvec)
        proj, _ = cv2.projectPoints(O, rvec, tvec, self.K, self.D)
        err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - I) ** 2, axis=1))))
        return (rvec, tvec, err, len(O) // 4), vus, ""


def mesurer_image(img, planche, pose, p=P):
    """Cherche la pointe sur la verticale du pied. Retourne (res ou None, raison, diag)."""
    K, D = planche.K, planche.D
    rvec, tvec, err, n = pose
    R, _ = cv2.Rodrigues(rvec)
    Cb = (-R.T @ tvec).ravel()                    # caméra dans le repère planche (mm)
    sgn = np.sign(Cb[2])                          # côté caméra de la planche
    diag = {"pose": pose, "sgn": sgn}
    if err > p["reproj_max_px"]:
        return None, f"pose imprecise ({err:.1f} px)", diag
    angle = math.degrees(math.acos(min(1.0, abs(Cb[2]) / np.linalg.norm(Cb))))
    diag["angle"] = angle
    if angle < p["angle_min"]:
        return None, f"camera trop verticale ({angle:.0f} deg) : pencher davantage", diag
    if angle > p["angle_max"]:
        return None, f"camera trop penchee ({angle:.0f} deg)", diag
    zs = np.arange(-2.0, p["h_max"] + p["tol_h"], p["pas_mm"])
    X = np.stack([np.zeros_like(zs), np.zeros_like(zs), sgn * zs], 1)
    pix, _ = cv2.projectPoints(X, rvec, tvec, K, D)
    pix = pix.reshape(-1, 2)
    prof = (R @ X.T + tvec.reshape(3, 1))[2]
    f = K[0, 0]
    diag["axe"] = pix
    # direction latérale (perpendiculaire à l'axe projeté)
    t = np.gradient(pix, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    nlat = np.stack([-t[:, 1], t[:, 0]], 1)
    r_px = f * p["rayon_stylo_mm"] / prof
    d = r_px + np.maximum(4.0, f * 3.0 / prof)
    cotes = [pix + d[:, None] * nlat, pix - d[:, None] * nlat]
    h, w = img.shape[:2]
    lab = cv2.blur(cv2.cvtColor(img, cv2.COLOR_BGR2LAB), (3, 3)).astype(np.float32)

    def lire(q):
        xi = np.clip(np.round(q[:, 0]).astype(int), 0, w - 1)
        yi = np.clip(np.round(q[:, 1]).astype(int), 0, h - 1)
        dans = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
        return lab[yi, xi], dans
    c0, in0 = lire(pix)
    c1, in1 = lire(cotes[0])
    c2, in2 = lire(cotes[1])
    diff = np.minimum(np.linalg.norm(c0 - c1, axis=1), np.linalg.norm(c0 - c2, axis=1))
    # le fond à côté de la tige doit être la zone noire de la planche
    Rt = R.T

    def sur_zone_noire(q):
        und = cv2.undistortPoints(q.reshape(-1, 1, 2), K, D).reshape(-1, 2)
        dirs = (Rt @ np.hstack([und, np.ones((len(und), 1))]).T).T
        lam = -Cb[2] / dirs[:, 2]
        Pp = Cb + lam[:, None] * dirs
        e = planche.echelle
        x0n, x1n, y0n, y1n = NOIR
        ok = (Pp[:, 0] > (x0n + 4) * e) & (Pp[:, 0] < (x1n - 4) * e) & \
             (Pp[:, 1] > (y0n + 4) * e) & (Pp[:, 1] < (y1n - 4) * e)
        for (mx, my) in MARQUEURS.values():       # pas sur les marqueurs du fond
            b = (COTE_MARQ / 2 + 6) * e
            ok &= ~((np.abs(Pp[:, 0] - mx * e) < b) & (np.abs(Pp[:, 1] - my * e) < b))
        return ok
    fond_ok = sur_zone_noire(cotes[0]) & sur_zone_noire(cotes[1]) & in0 & in1 & in2
    present = diff > p["ecart_couleur_min"]
    i0 = np.searchsorted(zs, 0.0)
    pied = present[i0:i0 + int(3.0 / p["pas_mm"]) + 1]
    if pied.sum() < 3:
        return None, "pas de stylo au centre de la planche (pied)", diag
    trou_max = int(p["trou_max_mm"] / p["pas_mm"])
    fin, trou = i0, 0
    for i in range(i0, len(zs)):
        if not fond_ok[i]:
            if trou == 0:
                return None, "derriere le stylo : fond hors de la zone noire (camera cote marqueurs, moins pencher)", diag
            break
        if present[i]:
            fin, trou = i, 0
        else:
            trou += 1
            if trou > trou_max:
                break
    else:
        return None, "silhouette continue jusqu'en haut : objet trop haut ou fond", diag
    # interpolation au passage du seuil
    z_t = zs[fin]
    if fin + 1 < len(zs) and diff[fin] > diff[fin + 1]:
        z_t += p["pas_mm"] * min(1.0, (diff[fin] - p["ecart_couleur_min"]) / (diff[fin] - diff[fin + 1]))
    if not (p["h_min"] - p["tol_h"] <= z_t <= p["h_max"] + p["tol_h"]):
        return None, f"pointe trouvee a h~{z_t:.0f} mm : hors plage", diag
    Xt = np.array([[0, 0, sgn * z_t]])
    pt, _ = cv2.projectPoints(Xt, rvec, tvec, K, D)
    pt = pt.reshape(2)
    und = cv2.undistortPoints(pt.reshape(1, 1, 2), K, D).reshape(2)
    dir_b = Rt @ np.array([und[0], und[1], 1.0])
    dir_b /= np.linalg.norm(dir_b)
    diag.update(pointe=pt, h=z_t, run=pix[i0:fin + 1])
    return {"h": float(z_t), "C": Cb, "dir": dir_b, "sgn": sgn}, "", diag


def resultat(frames, p=P, rng=np.random.default_rng(0), correction=0.0):
    r = {"valide": False, "raison": "", "h": None, "sigma": None, "N": len(frames)}
    if len(frames) < p["n_min"]:
        r["raison"] = f"trop peu d'images ({len(frames)}/{p['n_min']})"
        return r
    C = np.array([f["C"] for f in frames])
    Dd = np.array([f["dir"] for f in frames])
    hv = np.array([f["h"] for f in frames])
    sgn = frames[0]["sgn"]
    # ouverture angulaire des rayons
    m = Dd.mean(0)
    m /= np.linalg.norm(m)
    ouv = 2 * float(np.degrees(np.max(np.arccos(np.clip(Dd @ m, -1, 1)))))
    r["ouverture"] = ouv

    def trianguler(idx):
        A = np.zeros((3, 3))
        b = np.zeros(3)
        for c, d in zip(C[idx], Dd[idx]):
            M = np.eye(3) - np.outer(d, d)
            A += M
            b += M @ c
        return np.linalg.solve(A, b)
    idx = np.arange(len(frames))
    for _ in range(3):                      # rejet des rayons aberrants
        Xp = trianguler(idx)
        v = Xp - C
        dist = np.linalg.norm(v - (v * Dd).sum(1)[:, None] * Dd, axis=1)
        seuil = max(3 * 1.4826 * np.median(dist[idx]), 0.5)
        nouv = np.nonzero(dist < seuil)[0]
        if len(nouv) < p["n_min"] or len(nouv) == len(idx):
            break
        idx = nouv
    Xp = trianguler(idx)
    boot = [trianguler(rng.choice(idx, len(idx)))[2] for _ in range(60)]
    h_tri = float(sgn * Xp[2]) + correction
    s_tri = float(np.std(boot))
    h_vert = float(np.median(hv[idx])) + correction
    s_vert = float(1.4826 * np.median(np.abs(hv[idx] - h_vert)) / math.sqrt(len(idx)))
    incl = float(np.hypot(Xp[0], Xp[1]))
    r.update(h_tri=h_tri, h_vert=h_vert, inclinaison=incl, N=len(idx), Z=None, k=None,
             etendue=ouv, rms=float(np.sqrt(np.mean(dist[idx] ** 2))))
    if ouv < p["ouverture_min_deg"]:
        r.update(h=h_vert, sigma=math.hypot(s_vert, 0.4))
        r["raison"] = f"bouge plus la camera (ouverture {ouv:.0f} deg < {p['ouverture_min_deg']:.0f})"
        return r
    r.update(h=h_tri, sigma=math.hypot(s_tri, 0.4))
    if incl > p["inclinaison_max_mm"]:
        r["raison"] = f"stylo penche : pointe a {incl:.1f} mm de la verticale du pied"
        return r
    if abs(h_tri - h_vert) > p["coherence_max_mm"]:
        r["raison"] = f"incoherence triangulation {h_tri:.1f} / verticale {h_vert:.1f} mm"
        return r
    r["valide"] = True
    return r


# ---------------------------------------------------------------------------
def calibrer(cfg, echelle):
    cap = ah.ouvrir_camera(cfg["camera_index"], cfg["largeur_image"], cfg["hauteur_image"])
    if cap is None:
        sys.exit("Caméra introuvable")
    pl = Planche(cfg, np.eye(3), np.zeros(5), echelle)
    O_l, I_l, taille = [], [], None
    print("Montre la planche sous 20 angles différents (penchée, dans les coins de l'image, de près, de loin).")
    print("Le mieux : 4 marqueurs ou plus par vue (toute la planche visible).")
    print("ESPACE = capturer (au moins 1 marqueur vu), c = calculer, s = photo, q = quitter")
    msg, t_msg = "", 0.0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        taille = gris.shape[::-1]
        O, I, vus = pl.correspondances(gris)
        aff = img.copy()
        for i, c in vus:
            cv2.polylines(aff, [np.int32(c)], True, (255, 0, 255), 2)
        ah.texte(aff, f"vues : {len(O_l)}/20   marqueurs vus : {len(O)}/8   ESPACE capturer  c calculer  q quitter",
                 30, (0, 220, 0) if len(O) >= 1 else (0, 165, 255))
        if time.time() - t_msg < 2.0:
            ah.texte(aff, msg, 70, (0, 255, 255), 0.9)
        cv2.imshow("Calibration (planche)", aff)
        k = cv2.waitKey(1) & 0xFF
        if k == ord(" "):
            if len(O) >= 1:
                O_l.append(np.concatenate(O).astype(np.float32))
                I_l.append(np.concatenate(I).astype(np.float32))
                msg = f"VUE {len(O_l)} ENREGISTREE ({len(O)} marqueur(s))"
            else:
                msg = "REFUSEE : aucun marqueur de la planche vu"
            t_msg = time.time()
            print("  " + msg)
        elif k == ord("s"):
            nom = os.path.join(DOSSIER, f"photo_{time.strftime('%H%M%S')}.png")
            cv2.imwrite(nom, aff)
            print(f"  photo : {nom}")
        elif k == ord("c"):
            if len(O_l) >= 8:
                break
            msg, t_msg = f"il faut au moins 8 vues (actuellement {len(O_l)})", time.time()
            print("  " + msg)
        elif k == ord("q"):
            cap.release()
            cv2.destroyAllWindows()
            return
    cap.release()
    cv2.destroyAllWindows()
    np.savez(os.path.join(DOSSIER, "calibration_vues.npz"), taille=np.array(taille),
             **{f"O{i}": o for i, o in enumerate(O_l)}, **{f"I{i}": im for i, im in enumerate(I_l)})
    calculer_calibration(O_l, I_l, taille)


def calculer_calibration(O_l, I_l, taille):
    """Calibration robuste : sans distorsion tangentielle, en retirant les vues aberrantes."""
    flags = cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST
    garde = list(range(len(O_l)))
    for _ in range(3):
        rms, K, D, rv, tv = cv2.calibrateCamera([O_l[i] for i in garde], [I_l[i] for i in garde],
                                                taille, None, None, flags=flags)
        err = []
        for j, i in enumerate(garde):
            p, _ = cv2.projectPoints(O_l[i], rv[j], tv[j], K, D)
            err.append(float(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - I_l[i]) ** 2, 1)))))
        err = np.array(err)
        mauvais = [garde[j] for j in np.nonzero(err > max(2.5 * np.median(err), 1.0))[0]]
        if not mauvais or len(garde) - len(mauvais) < 8:
            break
        print(f"  vues retirées (aberrantes) : {[m + 1 for m in mauvais]}")
        garde = [i for i in garde if i not in mauvais]
    np.savez(ah.FICHIER_CALIB, K=K, D=D, taille=np.array(taille))
    champ = math.degrees(2 * math.atan(taille[0] / 2 / K[0, 0]))
    print(f"Calibration enregistrée ({ah.FICHIER_CALIB}) : {len(garde)} vues, erreur {rms:.2f} px "
          f"({'BONNE' if rms < 1 else 'A REFAIRE : plus de marqueurs par vue'}), "
          f"focale {K[0, 0]:.0f}/{K[1, 1]:.0f} px, champ {champ:.0f} deg")


def dessiner(aff, diag, vus, raison):
    for i, c in vus:
        cv2.polylines(aff, [np.int32(c)], True, (255, 0, 255), 2)
    if "axe" in diag:
        cv2.polylines(aff, [np.int32(diag["axe"])], False, (255, 255, 0), 1)
        cv2.drawMarker(aff, tuple(np.int32(diag["axe"][4])), (255, 255, 0), cv2.MARKER_CROSS, 16, 2)
    if "run" in diag and len(diag["run"]) > 1:
        cv2.polylines(aff, [np.int32(diag["run"])], False, (0, 255, 255), 3)
    if "pointe" in diag:
        pt = tuple(np.int32(diag["pointe"]))
        cv2.circle(aff, pt, 9, (0, 0, 255) if not raison else (0, 165, 255), 2)
        cv2.putText(aff, f"h~{diag['h']:.1f}", (pt[0] + 12, pt[1] - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 255), 2)


def journaliser(r, etat, vrai):
    nouveau = not os.path.exists(FICHIER_MESURES)
    with open(FICHIER_MESURES, "a", newline="") as f:
        w = csv.writer(f)
        if nouveau:
            w.writerow(["date", "vraie_hauteur_mm", "h_mesuree_mm", "sigma_mm", "h_tri_mm", "h_vert_mm",
                        "inclinaison_mm", "ouverture_deg", "N", "etat", "raison"])
        g = lambda k: "" if r.get(k) is None else f"{r[k]:.3f}"
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), "" if vrai is None else vrai, g("h"), g("sigma"),
                    g("h_tri"), g("h_vert"), g("inclinaison"), g("ouverture"), r["N"], etat, r["raison"]])


def boucle(cfg, args):
    K, D, taille = ah.charger_calibration()
    if K is None:
        sys.exit("Calibration manquante : lance d'abord  main_libre.py --calibrer")
    pl = Planche(cfg, K, D, args.echelle / 100.0)
    cap = ah.ouvrir_camera(cfg["camera_index"], cfg["largeur_image"], cfg["hauteur_image"])
    if cap is None:
        sys.exit("Caméra introuvable")
    frames, dernier, t_res = [], None, 0
    corr = cfg.get("correction_main_libre_mm", 0.0)
    print(f"Correction de pointe : {corr:+.2f} mm (touche c avec --ref pour la mesurer)")
    fen = "Hauteur - camera a la main"
    cv2.namedWindow(fen, cv2.WINDOW_NORMAL)
    print("Bouge doucement la caméra autour du stylo (vue de biais 15-45 deg).")
    print("m = enregistrer la mesure | x = recommencer | c = calibrer (avec --ref) | s = photo | q = quitter")
    while True:
        ok, img = cap.read()
        if not ok:
            break
        gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        pose, vus, raison = pl.pose(gris)
        diag = {}
        if pose is not None:
            res, raison, diag = mesurer_image(img, pl, pose)
            if res is not None:
                frames.append(res)
                frames = frames[-300:]
        aff = img.copy()
        dessiner(aff, diag, vus, raison)
        y = 30
        if pose is not None:
            ah.texte(aff, f"POSE : {pose[3]} marqueurs, erreur {pose[2]:.2f} px, angle {diag.get('angle', 0):.0f} deg", y)
        else:
            ah.texte(aff, f"POSE : {raison}", y, (0, 165, 255))
        y += 30
        if pose is not None:
            ah.texte(aff, "IMAGE ACTUELLE : " + (f"REJETEE - {raison}" if raison else f"pointe a h~{diag['h']:.1f} mm"),
                     y, (0, 165, 255) if raison else (0, 220, 0))
        y += 30
        if len(frames) % 5 == 0 or dernier is None:
            dernier = resultat(frames, correction=corr)
            t_res = time.time()
        r = dernier
        ah.texte(aff, f"ACCUMULE : {len(frames)} images, ouverture {r.get('ouverture', 0):.0f} deg", y, (230, 230, 230), 0.6)
        y += 34
        if r["h"] is not None:
            etat, txt = ah.decider(r, ah.CONFIG_DEFAUT)
            ah.texte(aff, f"HAUTEUR = {r['h']:.1f} +/- {r['sigma']:.1f} mm   (triangulee {r.get('h_tri', 0):.1f}, "
                          f"verticale {r.get('h_vert', 0):.1f}, penche {r.get('inclinaison', 0):.1f} mm)",
                     y, ah.COUL[etat], 0.7)
            y += 32
            ah.texte(aff, txt, y, ah.COUL[etat], 0.8)
        else:
            ah.texte(aff, r["raison"], y, (0, 165, 255), 0.7)
        cv2.imshow(fen, aff)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        elif k == ord("x"):
            frames, dernier = [], None
            print("Remise à zéro")
        elif k == ord("c"):
            r = resultat(frames, correction=0.0)
            if args.ref is None or not r["valide"]:
                print("Lance avec --ref <hauteur exacte>, et attends un resultat valide (vert/rouge)")
            else:
                corr = round(args.ref - r["h"], 2)
                cfg["correction_main_libre_mm"] = corr
                ah.sauver_config(cfg)
                print(f"Correction enregistrée : {corr:+.2f} mm")
                frames, dernier = [], None
        elif k == ord("m"):
            r = resultat(frames, correction=corr)
            etat, txt = ah.decider(r, ah.CONFIG_DEFAUT)
            journaliser(r, etat, args.vrai)
            print(f"Enregistré : h = {r['h']} ± {r['sigma']} mm -> {txt}")
        elif k == ord("s"):
            nom = os.path.join(DOSSIER, f"photo_{time.strftime('%H%M%S')}.png")
            cv2.imwrite(nom, aff)
            print(f"Photo : {nom}")
    cap.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="Hauteur du stylo, caméra tenue à la main")
    ap.add_argument("--generer-planche", action="store_true")
    ap.add_argument("--calibrer", action="store_true")
    ap.add_argument("--echelle", type=float, default=100.0,
                    help="longueur mesurée de la barre '100 mm' imprimée (mm)")
    ap.add_argument("--vrai", type=float, help="hauteur réelle du stylo (pour le journal)")
    ap.add_argument("--ref", type=float, help="hauteur exacte d'un objet de référence (touche c)")
    ap.add_argument("--analyser", action="store_true")
    a = ap.parse_args()
    cfg = ah.charger_config()
    if a.generer_planche:
        generer_planche(cfg["aruco_dict"])
    elif a.calibrer:
        calibrer(cfg, a.echelle / 100.0)
    elif a.analyser:
        ah.analyser(FICHIER_MESURES, cfg)
    else:
        boucle(cfg, a)


if __name__ == "__main__":
    main()
