#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ME-320 – Mesure de la hauteur d'une asperge par webcam en VUE DE DESSUS.

Méthode : parallaxe de mouvement avec une référence à profondeur connue
------------------------------------------------------------------------
Un marqueur ArUco est collé sur le DESSUS du socle noir, à côté de la tige.
Quand le chariot (et la caméra) se translate parallèlement au plan image,
un point situé à la profondeur Z sous l'objectif se déplace dans l'image de

        Δu = f · ΔX / Z          (f = focale en pixels, ΔX = déplacement)

Le marqueur (profondeur connue Hm) et la pointe (profondeur Z inconnue) voient
le MÊME déplacement ΔX, donc :

        Δu_pointe / Δu_marqueur = Hm / Z = k

On mesure k par régression sur toutes les images du passage. Ni ΔX (vitesse
inconnue, chariot poussé à la main) ni f n'interviennent :

        Z = Hm / k                    profondeur de la pointe sous l'objectif
        h = H - Z                     hauteur de l'asperge au-dessus du socle

H = distance verticale objectif -> dessus du socle (seule valeur à mesurer).
Le numéro ArUco identifie l'asperge, à l'aller comme au retour.

Usage rapide (voir README.md) :
    python asperge_hauteur.py --choisir-camera
    python asperge_hauteur.py --generer-impressions
    python asperge_hauteur.py --H 180 --test
    python asperge_hauteur.py --port auto
"""

import argparse
import csv
import glob
import json
import math
import os
import sys
import time
from collections import deque

import cv2
import numpy as np

DOSSIER = os.path.dirname(os.path.abspath(__file__))
FICHIER_CONFIG = os.path.join(DOSSIER, "config_asperge.json")
FICHIER_CALIB = os.path.join(DOSSIER, "calibration_camera.npz")
FICHIER_MESURES = os.path.join(DOSSIER, "mesures.csv")

# ---------------------------------------------------------------------------
# Configuration (toutes les valeurs sont modifiables dans config_asperge.json)
# ---------------------------------------------------------------------------
CONFIG_DEFAUT = {
    # --- caméra ---
    "camera_index": 0,
    "largeur_image": 1280,
    "hauteur_image": 720,
    # --- géométrie : LES DISTANCES À MESURER ---
    # H : objectif (face avant de la lentille) -> dessus du socle noir, en mm
    "H_objectif_socle_mm": 180.0,
    # épaisseur du marqueur au-dessus du dessus du socle (papier collé ~0.1 mm ;
    # si le marqueur est sur une cale, mettre la hauteur de la cale)
    "marqueur_au_dessus_socle_mm": 0.0,
    # côté du carré NOIR du marqueur imprimé, mesuré au pied à coulisse
    "taille_marqueur_mm": 15.0,
    # position de l'axe de la tige par rapport au centre du marqueur, dans le
    # repère du marqueur imprimé (x vers la droite, y vers le BAS du marqueur).
    # [0, -22] = tige à 22 mm "au-dessus" du marqueur (côté haut du marqueur).
    "offset_tige_mm": [0.0, -22.0],
    "aruco_dict": "DICT_4X4_50",
    # --- détection de la tige ---
    "hauteur_min_mm": 55.0,
    "hauteur_max_mm": 110.0,
    "rayon_roi_mm": 12.0,          # demi-largeur de la zone de recherche (au niveau du socle)
    # couleur du DESSUS du socle (et du fond autour) :
    #   "noir"  : socle noir ou gris foncé -> la tige = pixels plus clairs que le fond
    #   "blanc" : socle blanc ou clair     -> la tige = pixels de couleur différente du fond
    #             (la tige doit avoir une couleur nette : vert, violet... pas blanc/beige)
    "couleur_socle": "noir",
    "seuil_v_min": 70,             # (noir) luminosité minimale d'un pixel "tige" (0-255)
    "seuil_ecart_couleur": 25,     # (blanc) écart de couleur minimal avec le fond (Lab)
    "poids_luminosite": 0.4,       # (blanc) <1 : les ombres grises comptent moins que la couleur
    "aire_min_px": 40,
    "distance_radiale_min_px": 25, # la tige doit être un peu décalée de l'axe optique
    "controle_pointe_px": 6,       # contrôle de finesse de la pointe sur 6 px...
    "largeur_pointe_max": 2.2,     # ...largeur max = 2.2 x 6 px (bord arrondi de tige : ~40 px)
    "marge_bord_px": 15,           # pointe rejetée si elle touche le bord de l'image
    # --- estimation ---
    "n_images_min": 8,
    "etendue_min_px": 80,          # déplacement minimal du marqueur pendant le passage
    "rms_max_px": 3.0,
    "erreur_systematique_mm": 0.4, # ajoutée en quadrature à l'incertitude statistique
    "facteur_confiance": 2.0,      # décision seulement si |h - limite| > 2 sigma
    # --- critère ---
    "seuil_mm": 80.0,              # récolte si longueur STRICTEMENT > 80
    "pas_mm": 2.5,                 # tailles possibles : 60, 62.5, ... 100
    # --- détection de l'arrêt du chariot ---
    "arret_duree_s": 0.5,
    "arret_px": 2.0,
    "oubli_marqueur_s": 1.0,
    # --- liaison série ---
    "baud": 9600,
}


def charger_config():
    cfg = dict(CONFIG_DEFAUT)
    if os.path.exists(FICHIER_CONFIG):
        with open(FICHIER_CONFIG) as f:
            cfg.update(json.load(f))
    return cfg


def sauver_config(cfg):
    with open(FICHIER_CONFIG, "w") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    print(f"[config] enregistrée dans {FICHIER_CONFIG}")


# ---------------------------------------------------------------------------
# Caméra
# ---------------------------------------------------------------------------
def ouvrir_camera(index, largeur, hauteur):
    if sys.platform == "darwin":
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    else:
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, largeur)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, hauteur)
    # Laisser l'exposition automatique se stabiliser
    for _ in range(10):
        cap.read()
    return cap


def choisir_camera(cfg):
    """Affiche chaque caméra l'une après l'autre ; 'o' garde, 'n' suivante."""
    print("Choix de la caméra : 'o' = garder celle-ci, 'n' = suivante, 'q' = quitter")
    for idx in range(5):
        cap = ouvrir_camera(idx, cfg["largeur_image"], cfg["hauteur_image"])
        if cap is None:
            print(f"  index {idx} : aucune caméra")
            continue
        ok, img = cap.read()
        if not ok:
            cap.release()
            continue
        print(f"  index {idx} : {img.shape[1]}x{img.shape[0]}")
        choix = None
        while choix is None:
            ok, img = cap.read()
            if not ok:
                break
            aff = img.copy()
            cv2.putText(aff, f"Camera index {idx}  ({img.shape[1]}x{img.shape[0]})",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            cv2.putText(aff, "o = garder   n = suivante   q = quitter",
                        (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow("Choix camera", aff)
            t = cv2.waitKey(30) & 0xFF
            if t == ord("o"):
                choix = "o"
            elif t == ord("n"):
                choix = "n"
            elif t == ord("q"):
                cap.release()
                cv2.destroyAllWindows()
                return
        cap.release()
        if choix == "o":
            cfg["camera_index"] = idx
            sauver_config(cfg)
            print(f"Caméra {idx} retenue.")
            cv2.destroyAllWindows()
            return
    cv2.destroyAllWindows()
    print("Aucune caméra retenue.")


def charger_calibration():
    if os.path.exists(FICHIER_CALIB):
        d = np.load(FICHIER_CALIB)
        return d["K"], d["D"], tuple(int(v) for v in d["taille"])
    return None, None, None


def calibrer_camera(cfg, colonnes=9, lignes=6, carre_mm=20.0):
    """Calibration intrinsèque (focale, centre optique, distorsion) avec un damier.

    Optionnelle mais conseillée : la distorsion d'une webcam grand angle
    fausse le rapport des déplacements près des bords de l'image."""
    cap = ouvrir_camera(cfg["camera_index"], cfg["largeur_image"], cfg["hauteur_image"])
    if cap is None:
        sys.exit("Caméra introuvable")
    objp = np.zeros((colonnes * lignes, 3), np.float32)
    objp[:, :2] = np.mgrid[0:colonnes, 0:lignes].T.reshape(-1, 2) * carre_mm
    pts3d, pts2d = [], []
    taille = None
    print("ESPACE = capturer (15 vues variées : inclinées, dans les coins), c = calculer, q = quitter")
    while True:
        ok, img = cap.read()
        if not ok:
            break
        gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        taille = gris.shape[::-1]
        trouve, coins = cv2.findChessboardCorners(gris, (colonnes, lignes),
                                                  cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK)
        aff = img.copy()
        if trouve:
            cv2.drawChessboardCorners(aff, (colonnes, lignes), coins, trouve)
        cv2.putText(aff, f"vues : {len(pts3d)}   ESPACE capturer  c calculer  q quitter",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("Calibration camera", aff)
        t = cv2.waitKey(30) & 0xFF
        if t == ord(" ") and trouve:
            coins = cv2.cornerSubPix(gris, coins, (11, 11), (-1, -1),
                                     (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
            pts3d.append(objp)
            pts2d.append(coins)
            print(f"  vue {len(pts3d)} capturée")
        elif t == ord("c") and len(pts3d) >= 8:
            break
        elif t == ord("q"):
            cap.release()
            cv2.destroyAllWindows()
            return
    cap.release()
    cv2.destroyAllWindows()
    rms, K, D, _, _ = cv2.calibrateCamera(pts3d, pts2d, taille, None, None)
    np.savez(FICHIER_CALIB, K=K, D=D, taille=np.array(taille))
    print(f"Calibration enregistrée ({FICHIER_CALIB}). Erreur RMS = {rms:.2f} px (bon si < 0.5)")
    print(f"  focale fx = {K[0, 0]:.1f} px, centre = ({K[0, 2]:.1f}, {K[1, 2]:.1f})")


# ---------------------------------------------------------------------------
# Impressions : marqueurs ArUco et damier
# ---------------------------------------------------------------------------
def generer_impressions(cfg, n_marqueurs=12, dpi=600):
    mm2px = dpi / 25.4
    dico = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["aruco_dict"]))
    s = int(round(cfg["taille_marqueur_mm"] * mm2px))
    marge = int(round(6 * mm2px))           # bord blanc obligatoire autour du marqueur
    pas = s + 2 * marge
    A4 = (int(210 * mm2px), int(297 * mm2px))
    feuille = np.full((A4[1], A4[0]), 255, np.uint8)
    par_ligne = (A4[0] - 2 * marge) // pas
    for i in range(n_marqueurs):
        if hasattr(cv2.aruco, "generateImageMarker"):
            m = cv2.aruco.generateImageMarker(dico, i, s)
        else:
            m = cv2.aruco.drawMarker(dico, i, s)
        x = marge + (i % par_ligne) * pas + marge
        y = int(20 * mm2px) + (i // par_ligne) * (pas + int(5 * mm2px))
        feuille[y:y + s, x:x + s] = m
        cv2.putText(feuille, f"id {i}", (x, y + s + int(4 * mm2px)),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.0, 0, 4)
        # petite flèche indiquant le HAUT du marqueur
        cv2.arrowedLine(feuille, (x + s // 2, y - int(1 * mm2px)),
                        (x + s // 2, y - int(5 * mm2px)), 0, 6, tipLength=0.4)
    cv2.putText(feuille, f"Marqueurs {cfg['aruco_dict']}  cote = {cfg['taille_marqueur_mm']} mm  "
                f"- imprimer a 100% (taille reelle), puis MESURER le cote",
                (int(10 * mm2px), int(10 * mm2px)), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 0, 4)
    f1 = os.path.join(DOSSIER, "marqueurs_aruco_A4.png")
    cv2.imwrite(f1, feuille, [cv2.IMWRITE_PNG_COMPRESSION, 9])

    # damier 10x7 cases (9x6 coins intérieurs), cases de 20 mm
    c = int(round(20 * mm2px))
    dam = np.full((A4[1], A4[0]), 255, np.uint8)
    x0, y0 = int(5 * mm2px), int(40 * mm2px)
    for j in range(7):
        for i in range(10):
            if (i + j) % 2 == 0:
                dam[y0 + j * c:y0 + (j + 1) * c, x0 + i * c:x0 + (i + 1) * c] = 0
    f2 = os.path.join(DOSSIER, "damier_calibration_A4.png")
    cv2.imwrite(f2, dam, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    print(f"Créés : {f1}\n        {f2}\n(imprimer à 100 %, 600 dpi, sans 'ajuster à la page')")


# ---------------------------------------------------------------------------
# Détection ArUco (compatible OpenCV 4.x ancien et récent)
# ---------------------------------------------------------------------------
def creer_detecteur_aruco(nom_dict):
    dico = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, nom_dict))
    if hasattr(cv2.aruco, "ArucoDetector"):
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        det = cv2.aruco.ArucoDetector(dico, p)
        return lambda g: det.detectMarkers(g)[:2]
    p = cv2.aruco.DetectorParameters_create()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return lambda g: cv2.aruco.detectMarkers(g, dico, parameters=p)[:2]


# ---------------------------------------------------------------------------
# Géométrie et estimation
# ---------------------------------------------------------------------------
def estimer_hauteur(M, P, cfg):
    """M, P : tableaux (N,2) des positions (pixels non distordus) du centre du
    marqueur et de la pointe. Retourne un dict de résultat."""
    H = cfg["H_objectif_socle_mm"]
    Hm = H - cfg["marqueur_au_dessus_socle_mm"]
    r = {"valide": False, "raison": "", "N": len(M), "h": None, "sigma": None,
         "Z": None, "k": None, "etendue": 0.0, "rms": None}
    if len(M) < cfg["n_images_min"]:
        r["raison"] = f"trop peu d'images ({len(M)})"
        return r
    M = np.asarray(M, float)
    P = np.asarray(P, float)
    dM = M - M.mean(0)
    _, _, Vt = np.linalg.svd(dM, full_matrices=False)
    proj = dM @ Vt[0]
    r["etendue"] = float(proj.max() - proj.min())
    if r["etendue"] < cfg["etendue_min_px"]:
        r["raison"] = f"deplacement trop faible ({r['etendue']:.0f} px)"
        return r

    garde = np.ones(len(M), bool)
    for _ in range(4):
        Mg, Pg = M[garde], P[garde]
        dm = Mg - Mg.mean(0)
        dp = Pg - Pg.mean(0)
        k = float((dm * dp).sum() / (dm * dm).sum())
        res_all = (P - Pg.mean(0)) - k * (M - Mg.mean(0))
        dist = np.linalg.norm(res_all, axis=1)
        sig = 1.4826 * np.median(dist[garde]) + 1e-6
        nouveau = dist < max(3.0 * sig, 2.0)
        if nouveau.sum() < cfg["n_images_min"] or (nouveau == garde).all():
            break
        garde = nouveau
    Mg, Pg = M[garde], P[garde]
    dm = Mg - Mg.mean(0)
    dp = Pg - Pg.mean(0)
    k = float((dm * dp).sum() / (dm * dm).sum())
    res = dp - k * dm
    n = len(Mg)
    s2 = float((res ** 2).sum() / max(2 * n - 3, 1))
    sk = math.sqrt(s2 / (dm * dm).sum())
    rms = math.sqrt(s2)
    r.update(k=k, rms=rms, N=n)
    if k <= 1.0:
        r["raison"] = "pointe plus loin que le socle ?"
        return r
    Z = Hm / k
    h = H - Z
    sh = Hm * sk / k ** 2
    sigma = math.sqrt(sh ** 2 + cfg["erreur_systematique_mm"] ** 2)
    r.update(Z=Z, h=h, sigma=sigma)
    if rms > cfg["rms_max_px"]:
        r["raison"] = f"pointe instable (rms {rms:.1f} px)"
        return r
    if not (cfg["hauteur_min_mm"] - 10 <= h <= cfg["hauteur_max_mm"] + 10):
        r["raison"] = "hauteur hors plage"
        return r
    r["valide"] = True
    return r


def decider(r, cfg):
    """Retourne ('OK' | 'COURT' | 'INC', texte)."""
    if not r["valide"]:
        return "INC", "INCERTAIN : " + r["raison"]
    lim = cfg["seuil_mm"] + cfg["pas_mm"] / 2.0      # 81.25 mm
    z = cfg["facteur_confiance"]
    if r["h"] - z * r["sigma"] > lim:
        return "OK", f"LONGUEUR OK (> {cfg['seuil_mm']:g} mm)"
    if r["h"] + z * r["sigma"] < lim:
        return "COURT", f"TROP COURT (<= {cfg['seuil_mm']:g} mm) : on laisse"
    return "INC", "INCERTAIN : trop proche du seuil"


# ---------------------------------------------------------------------------
# Mesureur : traite les images une par une
# ---------------------------------------------------------------------------
class Passage:
    def __init__(self, ident):
        self.id = ident
        self.M = []            # centre marqueur (non distordu)
        self.P = []            # pointe (non distordue)
        self.histo = deque()   # (t, centre marqueur) pour détecter l'arrêt
        self.vu = 0.0
        self.envoye = False    # mesure valide déjà transmise pour ce passage
        self.evalue_a_cet_arret = False
        self.resultat = None
        self.etat = None
        self.texte = ""


class Mesureur:
    def __init__(self, cfg, K=None, D=None, taille_img=None):
        self.cfg = cfg
        self.K, self.D = K, D
        self.detect = creer_detecteur_aruco(cfg["aruco_dict"])
        self.passages = {}
        self.vues_manuelles = {}   # id -> liste de (M, P) moyennés
        self.c = None
        self.dessin = []           # éléments à dessiner sur l'aperçu
        self.masque_debug = None
        H = cfg["H_objectif_socle_mm"]
        if H <= cfg["hauteur_max_mm"] + 20:
            raise ValueError(f"H = {H} mm est trop petit : il faut H > {cfg['hauteur_max_mm'] + 20} mm")

    def non_distordu(self, pts):
        pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
        if self.K is None:
            return pts.reshape(-1, 2)
        return cv2.undistortPoints(pts, self.K, self.D, P=self.K).reshape(-1, 2)

    # -- détection de la pointe autour d'un marqueur ------------------------
    def premier_plan(self, img, roi):
        """Masque des pixels 'tige' dans la zone roi, selon la couleur du socle."""
        cfg = self.cfg
        x, y, w, h = cv2.boundingRect(roi)
        sous = img[y:y + h, x:x + w]
        zone = roi[y:y + h, x:x + w] > 0
        if cfg["couleur_socle"] == "blanc":
            lab = cv2.cvtColor(sous, cv2.COLOR_BGR2LAB).astype(np.float32)
            fond = np.median(lab[zone], axis=0)      # le fond occupe l'essentiel de la zone
            d = lab - fond
            d[..., 0] *= cfg["poids_luminosite"]
            score = np.clip(np.sqrt((d ** 2).sum(axis=2)) * 2, 0, 255).astype(np.uint8)
            seuil_min = 2 * cfg["seuil_ecart_couleur"]
        else:
            score = sous.max(axis=2)
            seuil_min = cfg["seuil_v_min"]
        vals = score[zone]
        otsu, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        seuil = max(seuil_min, otsu)
        fg = np.zeros(roi.shape, np.uint8)
        fg[y:y + h, x:x + w] = ((score > seuil) & zone).astype(np.uint8) * 255
        return fg

    def detecter_pointe(self, img, coins, masque_marqueurs):
        cfg = self.cfg
        h_img, w_img = img.shape[:2]
        c = self.c
        m = coins.mean(0)
        ux = ((coins[1] - coins[0]) + (coins[2] - coins[3])) / (2 * cfg["taille_marqueur_mm"])
        uy = ((coins[3] - coins[0]) + (coins[2] - coins[1])) / (2 * cfg["taille_marqueur_mm"])
        px_mm = 0.5 * (np.linalg.norm(ux) + np.linalg.norm(uy))
        ox, oy = cfg["offset_tige_mm"]
        b = m + ox * ux + oy * uy                     # pied de la tige (au niveau du socle)
        H = cfg["H_objectif_socle_mm"]
        k_max = H / (H - cfg["hauteur_max_mm"])
        fin = c + (b - c) * k_max                     # position extrême possible de la pointe
        rad = int(cfg["rayon_roi_mm"] * px_mm * min(k_max, 2.0))
        roi = np.zeros((h_img, w_img), np.uint8)
        cv2.line(roi, tuple(np.int32(b)), tuple(np.int32(fin)), 255, max(2 * rad, 1))
        cv2.circle(roi, tuple(np.int32(b)), rad, 255, -1)
        roi[masque_marqueurs > 0] = 0
        self.dessin.append(("pied", b))
        if roi.sum() == 0:
            return None, "zone hors image"
        fg = self.premier_plan(img, roi)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        self.masque_debug = fg if self.masque_debug is None else cv2.bitwise_or(self.masque_debug, fg)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
        meilleur, dmin = None, 1e9
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < cfg["aire_min_px"]:
                continue
            ys, xs = np.nonzero(lab == i)
            d = np.min(np.hypot(xs - b[0], ys - b[1]))
            if d < dmin:
                dmin, meilleur = d, (xs, ys)
        if meilleur is None or dmin > rad:
            return None, "tige non trouvee"
        xs, ys = meilleur
        pts = np.stack([xs, ys], 1).astype(float)
        # la tige ne doit pas toucher le bord de la zone (sinon fusion avec le fond)
        roi_int = cv2.erode(roi, np.ones((5, 5), np.uint8))
        if (roi_int[ys, xs] == 0).mean() > 0.02:
            return None, "tige touche le bord (fond trop clair ?)"
        g = pts.mean(0)
        if np.linalg.norm(g - c) < cfg["distance_radiale_min_px"]:
            return None, "tige sous l'axe optique"
        # Une verticale se projette sur une droite passant par le centre optique ;
        # plus un point est haut (proche de l'objectif), plus il est loin du centre.
        u = (g - c) / np.linalg.norm(g - c)
        proj = (pts - c) @ u
        sel = proj >= proj.max() - 1.5
        pointe = pts[sel].mean(0)
        mb = cfg["marge_bord_px"]
        if not (mb <= pointe[0] <= w_img - 1 - mb and mb <= pointe[1] <= h_img - 1 - mb):
            return None, "pointe au bord de l'image"
        # Vérifier que l'extrémité est POINTUE : si la caméra est trop près de l'axe de
        # la tige, la pointe se cache dans le disque du haut de la tige et l'extrémité
        # trouvée est le bord arrondi de la tige (fausse mesure).
        v = np.array([-u[1], u[0]])
        d = cfg["controle_pointe_px"]
        bout = pts[proj >= proj.max() - d]
        largeur = float(np.ptp(bout @ v)) + 1.0
        if largeur > cfg["largeur_pointe_max"] * d:
            return None, f"pointe cachee/arrondie (largeur {largeur:.0f} px) : decaler la camera"
        self.dessin.append(("tige", pts[::7]))
        self.dessin.append(("pointe", pointe))
        return pointe, ""

    # -- traitement d'une image ----------------------------------------------
    def traiter(self, img, t):
        cfg = self.cfg
        self.dessin = []
        self.masque_debug = None
        h_img, w_img = img.shape[:2]
        if self.c is None:
            self.c = (np.array([self.K[0, 2], self.K[1, 2]]) if self.K is not None
                      else np.array([w_img / 2.0, h_img / 2.0]))
        gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        coins_l, ids = self.detect(gris)
        vus = {}
        masque_marqueurs = np.zeros((h_img, w_img), np.uint8)
        if ids is not None:
            for coins, i in zip(coins_l, ids.flatten()):
                coins = coins.reshape(4, 2)
                vus[int(i)] = coins
                ctr = coins.mean(0)
                gros = ctr + 1.6 * (coins - ctr)   # inclut le bord blanc
                cv2.fillConvexPoly(masque_marqueurs, np.int32(gros), 255)
        infos = {}
        for i, coins in vus.items():
            self.dessin.append(("marqueur", (i, coins)))
            pointe, raison = self.detecter_pointe(img, coins, masque_marqueurs)
            p = self.passages.get(i)
            if p is None:
                p = self.passages[i] = Passage(i)
            p.vu = t
            m_u = self.non_distordu(coins).mean(0)
            p.histo.append((t, m_u))
            while p.histo and t - p.histo[0][0] > 3.0:
                p.histo.popleft()
            infos[i] = raison
            if pointe is not None:
                t_u = self.non_distordu(pointe)[0]
                if not p.M or np.linalg.norm(m_u - p.M[-1]) > 0.5:
                    p.M.append(m_u)
                    p.P.append(t_u)
                    if len(p.M) > 400:
                        p.M.pop(0)
                        p.P.pop(0)
        # oublier les marqueurs sortis du champ -> le prochain passage est un nouveau cycle
        for i in list(self.passages):
            if t - self.passages[i].vu > cfg["oubli_marqueur_s"]:
                del self.passages[i]
        # marqueur actif = pied de tige le plus proche du centre optique
        actif = None
        if vus:
            actif = min(vus, key=lambda i: np.linalg.norm(vus[i].mean(0) - self.c))
        return actif, infos

    def est_arrete(self, p, t):
        cfg = self.cfg
        recents = [m for (tt, m) in p.histo if t - tt <= cfg["arret_duree_s"]]
        if len(p.histo) < 3 or t - p.histo[0][0] < cfg["arret_duree_s"]:
            return False
        if len(recents) < 3:
            return False
        recents = np.array(recents)
        return float(np.max(np.linalg.norm(recents - recents.mean(0), axis=1))) < cfg["arret_px"]

    def evaluer(self, p):
        r = estimer_hauteur(p.M, p.P, self.cfg)
        etat, texte = decider(r, self.cfg)
        p.resultat, p.etat, p.texte = r, etat, texte
        return r, etat, texte

    # -- mode deux vues (essai chez soi) ------------------------------------
    def capturer_vue(self, images):
        """images : liste d'images prises à la même position. Moyenne par marqueur."""
        if self.c is None:
            h_img, w_img = images[0].shape[:2]
            self.c = (np.array([self.K[0, 2], self.K[1, 2]]) if self.K is not None
                      else np.array([w_img / 2.0, h_img / 2.0]))
        acc = {}
        for img in images:
            gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            coins_l, ids = self.detect(gris)
            if ids is None:
                continue
            mm = np.zeros(gris.shape, np.uint8)
            for coins in coins_l:
                coins = coins.reshape(4, 2)
                ctr = coins.mean(0)
                cv2.fillConvexPoly(mm, np.int32(ctr + 1.6 * (coins - ctr)), 255)
            for coins, i in zip(coins_l, ids.flatten()):
                coins = coins.reshape(4, 2)
                pointe, _ = self.detecter_pointe(img, coins, mm)
                if pointe is None:
                    continue
                acc.setdefault(int(i), []).append(
                    (self.non_distordu(coins).mean(0), self.non_distordu(pointe)[0]))
        for i, l in acc.items():
            if len(l) >= len(images) // 2:
                M = np.mean([a for a, _ in l], 0)
                P = np.mean([b for _, b in l], 0)
                self.vues_manuelles.setdefault(i, []).append((M, P))
        return {i: len(v) for i, v in self.vues_manuelles.items()}

    def evaluer_vues_manuelles(self):
        cfg2 = dict(self.cfg)
        cfg2["n_images_min"] = 2
        out = {}
        for i, vues in self.vues_manuelles.items():
            if len(vues) < 2:
                continue
            M = np.array([a for a, _ in vues])
            P = np.array([b for _, b in vues])
            r = estimer_hauteur(M, P, cfg2)
            if len(vues) == 2 and r["k"] is not None:
                # avec 2 vues il n'y a pas de résidu : incertitude = 1 px de pointé
                dM = np.linalg.norm(M[1] - M[0])
                H, Hm = cfg2["H_objectif_socle_mm"], cfg2["H_objectif_socle_mm"] - cfg2["marqueur_au_dessus_socle_mm"]
                k = np.linalg.norm(P[1] - P[0]) / dM
                Z = Hm / k
                sk = 1.0 * math.sqrt(2) / dM
                sh = Hm * sk / k ** 2
                r.update(k=k, Z=Z, h=H - Z,
                         sigma=math.sqrt(sh ** 2 + cfg2["erreur_systematique_mm"] ** 2))
                r["valide"] = dM >= cfg2["etendue_min_px"]
                r["raison"] = "" if r["valide"] else f"deplacement trop faible ({dM:.0f} px)"
            out[i] = (r,) + decider(r, cfg2)
        return out


# ---------------------------------------------------------------------------
# Liaison série vers l'Arduino
# ---------------------------------------------------------------------------
class LiaisonArduino:
    def __init__(self, port, baud):
        import serial  # pip install pyserial
        if port == "auto":
            cands = (glob.glob("/dev/cu.usbmodem*") + glob.glob("/dev/cu.usbserial*")
                     + glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))
            if not cands:
                raise RuntimeError("Aucun Arduino trouvé (port /dev/cu.usbmodem…). Branché ?")
            port = cands[0]
        self.ser = serial.Serial(port, baud, timeout=0)
        self.port = port
        self.dernier = ""
        time.sleep(2.0)          # l'Uno redémarre à l'ouverture du port
        self.ser.reset_input_buffer()
        self.tampon = b""
        print(f"[série] connecté à {port} ({baud} bauds)")

    def envoyer(self, ident, h, etat):
        dix = -1 if h is None else int(round(h * 10))
        ligne = f"L,{ident},{dix},{etat}\n"
        self.ser.write(ligne.encode("ascii"))
        print(f"[série] -> {ligne.strip()}")

    def lire(self):
        self.tampon += self.ser.read(256)
        while b"\n" in self.tampon:
            l, self.tampon = self.tampon.split(b"\n", 1)
            txt = l.decode("ascii", "replace").strip()
            if txt:
                self.dernier = txt
                print(f"[série] <- {txt}")
        return self.dernier


def journaliser(r, ident, etat, vrai_mm, mode):
    nouveau = not os.path.exists(FICHIER_MESURES)
    with open(FICHIER_MESURES, "a", newline="") as f:
        w = csv.writer(f)
        if nouveau:
            w.writerow(["date", "mode", "id", "vraie_hauteur_mm", "h_mesuree_mm", "sigma_mm",
                        "Z_mm", "k", "N", "etendue_px", "rms_px", "etat", "raison"])
        f6 = lambda v: "" if v is None else f"{v:.3f}"
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), mode, ident,
                    "" if vrai_mm is None else vrai_mm, f6(r["h"]), f6(r["sigma"]), f6(r["Z"]),
                    f6(r["k"]), r["N"], f"{r['etendue']:.0f}", f6(r["rms"]), etat, r["raison"]])


# ---------------------------------------------------------------------------
# Analyse des essais (protocole)
# ---------------------------------------------------------------------------
def analyser(fichier, cfg):
    lignes = list(csv.DictReader(open(fichier)))
    groupes = {}
    for l in lignes:
        if not l["vraie_hauteur_mm"] or not l["h_mesuree_mm"]:
            continue
        groupes.setdefault(float(l["vraie_hauteur_mm"]), []).append(l)
    if not groupes:
        print("Aucune mesure avec --vrai. Lance les essais avec --vrai 80 (par ex.).")
        return
    lim = cfg["seuil_mm"] + cfg["pas_mm"] / 2
    print(f"{'vraie':>7} {'N':>3} {'moyenne':>8} {'biais':>7} {'ecart-type':>10} "
          f"{'min':>7} {'max':>7}   OK / COURT / INC   verdict")
    stats = {}
    for v in sorted(groupes):
        g = groupes[v]
        h = np.array([float(l["h_mesuree_mm"]) for l in g])
        etats = [l["etat"] for l in g]
        nok, nc, ni = etats.count("OK"), etats.count("COURT"), etats.count("INC")
        attendu = "OK" if v > cfg["seuil_mm"] else "COURT"
        faux = nok if attendu == "COURT" else nc
        verdict = "DANGER: recolte a tort" if (attendu == "COURT" and nok) else (
            "erreur" if faux else "correct")
        stats[v] = h
        print(f"{v:7.1f} {len(h):3d} {h.mean():8.2f} {h.mean() - v:+7.2f} {h.std(ddof=1) if len(h) > 1 else 0:10.2f} "
              f"{h.min():7.2f} {h.max():7.2f}   {nok:2d} / {nc:5d} / {ni:3d}   {verdict}")
    if 80.0 in stats and 82.5 in stats:
        a, b = stats[80.0], stats[82.5]
        sd = math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) if len(a) > 1 and len(b) > 1 else float("nan")
        print(f"\nSéparation 80 / 82.5 : écart des moyennes = {b.mean() - a.mean():.2f} mm "
              f"(attendu 2.5), écart-type commun = {sd:.2f} mm, "
              f"séparation = {(b.mean() - a.mean()) / sd:.1f} sigma (il faut > 4)")
        print(f"  max(80) = {a.max():.2f}  <  limite {lim:.2f}  <  min(82.5) = {b.min():.2f} ? "
              f"{'OUI' if a.max() < lim < b.min() else 'NON'}")
    biais = np.mean([stats[v].mean() - v for v in stats])
    print(f"\nBiais moyen = {biais:+.2f} mm. S'il dépasse ±0.5 mm, refais la calibration "
          f"(touche c avec --ref) puis recommence les essais.")


# ---------------------------------------------------------------------------
# Affichage
# ---------------------------------------------------------------------------
COUL = {"OK": (0, 200, 0), "COURT": (0, 0, 230), "INC": (0, 165, 255), None: (200, 200, 200)}


def texte(img, s, y, coul=(255, 255, 255), taille=0.7):
    cv2.putText(img, s, (12, y), cv2.FONT_HERSHEY_SIMPLEX, taille, (0, 0, 0), 4)
    cv2.putText(img, s, (12, y), cv2.FONT_HERSHEY_SIMPLEX, taille, coul, 2)


def dessiner(img, mes, actif):
    for nature, val in mes.dessin:
        if nature == "marqueur":
            i, coins = val
            cv2.polylines(img, [np.int32(coins)], True, (255, 0, 255) if i == actif else (150, 0, 150), 2)
            cv2.putText(img, f"id {i}", tuple(np.int32(coins[0] + [0, -8])),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
        elif nature == "pied":
            cv2.drawMarker(img, tuple(np.int32(val)), (255, 255, 0), cv2.MARKER_CROSS, 14, 2)
        elif nature == "tige":
            for q in val:
                img[int(q[1]), int(q[0])] = (0, 255, 255)
        elif nature == "pointe":
            cv2.circle(img, tuple(np.int32(val)), 7, (0, 0, 255), 2)
    if mes.c is not None:
        cv2.drawMarker(img, tuple(np.int32(mes.c)), (0, 255, 0), cv2.MARKER_TILTED_CROSS, 16, 1)


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------
def boucle(cfg, args):
    K, D, taille_calib = charger_calibration()
    if K is not None and taille_calib != (cfg["largeur_image"], cfg["hauteur_image"]):
        print("[calib] résolution différente de la calibration : calibration ignorée")
        K = D = None
    print("[calib] distorsion corrigée" if K is not None else
          "[calib] pas de calibration caméra (conseillée : --calibrer-camera)")
    mes = Mesureur(cfg, K, D)
    cap = ouvrir_camera(cfg["camera_index"], cfg["largeur_image"], cfg["hauteur_image"])
    if cap is None:
        sys.exit(f"Impossible d'ouvrir la caméra {cfg['camera_index']}. Lance --choisir-camera.")
    ard = None
    if not args.test:
        try:
            ard = LiaisonArduino(args.port, cfg["baud"])
        except Exception as e:
            sys.exit(f"Erreur série : {e}\n(utilise --test pour travailler sans Arduino)")
    mode_2vues = False
    debug = False
    calibs = []
    dernier_global = None  # (id, r, etat, texte)
    fen = "Hauteur asperge (vue de dessus)"
    cv2.namedWindow(fen, cv2.WINDOW_NORMAL)
    print("Touches : q quitter | ESPACE vue manuelle (mode 2 vues) | x remise a zero | "
          "m mesurer maintenant | c calibrer H (avec --ref) | d masque | s photo")
    while True:
        ok, img = cap.read()
        if not ok:
            print("Image non reçue")
            break
        t = time.time()
        actif, infos = mes.traiter(img, t)
        aff = img.copy() if not debug or mes.masque_debug is None else \
            cv2.cvtColor(mes.masque_debug, cv2.COLOR_GRAY2BGR)
        dessiner(aff, mes, actif)

        # ---- cycle automatique : mesure à l'arrêt du chariot --------------
        p = mes.passages.get(actif) if actif is not None else None
        if p is not None and not mode_2vues:
            if mes.est_arrete(p, t):
                if not p.evalue_a_cet_arret:
                    p.evalue_a_cet_arret = True
                    r, etat, txt = mes.evaluer(p)
                    dernier_global = (p.id, r, etat, txt)
                    journaliser(r, p.id, etat, args.vrai, "auto")
                    if ard is not None and not p.envoye:
                        ard.envoyer(p.id, r["h"], etat)
                    if etat in ("OK", "COURT"):
                        p.envoye = True   # une seule mesure valide par passage
            else:
                p.evalue_a_cet_arret = False

        # ---- panneau d'information ----------------------------------------
        y = 30
        texte(aff, f"Camera {cfg['camera_index']}  socle {cfg['couleur_socle']}  H = {cfg['H_objectif_socle_mm']:.1f} mm"
                   f"  {'[TEST sans Arduino]' if ard is None else '[Arduino ' + ard.port + ']'}"
                   f"  {'[MODE 2 VUES]' if mode_2vues else '[AUTO]'}", y)
        y += 30
        if actif is None:
            texte(aff, "Aucun marqueur ArUco visible", y, (0, 165, 255))
        else:
            pa = mes.passages.get(actif)
            n = len(pa.M) if pa else 0
            etat_mvt = "ARRET" if pa and mes.est_arrete(pa, t) else "en mouvement"
            texte(aff, f"Asperge id {actif} : {n} images utiles, chariot {etat_mvt}"
                       f"{'  (' + infos.get(actif) + ')' if infos.get(actif) else ''}", y)
        y += 30
        if mode_2vues:
            for i, n in {i: len(v) for i, v in mes.vues_manuelles.items()}.items():
                texte(aff, f"  id {i} : {n} vue(s) capturee(s)", y)
                y += 26
            for i, (r, etat, txt) in mes.evaluer_vues_manuelles().items():
                dernier_global = (i, r, etat, txt)
        if dernier_global:
            i, r, etat, txt = dernier_global
            if r["h"] is not None:
                texte(aff, f"id {i} : profondeur pointe Z = {r['Z']:.1f} mm   k = {r['k']:.4f}", y)
                y += 34
                classe = round(r["h"] / cfg["pas_mm"]) * cfg["pas_mm"]
                texte(aff, f"HAUTEUR = {r['h']:.1f} +/- {r['sigma']:.1f} mm  (taille la plus proche {classe:g})",
                      y, COUL[etat], 0.9)
                y += 36
            texte(aff, txt, y, COUL[etat], 0.9)
            y += 34
        if ard is not None:
            rep = ard.lire()
            if rep:
                texte(aff, f"Arduino : {rep}", y, (255, 255, 0))
                y += 30
        if calibs:
            texte(aff, f"Calibration : H = {np.mean(calibs):.2f} mm ({len(calibs)} essais)", y, (255, 255, 0))

        cv2.imshow(fen, aff)
        touche = cv2.waitKey(1) & 0xFF
        if touche == ord("q"):
            break
        elif touche == ord(" "):
            mode_2vues = True
            print("Capture de la vue (ne bouge pas)…")
            imgs = [cap.read()[1] for _ in range(15)]
            res = mes.capturer_vue(imgs)
            print(f"  vues capturées par marqueur : {res}")
            for i, (r, etat, txt) in mes.evaluer_vues_manuelles().items():
                if r["h"] is not None:
                    print(f"  id {i} : Z = {r['Z']:.2f} mm, h = {r['h']:.2f} ± {r['sigma']:.2f} mm -> {txt}")
                else:
                    print(f"  id {i} : {txt}")
        elif touche == ord("x"):
            mes.passages.clear()
            mes.vues_manuelles.clear()
            mode_2vues = False
            dernier_global = None
            print("Remise à zéro (nouveau cycle)")
        elif touche == ord("m"):
            if mode_2vues:
                out = mes.evaluer_vues_manuelles()
                for i, (r, etat, txt) in out.items():
                    journaliser(r, i, etat, args.vrai, "2vues")
                    if ard is not None:
                        ard.envoyer(i, r["h"], etat)
                    print(f"  id {i} enregistré : {txt}")
                mes.vues_manuelles.clear()
            elif p is not None:
                r, etat, txt = mes.evaluer(p)
                dernier_global = (p.id, r, etat, txt)
                journaliser(r, p.id, etat, args.vrai, "manuel")
                if ard is not None:
                    ard.envoyer(p.id, r["h"], etat)
                print(f"  id {p.id} : {txt}")
        elif touche == ord("c"):
            if args.ref is None:
                print("Lance le programme avec --ref <hauteur exacte de l'objet de référence en mm>")
            elif dernier_global is None or dernier_global[1]["k"] is None:
                print("Fais d'abord une mesure de l'objet de référence")
            else:
                k = dernier_global[1]["k"]
                e = cfg["marqueur_au_dessus_socle_mm"]
                # h_ref = H - (H - e)/k   =>   H = (h_ref - e/k) / (1 - 1/k)
                H_est = (args.ref - e / k) / (1.0 - 1.0 / k)
                calibs.append(H_est)
                print(f"  essai {len(calibs)} : H = {H_est:.2f} mm ; moyenne = {np.mean(calibs):.2f} mm "
                      f"(écart-type {np.std(calibs):.2f}). Touche 'w' pour enregistrer.")
        elif touche == ord("w") and calibs:
            cfg["H_objectif_socle_mm"] = round(float(np.mean(calibs)), 2)
            sauver_config(cfg)
            mes.cfg = cfg
        elif touche == ord("d"):
            debug = not debug
        elif touche == ord("s"):
            nom = os.path.join(DOSSIER, f"photo_{time.strftime('%H%M%S')}.png")
            cv2.imwrite(nom, img)
            print(f"Photo : {nom}")
    cap.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="Mesure de hauteur d'asperge par webcam (vue de dessus)")
    ap.add_argument("--choisir-camera", action="store_true", help="choisir la PC-LM1E (index 0, 1…)")
    ap.add_argument("--camera", type=int, help="forcer l'index de la caméra (et l'enregistrer)")
    ap.add_argument("--generer-impressions", action="store_true", help="créer les PNG des marqueurs et du damier")
    ap.add_argument("--calibrer-camera", action="store_true", help="calibration focale/distorsion avec le damier")
    ap.add_argument("--H", type=float, help="hauteur objectif -> dessus du socle en mm (enregistrée)")
    ap.add_argument("--socle", choices=["noir", "blanc"],
                    help="couleur du dessus du socle : noir (ou gris foncé) / blanc (ou clair) (enregistrée)")
    ap.add_argument("--marqueur-mm", type=float, help="côté mesuré du carré noir du marqueur (enregistré)")
    ap.add_argument("--offset", type=float, nargs=2, metavar=("DX", "DY"),
                    help="position de l'axe de la tige / centre du marqueur, en mm (enregistrée)")
    ap.add_argument("--test", action="store_true", help="sans Arduino")
    ap.add_argument("--port", default="auto", help="port série (défaut : auto)")
    ap.add_argument("--vrai", type=float, help="hauteur réelle de l'objet testé (pour le journal)")
    ap.add_argument("--ref", type=float, help="hauteur exacte de l'objet de référence (calibration, touche c)")
    ap.add_argument("--analyser", nargs="?", const=FICHIER_MESURES, help="statistiques des essais")
    args = ap.parse_args()

    cfg = charger_config()
    modifie = False
    if args.camera is not None:
        cfg["camera_index"] = args.camera
        modifie = True
    if args.H is not None:
        cfg["H_objectif_socle_mm"] = args.H
        modifie = True
    if args.socle is not None:
        cfg["couleur_socle"] = args.socle
        modifie = True
    if args.marqueur_mm is not None:
        cfg["taille_marqueur_mm"] = args.marqueur_mm
        modifie = True
    if args.offset is not None:
        cfg["offset_tige_mm"] = list(args.offset)
        modifie = True
    if modifie or not os.path.exists(FICHIER_CONFIG):
        sauver_config(cfg)

    if args.choisir_camera:
        choisir_camera(cfg)
    elif args.generer_impressions:
        generer_impressions(cfg)
    elif args.calibrer_camera:
        calibrer_camera(cfg)
    elif args.analyser:
        analyser(args.analyser, cfg)
    else:
        boucle(cfg, args)


if __name__ == "__main__":
    main()
