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
from collections import Counter, deque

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
    # correction de biais de pointe (mm), calculée par analyse_session.py sur des
    # asperges de hauteur connue : h = H - (H - e)/k + correction
    "correction_hauteur_mm": 0.0,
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
    # La tige est cherchée dans un SECTEUR issu du centre de l'image et passant par le
    # pied prévu (une verticale se projette sur cette droite).
    "diametre_tige_max_mm": 14.0,  # diamètre max de la tige ; plus large = main / doigt -> rejet
    "tolerance_pied_mm": 4.0,      # erreur tolérée sur la position du pied (offset mal mesuré)
    "facteur_zone_large": 3.0,     # zone de contrôle autour du secteur (fond, objets collés)
    "trou_max_mm": 1.5,            # interruption tolérée le long de la silhouette
    "tolerance_h_image_mm": 15.0,  # hauteur estimée sur UNE image : doit être dans [min-15, max+15]
    "fond_parasite_max": 0.25,     # fraction max de pixels "tige" hors du secteur (fond non uniforme)
    "objet_colle_max": 0.25,       # pixels collés à la tige mais hors secteur / pixels de tige
    "coherence_max_mm": 15.0,      # |h passage - h image médiane| max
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
    # --- détecteur de pied/pointe : "classique" (seuillage) ou "yolo" (modèle entraîné) ---
    "detecteur": "classique",
    "modele_yolo": "modeles/asperge_pose.pt",
    "yolo_imgsz": 640,
    "yolo_conf_min": 0.4,          # confiance minimale de la détection "asperge"
    "yolo_conf_point_min": 0.5,    # confiance minimale du pied et de la pointe
    "alignement_max_mm": 4.0,      # écart max de la pointe à la droite centre->pied (mm, socle)
    "affiner_pointe_yolo": True,   # affiner la pointe YOLO sur la silhouette locale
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
def camera_externe_linux():
    """Index de la première webcam USB (pas la caméra intégrée du portable), sinon None."""
    import glob
    for d in sorted(glob.glob("/sys/class/video4linux/video*"), key=lambda x: int(x.rsplit("video", 1)[1])):
        try:
            nom = open(os.path.join(d, "name")).read().strip()
            idx = open(os.path.join(d, "index")).read().strip()
        except OSError:
            continue
        if idx == "0" and "integrated" not in nom.lower():   # index 0 = flux image (1 = métadonnées)
            return int(d.rsplit("video", 1)[1]), nom
    return None


def ouvrir_camera(index, largeur, hauteur):
    if sys.platform.startswith("linux") and not os.path.exists(f"/dev/video{index}"):
        ext = camera_externe_linux()
        if ext is not None:
            print(f"Caméra {index} absente : webcam USB trouvée en {ext[0]} ({ext[1]})")
            index = ext[0]
    if sys.platform == "darwin":
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    elif sys.platform.startswith("linux"):
        cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    else:
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        return None
    # MJPG : 30 images/s en 1280x720 au lieu de 10 (format brut YUYV limité par l'USB)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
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
    h = H - Z + cfg.get("correction_hauteur_mm", 0.0)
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


def verifier_coherence(r, h_images, cfg):
    """La hauteur du passage (parallaxe) doit concorder avec la hauteur estimée image
    par image depuis l'alignement pied-pointe : sinon le point suivi n'est pas la
    pointe de la tige du marqueur."""
    if not h_images:
        return r
    h_med = float(np.median(h_images))
    r["h_image_mediane"] = h_med
    if r["valide"] and abs(r["h"] - h_med) > cfg["coherence_max_mm"]:
        r["valide"] = False
        r["raison"] = f"incoherence : parallaxe {r['h']:.0f} mm / alignement {h_med:.0f} mm"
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
        self.Hi = []           # hauteur estimée image par image (contrôle de cohérence)
        self.n_rejets = 0
        self.rejets = Counter()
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
        self.diags = {}            # id -> diagnostic de l'image actuelle (affichage)
        self.yolo, self.yolo_dets = None, []
        if cfg.get("detecteur") == "yolo":
            import yolo_asperge
            chemin = cfg["modele_yolo"]
            if not os.path.isabs(chemin):
                chemin = os.path.join(DOSSIER, chemin)
            self.yolo = yolo_asperge.DetecteurYolo(chemin, cfg["yolo_imgsz"], conf_min=0.1)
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
        """Trouve la pointe de la tige associée à un marqueur.

        Contrainte physique utilisée : caméra verticale => une tige verticale se
        projette sur une droite passant par le centre optique c ; son pied (au niveau
        du socle) est à la distance rho_pied de c, sa pointe plus loin, à rho_pointe,
        avec rho_pointe / rho_pied = H / Z. On n'accepte la pointe que si :
          1. le fond autour est uniforme (sinon le seuil n'a pas de sens) ;
          2. une silhouette CONTINUE part du pied prévu, dans un secteur étroit ;
          3. rien de séparé ne continue plus loin dans le secteur (corps invisible, objet) ;
          4. la silhouette a la largeur d'une tige (pas une main) et n'est pas collée
             à un objet qui sort du secteur (doigt, règle, ombre) ;
          5. l'extrémité est fine (sinon la pointe est cachée) ;
          6. la hauteur estimée sur cette seule image est plausible (55-110 mm ± 15).
        Retourne (pointe ou None, raison du rejet, diag pour l'affichage)."""
        if self.yolo is not None:
            return self.detecter_pointe_yolo(img, coins, masque_marqueurs)
        cfg = self.cfg
        h_img, w_img = img.shape[:2]
        c = self.c
        m = coins.mean(0)
        S = cfg["taille_marqueur_mm"]
        ux = ((coins[1] - coins[0]) + (coins[2] - coins[3])) / (2 * S)
        uy = ((coins[3] - coins[0]) + (coins[2] - coins[1])) / (2 * S)
        px_mm = 0.5 * (np.linalg.norm(ux) + np.linalg.norm(uy))   # px/mm au niveau du socle
        ox, oy = cfg["offset_tige_mm"]
        b = m + ox * ux + oy * uy
        diag = {"pied": b}
        rho_b = float(np.linalg.norm(b - c))
        if rho_b < cfg["distance_radiale_min_px"]:
            return None, "pied sous l'axe optique : decaler la camera lateralement", diag
        u = (b - c) / rho_b
        v = np.array([-u[1], u[0]])
        H = cfg["H_objectif_socle_mm"]
        tol_h = cfg["tolerance_h_image_mm"]
        k_max = H / max(H - cfg["hauteur_max_mm"] - tol_h, 10.0)
        r_t = cfg["diametre_tige_max_mm"] / 2.0
        demi = r_t + cfg["tolerance_pied_mm"]           # demi-largeur du secteur (mm, socle)
        rho0 = rho_b - (r_t + 3.0) * px_mm
        rho1 = rho_b * k_max + 5.0 * px_mm

        def secteur(dmm):
            a = dmm * px_mm / rho_b
            return np.array([c + r_ * (u * math.cos(s_ * a) + v * math.sin(s_ * a))
                             for r_, s_ in ((rho0, -1), (rho1, -1), (rho1, 1), (rho0, 1))])
        diag["secteur"] = secteur(demi)
        diag["zone"] = secteur(demi * cfg["facteur_zone_large"])
        zone = np.zeros((h_img, w_img), np.uint8)
        cv2.fillConvexPoly(zone, np.int32(np.round(diag["zone"])), 255)
        zone[masque_marqueurs > 0] = 0
        if zone.sum() == 0:
            return None, "zone de recherche hors image", diag
        fg = self.premier_plan(img, zone)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        diag["fg"] = fg

        def polaire(xs, ys):
            d = np.stack([xs, ys], 1).astype(float) - c
            rho = np.hypot(d[:, 0], d[:, 1])
            q = np.arctan2(d @ v, d @ u) * rho_b / px_mm   # écart latéral en mm au niveau du socle
            return rho, q

        # 1. fond uniforme ?
        zy, zx = np.nonzero(zone)
        _, qz = polaire(zx, zy)
        hors = np.abs(qz) > demi
        frac = float((fg[zy[hors], zx[hors]] > 0).mean()) if hors.any() else 0.0
        if frac > cfg["fond_parasite_max"]:
            return None, f"fond non uniforme autour de la tige ({frac:.0%}) : fond mat d'une seule couleur", diag

        ys, xs = np.nonzero(fg)
        if len(xs) == 0:
            return None, "rien au pied prevu (pas de tige ?)", diag
        rho, q = polaire(xs, ys)
        dans = (np.abs(q) <= demi) & (rho >= rho0) & (rho <= rho1)
        # 2. silhouette qui part du pied : axe réel (q0) estimé près du pied
        pres_pied = dans & (rho <= rho_b + 3.0 * px_mm)
        if pres_pied.sum() < cfg["aire_min_px"] / 4:
            return None, "rien au pied prevu (pas de tige, ou --offset faux ?)", diag
        q0 = float(np.median(q[pres_pied]))
        diag["q0"] = q0
        ang0 = q0 * px_mm / rho_b
        diag["pied_reel"] = c + rho_b * (u * math.cos(ang0) + v * math.sin(ang0))
        tige = dans & (np.abs(q - q0) <= r_t + 1.0)
        rt, xt, yt = rho[tige], xs[tige], ys[tige]
        occ = np.bincount(np.floor(rt - rho0).astype(int), minlength=int(rho1 - rho0) + 2)
        i_pied_max = int(rho_b + 3.0 * px_mm - rho0)
        occupe = np.nonzero(occ[:i_pied_max + 1])[0]
        if len(occupe) == 0:
            return None, "rien au pied prevu (pas de tige ?)", diag
        i = int(occupe[0])
        trou_max = max(2, int(cfg["trou_max_mm"] * px_mm))
        fin_run, trou = i, 0
        while i < len(occ):
            if occ[i] > 0:
                fin_run, trou = i, 0
            else:
                trou += 1
                if trou > trou_max:
                    break
            i += 1
        rho_t = rho0 + fin_run + 1.0
        # 3. morceau séparé plus loin dans l'axe ?
        plus_loin = int((rt > rho_t + trou_max).sum())
        if plus_loin > cfg["aire_min_px"] / 2:
            return None, "silhouette coupee : morceau separe plus loin (corps invisible ? objet ?)", diag
        sel_run = rt <= rho_t
        xt, yt, rt = xt[sel_run], yt[sel_run], rt[sel_run]
        if len(xt) < cfg["aire_min_px"]:
            return None, "silhouette trop petite", diag
        masque_tige = np.zeros((h_img, w_img), np.uint8)
        masque_tige[yt, xt] = 255
        diag["masque_tige"] = masque_tige
        # 4a. largeur d'une tige ?
        largeurs = occ[int(rt.min() - rho0):fin_run + 1]
        corps = largeurs[: max(1, int(len(largeurs) * 0.7))]
        echelle = px_mm * (rho0 + np.arange(len(corps)) + int(rt.min() - rho0)) / rho_b
        diam = float(np.median(corps / echelle))
        if diam > cfg["diametre_tige_max_mm"] * 1.3:
            return None, f"silhouette trop large ({diam:.0f} mm) : main, doigt ?", diag
        # 4b. collée à un objet qui sort du secteur ?
        n_lab, lab = cv2.connectedComponents(fg, connectivity=8)
        ids_tige = np.unique(lab[yt, xt])
        ids_tige = ids_tige[ids_tige > 0]
        colle = np.isin(lab[ys, xs], ids_tige) & (np.abs(q - q0) > r_t + 1.5)
        if colle.sum() > cfg["objet_colle_max"] * len(xt):
            return None, "objet colle a la tige (ombre, doigt, regle ?)", diag
        # 5. extrémité fine ?
        pointe = np.stack([xt, yt], 1)[rt >= rho_t - 1.5].astype(float).mean(0)
        diag["pointe"] = pointe
        mb = cfg["marge_bord_px"]
        if not (mb <= pointe[0] <= w_img - 1 - mb and mb <= pointe[1] <= h_img - 1 - mb):
            return None, "pointe au bord de l'image", diag
        d = cfg["controle_pointe_px"]
        bout = occ[max(0, fin_run - d + 1):fin_run + 1]
        if bout.max() > cfg["largeur_pointe_max"] * d:
            return None, "bout large : pointe cachee (decaler la camera) ou objet contre la tige", diag
        # 6. hauteur plausible sur cette image ?
        rho_p = float(np.linalg.norm(pointe - c))
        h_img_mm = H * (1.0 - rho_b / rho_p)
        diag["h_image"] = h_img_mm
        if h_img_mm < cfg["hauteur_min_mm"] - tol_h:
            return None, f"point suivi trop bas (h~{h_img_mm:.0f} mm) : ce n'est pas la pointe", diag
        if h_img_mm > cfg["hauteur_max_mm"] + tol_h:
            return None, f"point suivi trop haut (h~{h_img_mm:.0f} mm) : objet parasite ?", diag
        return pointe, "", diag

    # -- variante YOLO-pose -------------------------------------------------
    def detecter_pointe_yolo(self, img, coins, masque_marqueurs):
        """Le modèle donne pied et pointe ; on garde les mêmes contrôles géométriques :
        pied près du pied prévu, une seule tige candidate, points sûrs, pointe alignée
        sur la droite centre optique -> pied, hauteur plausible sur l'image."""
        cfg = self.cfg
        h_img, w_img = img.shape[:2]
        c = self.c
        S = cfg["taille_marqueur_mm"]
        m = coins.mean(0)
        ux = ((coins[1] - coins[0]) + (coins[2] - coins[3])) / (2 * S)
        uy = ((coins[3] - coins[0]) + (coins[2] - coins[1])) / (2 * S)
        px_mm = 0.5 * (np.linalg.norm(ux) + np.linalg.norm(uy))
        ox, oy = cfg["offset_tige_mm"]
        b = m + ox * ux + oy * uy
        diag = {"pied": b}
        if np.linalg.norm(b - c) < cfg["distance_radiale_min_px"]:
            return None, "pied sous l'axe optique : decaler la camera lateralement", diag
        rayon = (cfg["diametre_tige_max_mm"] / 2 + cfg["tolerance_pied_mm"]) * px_mm
        cands = [d for d in self.yolo_dets
                 if d.conf >= cfg["yolo_conf_min"] and np.linalg.norm(d.pied - b) <= rayon]
        diag["yolo_tous"] = self.yolo_dets
        if not cands:
            proches = [d for d in self.yolo_dets if np.linalg.norm(d.pied - b) <= rayon]
            if proches:
                return None, f"YOLO : tige peu sure au pied prevu (conf {max(d.conf for d in proches):.2f})", diag
            return None, "YOLO : aucune tige au pied prevu", diag
        cands.sort(key=lambda d: -d.conf)
        d = cands[0]
        if len(cands) > 1 and np.linalg.norm(cands[1].pointe - d.pointe) > 10:
            return None, "YOLO : plusieurs tiges candidates au meme pied", diag
        diag["boite"] = d.boite
        diag["yolo_conf"] = (d.conf, d.conf_pied, d.conf_pointe)
        pied = d.pied
        diag["pied_reel"] = pied
        diag["q0"] = float(np.linalg.norm(pied - b) / px_mm)
        if d.conf_pied < cfg["yolo_conf_point_min"]:
            return None, f"YOLO : pied incertain ({d.conf_pied:.2f})", diag
        pointe = d.pointe.copy()
        diag["pointe"] = pointe
        if d.conf_pointe < cfg["yolo_conf_point_min"]:
            return None, f"YOLO : pointe non visible ({d.conf_pointe:.2f}) : decaler la camera ?", diag
        rho_pied = float(np.linalg.norm(pied - c))
        u = (pied - c) / rho_pied
        if cfg["affiner_pointe_yolo"]:
            pointe = self.affiner_pointe(img, pointe, u, masque_marqueurs)
            diag["pointe"] = pointe
        dp = pointe - c
        rho_p = float(np.linalg.norm(dp))
        ecart = abs(u[0] * dp[1] - u[1] * dp[0]) * (rho_pied / max(rho_p, 1e-6)) / px_mm
        if ecart > cfg["alignement_max_mm"]:
            return None, f"pointe pas alignee avec le pied ({ecart:.1f} mm) : tige penchee ou autre objet", diag
        if rho_p <= rho_pied:
            return None, "pointe plus pres du centre que le pied : incoherent", diag
        mb = cfg["marge_bord_px"]
        if not (mb <= pointe[0] <= w_img - 1 - mb and mb <= pointe[1] <= h_img - 1 - mb):
            return None, "pointe au bord de l'image", diag
        H = cfg["H_objectif_socle_mm"]
        tol_h = cfg["tolerance_h_image_mm"]
        h_im = H * (1.0 - rho_pied / rho_p)
        diag["h_image"] = h_im
        if h_im < cfg["hauteur_min_mm"] - tol_h:
            return None, f"point suivi trop bas (h~{h_im:.0f} mm) : ce n'est pas la pointe", diag
        if h_im > cfg["hauteur_max_mm"] + tol_h:
            return None, f"point suivi trop haut (h~{h_im:.0f} mm) : objet parasite ?", diag
        return pointe, "", diag

    def affiner_pointe(self, img, pointe, u, masque_marqueurs, R=10):
        """Recale la pointe YOLO sur l'extrémité de la silhouette dans un petit disque.
        Si la silhouette locale n'est pas nette, on garde la pointe YOLO."""
        h_img, w_img = img.shape[:2]
        zone = np.zeros((h_img, w_img), np.uint8)
        cv2.circle(zone, tuple(np.int32(np.round(pointe))), 2 * R, 255, -1)
        zone[masque_marqueurs > 0] = 0
        if zone.sum() == 0:
            return pointe
        fg = self.premier_plan(img, zone)
        n, lab = cv2.connectedComponents(fg, connectivity=8)
        if n <= 1:
            return pointe
        ys, xs = np.nonzero(fg)
        dist = np.hypot(xs - pointe[0], ys - pointe[1])
        if dist.min() > 4:
            return pointe
        cible = lab[ys[np.argmin(dist)], xs[np.argmin(dist)]]
        sel = (lab[ys, xs] == cible) & (dist <= R)
        if sel.sum() < 5:
            return pointe
        pts = np.stack([xs[sel], ys[sel]], 1).astype(float)
        proj = (pts - self.c) @ u
        nouvelle = pts[proj >= proj.max() - 1.5].mean(0)
        return nouvelle if np.linalg.norm(nouvelle - pointe) <= R else pointe

    # -- traitement d'une image ----------------------------------------------
    def traiter(self, img, t):
        cfg = self.cfg
        self.diags = {}
        h_img, w_img = img.shape[:2]
        if self.c is None:
            self.c = (np.array([self.K[0, 2], self.K[1, 2]]) if self.K is not None
                      else np.array([w_img / 2.0, h_img / 2.0]))
        gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if self.yolo is not None:
            self.yolo_dets = self.yolo.predire(img)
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
            pointe, raison, diag = self.detecter_pointe(img, coins, masque_marqueurs)
            diag["coins"] = coins
            self.diags[i] = diag
            p = self.passages.get(i)
            if p is None:
                p = self.passages[i] = Passage(i)
            p.vu = t
            m_u = self.non_distordu(coins).mean(0)
            p.histo.append((t, m_u))
            while p.histo and t - p.histo[0][0] > 3.0:
                p.histo.popleft()
            infos[i] = raison
            if pointe is None:
                p.n_rejets += 1
                p.rejets[raison.split(" (")[0].split(" :")[0]] += 1
            else:
                t_u = self.non_distordu(pointe)[0]
                if not p.M or np.linalg.norm(m_u - p.M[-1]) > 0.5:
                    p.M.append(m_u)
                    p.P.append(t_u)
                    p.Hi.append(diag["h_image"])
                    if len(p.M) > 400:
                        p.M.pop(0)
                        p.P.pop(0)
                        p.Hi.pop(0)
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
        verifier_coherence(r, p.Hi, self.cfg)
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
            if self.yolo is not None:
                self.yolo_dets = self.yolo.predire(img)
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
                pointe, _, _ = self.detecter_pointe(img, coins, mm)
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
                r.update(k=k, Z=Z, h=H - Z + cfg2.get("correction_hauteur_mm", 0.0),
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


def dessiner(img, mes, actif, infos, debug=False):
    """Légende : cadre magenta = marqueur ; secteur cyan = où la tige peut être ;
    cadre gris = zone de contrôle du fond ; croix cyan = pied prévu ; rond cyan = pied
    retrouvé ; contour jaune = silhouette retenue ; rond rouge = pointe suivie (image
    acceptée) ; rond orange barré = extrémité trouvée mais image rejetée."""
    for i, dg in mes.diags.items():
        if debug and "fg" in dg:
            vert = dg["fg"] > 0
            img[vert] = (0.4 * img[vert] + 0.6 * np.array([0, 255, 0])).astype(np.uint8)
        coins = dg["coins"]
        cv2.polylines(img, [np.int32(coins)], True, (255, 0, 255) if i == actif else (150, 0, 150), 2)
        cv2.putText(img, f"id {i}", tuple(np.int32(coins[0] + [0, -8])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
        if "zone" in dg:
            cv2.polylines(img, [np.int32(dg["zone"])], True, (130, 130, 130), 1)
        if "secteur" in dg:
            cv2.polylines(img, [np.int32(dg["secteur"])], True, (255, 255, 0), 1)
        cv2.drawMarker(img, tuple(np.int32(dg["pied"])), (255, 255, 0), cv2.MARKER_CROSS, 16, 2)
        if "pied_reel" in dg:
            cv2.circle(img, tuple(np.int32(dg["pied_reel"])), 6, (255, 255, 0), 2)
            if abs(dg.get("q0", 0)) > 2:
                cv2.putText(img, f"pied decale {dg['q0']:+.0f} mm", tuple(np.int32(dg["pied_reel"] + [10, 20])),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
        if "boite" in dg:
            x0, y0, x1, y1 = map(int, dg["boite"])
            cv2.rectangle(img, (x0, y0), (x1, y1), (220, 220, 220), 1)
            cg, cp, ct = dg["yolo_conf"]
            cv2.putText(img, f"YOLO {cg:.2f} pied {cp:.2f} pointe {ct:.2f}", (x0, max(15, y0 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
        if "masque_tige" in dg:
            cnts, _ = cv2.findContours(dg["masque_tige"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cnts, -1, (0, 255, 255), 2)
        if "pointe" in dg:
            pt = tuple(np.int32(dg["pointe"]))
            if not infos.get(i):
                cv2.line(img, tuple(np.int32(mes.c)), pt, (0, 200, 0), 1)
                cv2.circle(img, pt, 9, (0, 0, 255), 2)
                cv2.putText(img, f"pointe h~{dg['h_image']:.0f}", (pt[0] + 12, pt[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            else:
                cv2.circle(img, pt, 9, (0, 165, 255), 2)
                cv2.line(img, (pt[0] - 9, pt[1] - 9), (pt[0] + 9, pt[1] + 9), (0, 165, 255), 2)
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
    t_resultat = time.time()
    fen = "Hauteur asperge (vue de dessus)"
    cv2.namedWindow(fen, cv2.WINDOW_NORMAL)
    print("Touches : q quitter | ESPACE vue manuelle (mode 2 vues) | x remise a zero | "
          "m mesurer maintenant | c calibrer H (avec --ref) | d pixels 'tige' en vert | s photo")
    while True:
        ok, img = cap.read()
        if not ok:
            print("Image non reçue")
            break
        t = time.time()
        actif, infos = mes.traiter(img, t)
        aff = img.copy()
        dessiner(aff, mes, actif, infos, debug)

        # ---- cycle automatique : mesure à l'arrêt du chariot --------------
        p = mes.passages.get(actif) if actif is not None else None
        if p is not None and not mode_2vues:
            if mes.est_arrete(p, t):
                if not p.evalue_a_cet_arret:
                    p.evalue_a_cet_arret = True
                    r, etat, txt = mes.evaluer(p)
                    dernier_global = (p.id, r, etat, txt)
                    t_resultat = t
                    journaliser(r, p.id, etat, args.vrai, "auto")
                    if ard is not None and not p.envoye:
                        ard.envoyer(p.id, r["h"], etat)
                    if etat in ("OK", "COURT"):
                        p.envoye = True   # une seule mesure valide par passage
            else:
                p.evalue_a_cet_arret = False

        # ---- panneau d'information ----------------------------------------
        y = 30
        texte(aff, f"Camera {cfg['camera_index']}  {cfg['detecteur']}  socle {cfg['couleur_socle']}  H = {cfg['H_objectif_socle_mm']:.1f} mm"
                   f"  {'[TEST sans Arduino]' if ard is None else '[Arduino ' + ard.port + ']'}"
                   f"  {'[MODE 2 VUES]' if mode_2vues else '[AUTO]'}", y)
        y += 30
        if actif is None:
            texte(aff, "IMAGE ACTUELLE : aucun marqueur ArUco visible", y, (0, 165, 255))
            y += 30
        else:
            raison = infos.get(actif)
            dg = mes.diags.get(actif, {})
            if raison:
                texte(aff, f"IMAGE ACTUELLE id {actif} : REJETEE - {raison}", y, (0, 165, 255))
            else:
                texte(aff, f"IMAGE ACTUELLE id {actif} : pointe suivie (h sur cette image ~{dg['h_image']:.0f} mm)",
                      y, (0, 220, 0))
            y += 30
            pa = mes.passages.get(actif)
            if pa:
                etat_mvt = "ARRET" if mes.est_arrete(pa, t) else "en mouvement"
                princ = pa.rejets.most_common(1)
                texte(aff, f"PASSAGE EN COURS id {actif} : {len(pa.M)} images acceptees, {pa.n_rejets} rejetees"
                           f"{' (surtout : ' + princ[0][0] + ')' if princ else ''} - chariot {etat_mvt}",
                      y, (230, 230, 230), 0.6)
                y += 30
        y += 6
        if mode_2vues:
            for i, n in {i: len(v) for i, v in mes.vues_manuelles.items()}.items():
                texte(aff, f"  id {i} : {n} vue(s) capturee(s)", y)
                y += 26
            for i, (r, etat, txt) in mes.evaluer_vues_manuelles().items():
                dernier_global = (i, r, etat, txt)
                t_resultat = t
        if dernier_global:
            i, r, etat, txt = dernier_global
            texte(aff, f"DERNIER RESULTAT (id {i}, il y a {t - t_resultat:.0f} s) :", y, (200, 200, 200), 0.6)
            y += 30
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
                t_resultat = t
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
    ap.add_argument("--detecteur", choices=["classique", "yolo"],
                    help="trouver pied/pointe par seuillage (classique) ou YOLO-pose (enregistré)")
    ap.add_argument("--modele-yolo", help="chemin du modèle YOLO-pose .pt (enregistré)")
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
    if args.detecteur is not None:
        cfg["detecteur"] = args.detecteur
        modifie = True
    if args.modele_yolo is not None:
        cfg["modele_yolo"] = args.modele_yolo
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
