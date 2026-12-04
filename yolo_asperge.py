#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""YOLO-pose pour trouver le PIED et la POINTE de chaque asperge.

Le modèle remplace la séparation tige / fond (fragile avec l'éclairage et les
couleurs). La hauteur reste calculée par asperge_hauteur.py avec le marqueur et
le déplacement du chariot ; les contrôles géométriques restent actifs.

Points clés (dans cet ordre) :
    0 = pied  : centre de la tige au ras du DESSUS du socle
    1 = pointe : extrémité de la pointe

Étapes (voir README, section YOLO) :
    python yolo_asperge.py collecter            # photos avec la webcam
    python yolo_asperge.py annoter              # cliquer pied puis pointe
    python yolo_asperge.py entrainer            # ~30-60 min sur un Mac M1/M2
    python yolo_asperge.py tester               # aperçu des détections
    python asperge_hauteur.py --test --detecteur yolo

Installation : ~/webcam-test/bin/python -m pip install ultralytics
(ultralytics est sous licence AGPL-3.0 : libre pour un projet d'étudiants.)
"""
import argparse
import glob
import os
import random
import shutil
import sys
import time

import cv2
import numpy as np

DOSSIER = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(DOSSIER, "dataset")
MODELE_DEFAUT = os.path.join(DOSSIER, "modeles", "asperge_pose.pt")


# ---------------------------------------------------------------------------
# Détecteur utilisé par asperge_hauteur.py
# ---------------------------------------------------------------------------
class Detection:
    __slots__ = ("boite", "conf", "pied", "pointe", "conf_pied", "conf_pointe")

    def __init__(self, boite, conf, kp, kc):
        self.boite = boite
        self.conf = conf
        self.pied, self.pointe = kp[0], kp[1]
        self.conf_pied, self.conf_pointe = kc[0], kc[1]


class DetecteurYolo:
    def __init__(self, chemin, imgsz=640, conf_min=0.25):
        try:
            from ultralytics import YOLO
        except ImportError:
            sys.exit("ultralytics manquant : ~/webcam-test/bin/python -m pip install ultralytics")
        if not os.path.exists(chemin):
            sys.exit(f"Modèle YOLO introuvable : {chemin}\n"
                     "Entraîne-le d'abord : python yolo_asperge.py entrainer")
        import torch
        self.device = "mps" if torch.backends.mps.is_available() else (
            "cuda" if torch.cuda.is_available() else "cpu")
        self.model = YOLO(chemin)
        self.imgsz = imgsz
        self.conf_min = conf_min
        print(f"[YOLO] {chemin} sur {self.device}")

    def predire(self, img):
        r = self.model.predict(img, imgsz=self.imgsz, conf=self.conf_min, device=self.device,
                               verbose=False)[0]
        dets = []
        if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
            return dets
        boites = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        kps = r.keypoints.xy.cpu().numpy()
        kcs = (r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None
               else np.ones(kps.shape[:2]))
        for b, c, kp, kc in zip(boites, confs, kps, kcs):
            dets.append(Detection(b, float(c), kp.astype(float), kc.astype(float)))
        return dets


# ---------------------------------------------------------------------------
# 1. Collecte de photos
# ---------------------------------------------------------------------------
def collecter(dossier):
    import asperge_hauteur as ah
    cfg = ah.charger_config()
    brut = os.path.join(dossier, "brut")
    os.makedirs(brut, exist_ok=True)
    cap = ah.ouvrir_camera(cfg["camera_index"], cfg["largeur_image"], cfg["hauteur_image"])
    if cap is None:
        sys.exit("Caméra introuvable (asperge_hauteur.py --choisir-camera)")
    auto, t_der = False, 0.0
    print("ESPACE = une photo | a = photo auto toutes les 0,4 s (pousse le chariot) | q = quitter")
    while True:
        ok, img = cap.read()
        if not ok:
            break
        t = time.time()
        prendre = auto and t - t_der > 0.4
        aff = img.copy()
        n = len(glob.glob(os.path.join(brut, "*.jpg")))
        ah.texte(aff, f"{n} photos  |  ESPACE photo  a auto={'OUI' if auto else 'non'}  q quitter", 30)
        ah.texte(aff, "Varie : hauteurs, couleurs, eclairage, sens, position, mains/regle (parfois)", 60,
                 (200, 200, 200), 0.6)
        cv2.imshow("Collecte YOLO", aff)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("a"):
            auto = not auto
        if k == ord(" ") or prendre:
            nom = os.path.join(brut, time.strftime("img_%Y%m%d_%H%M%S_") + f"{int(t * 1000) % 1000:03d}.jpg")
            cv2.imwrite(nom, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            t_der = t
    cap.release()
    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# 2. Annotation : clic pied, clic pointe
# ---------------------------------------------------------------------------
def boite_depuis_points(pied, pointe, w, h):
    lng = float(np.linalg.norm(np.subtract(pointe, pied)))
    marge = max(30.0, 0.35 * lng)
    x0 = max(0.0, min(pied[0], pointe[0]) - marge)
    x1 = min(w - 1.0, max(pied[0], pointe[0]) + marge)
    y0 = max(0.0, min(pied[1], pointe[1]) - marge)
    y1 = min(h - 1.0, max(pied[1], pointe[1]) + marge)
    return x0, y0, x1, y1


def ecrire_labels(chemin, asperges, w, h):
    """asperges : liste de (pied(x,y), pointe(x,y), pointe_visible)."""
    with open(chemin, "w") as f:
        for pied, pointe, vis in asperges:
            x0, y0, x1, y1 = boite_depuis_points(pied, pointe, w, h)
            cx, cy, bw, bh = (x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h
            if vis:
                pt = f"{pointe[0] / w:.6f} {pointe[1] / h:.6f} 2"
            else:
                pt = "0 0 0"      # pointe cachée : le modèle doit apprendre à ne pas la voir
            f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {pied[0] / w:.6f} {pied[1] / h:.6f} 2 {pt}\n")


def lire_labels(chemin, w, h):
    out = []
    if not os.path.exists(chemin):
        return None
    for l in open(chemin):
        v = l.split()
        if len(v) < 11:
            continue
        pied = (float(v[5]) * w, float(v[6]) * h)
        vis = float(v[10]) > 0
        pointe = (float(v[8]) * w, float(v[9]) * h) if vis else pied
        out.append((pied, pointe, vis))
    return out


def annoter(dossier):
    brut = os.path.join(dossier, "brut")
    labs = os.path.join(dossier, "labels_brut")
    os.makedirs(labs, exist_ok=True)
    images = sorted(glob.glob(os.path.join(brut, "*.jpg")) + glob.glob(os.path.join(brut, "*.png")))
    if not images:
        sys.exit(f"Aucune image dans {brut} : lance d'abord 'collecter'")
    lab_de = lambda p: os.path.join(labs, os.path.splitext(os.path.basename(p))[0] + ".txt")
    i = next((k for k, p in enumerate(images) if not os.path.exists(lab_de(p))), 0)
    etat = {"asperges": [], "pied": None, "souris": (0, 0)}
    fen = "Annotation : clic PIED puis clic POINTE"
    cv2.namedWindow(fen, cv2.WINDOW_NORMAL)

    def souris(ev, x, y, *_):
        etat["souris"] = (x, y)
        if ev == cv2.EVENT_LBUTTONDOWN:
            if etat["pied"] is None:
                etat["pied"] = (float(x), float(y))
            else:
                etat["asperges"].append((etat["pied"], (float(x), float(y)), True))
                etat["pied"] = None
    cv2.setMouseCallback(fen, souris)

    def charger(k):
        img = cv2.imread(images[k])
        a = lire_labels(lab_de(images[k]), img.shape[1], img.shape[0])
        etat["asperges"] = a or []
        etat["pied"] = None
        return img

    img = charger(i)
    aide = ("clic: pied puis pointe | i: pointe cachee (derniere) | u: annuler | "
            "n/ESPACE: enregistrer+suivante | p: precedente | x: image sans asperge -> n | q: quitter")
    print(aide)
    while True:
        aff = img.copy()
        h, w = img.shape[:2]
        for pied, pointe, vis in etat["asperges"]:
            x0, y0, x1, y1 = boite_depuis_points(pied, pointe, w, h)
            cv2.rectangle(aff, (int(x0), int(y0)), (int(x1), int(y1)), (200, 200, 200), 1)
            cv2.line(aff, tuple(map(int, pied)), tuple(map(int, pointe)), (0, 255, 0), 1)
            cv2.circle(aff, tuple(map(int, pied)), 6, (255, 255, 0), 2)
            if vis:
                cv2.circle(aff, tuple(map(int, pointe)), 6, (0, 0, 255), 2)
            else:
                cv2.putText(aff, "pointe cachee", tuple(map(int, pointe)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 165, 255), 2)
        if etat["pied"] is not None:
            cv2.circle(aff, tuple(map(int, etat["pied"])), 6, (255, 255, 0), 2)
            cv2.line(aff, tuple(map(int, etat["pied"])), etat["souris"], (0, 255, 255), 1)
        fait = sum(os.path.exists(lab_de(p)) for p in images)
        cv2.putText(aff, f"{i + 1}/{len(images)}  annotees: {fait}  asperges ici: {len(etat['asperges'])}"
                         f"  {'-> clique la POINTE' if etat['pied'] else '-> clique le PIED'}",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(aff, aide, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.imshow(fen, aff)
        k = cv2.waitKey(20) & 0xFF
        if k in (ord("n"), ord(" ")):
            ecrire_labels(lab_de(images[i]), etat["asperges"], w, h)
            if i + 1 < len(images):
                i += 1
                img = charger(i)
            else:
                print("Dernière image annotée.")
        elif k == ord("p") and i > 0:
            i -= 1
            img = charger(i)
        elif k == ord("u"):
            if etat["pied"] is not None:
                etat["pied"] = None
            elif etat["asperges"]:
                etat["asperges"].pop()
        elif k == ord("i") and etat["asperges"]:
            pd, pt, vis = etat["asperges"][-1]
            etat["asperges"][-1] = (pd, pt, not vis)
        elif k == ord("x"):
            etat["asperges"], etat["pied"] = [], None
        elif k == ord("q"):
            break
    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# 3. Entraînement
# ---------------------------------------------------------------------------
def preparer(dossier, part_val=0.2, graine=0):
    brut, labs = os.path.join(dossier, "brut"), os.path.join(dossier, "labels_brut")
    sortie = os.path.join(dossier, "yolo")
    if os.path.exists(sortie):
        shutil.rmtree(sortie)
    paires = []
    for lab in sorted(glob.glob(os.path.join(labs, "*.txt"))):
        base = os.path.splitext(os.path.basename(lab))[0]
        img = next((p for p in (os.path.join(brut, base + e) for e in (".jpg", ".png")) if os.path.exists(p)), None)
        if img:
            paires.append((img, lab))
    if len(paires) < 10:
        sys.exit(f"Seulement {len(paires)} images annotées : il en faut au moins 10 (conseil : 300+)")
    random.Random(graine).shuffle(paires)
    n_val = max(2, int(len(paires) * part_val))
    for k, (img, lab) in enumerate(paires):
        part = "val" if k < n_val else "train"
        for sous, src in (("images", img), ("labels", lab)):
            d = os.path.join(sortie, sous, part)
            os.makedirs(d, exist_ok=True)
            shutil.copy2(src, d)
    yaml = os.path.join(sortie, "data.yaml")
    with open(yaml, "w") as f:
        f.write(f"path: {sortie}\ntrain: images/train\nval: images/val\n"
                "kpt_shape: [2, 3]\nflip_idx: [0, 1]\nnames:\n  0: asperge\n")
    n_asp = sum(len(open(l).read().splitlines()) for _, l in paires)
    n_vides = sum(os.path.getsize(l) == 0 for _, l in paires)
    print(f"Jeu de données : {len(paires)} images ({n_val} validation), {n_asp} asperges, "
          f"{n_vides} images sans asperge")
    return yaml


def entrainer(dossier, epochs, imgsz, base, batch, sortie=MODELE_DEFAUT, graphiques=True, workers=4):
    from ultralytics import YOLO
    import torch
    device = "mps" if torch.backends.mps.is_available() else ("0" if torch.cuda.is_available() else "cpu")
    yaml = preparer(dossier)
    model = YOLO(base)
    model.train(data=yaml, epochs=epochs, imgsz=imgsz, batch=batch, device=device,
                project=os.path.abspath(os.path.join(dossier, "runs")), name="pose", exist_ok=True,
                patience=30, degrees=10, hsv_v=0.5, verbose=False, plots=graphiques,
                workers=workers)
    best = str(model.trainer.best)
    os.makedirs(os.path.dirname(sortie), exist_ok=True)
    shutil.copy2(best, sortie)
    print(f"\nModèle enregistré : {sortie}")
    evaluer_points(dossier, sortie, imgsz)


def evaluer_points(dossier, chemin, imgsz=640):
    """Erreur en pixels du pied et de la pointe sur les images de validation."""
    det = DetecteurYolo(chemin, imgsz)
    err_pied, err_pointe, manques, faux = [], [], 0, 0
    for p in sorted(glob.glob(os.path.join(dossier, "yolo", "images", "val", "*"))):
        img = cv2.imread(p)
        h, w = img.shape[:2]
        lab = os.path.join(dossier, "yolo", "labels", "val", os.path.splitext(os.path.basename(p))[0] + ".txt")
        vrais = lire_labels(lab, w, h) or []
        dets = [d for d in det.predire(img) if d.conf > 0.4]
        faux += max(0, len(dets) - len(vrais))
        for pied, pointe, vis in vrais:
            if not dets:
                manques += 1
                continue
            d = min(dets, key=lambda d: np.linalg.norm(d.pied - pied))
            err_pied.append(np.linalg.norm(d.pied - pied))
            if vis:
                err_pointe.append(np.linalg.norm(d.pointe - pointe))
    if err_pied:
        print(f"Validation : erreur pied médiane {np.median(err_pied):.1f} px, "
              f"pointe médiane {np.median(err_pointe):.1f} px (90 % < {np.percentile(err_pointe, 90):.1f} px), "
              f"asperges manquées {manques}, détections en trop {faux}")


# ---------------------------------------------------------------------------
# 4. Test visuel
# ---------------------------------------------------------------------------
def dessiner_detections(img, dets):
    for d in dets:
        x0, y0, x1, y1 = map(int, d.boite)
        cv2.rectangle(img, (x0, y0), (x1, y1), (200, 200, 200), 1)
        cv2.line(img, tuple(map(int, d.pied)), tuple(map(int, d.pointe)), (0, 255, 0), 1)
        cv2.circle(img, tuple(map(int, d.pied)), 6, (255, 255, 0), 2)
        cv2.circle(img, tuple(map(int, d.pointe)), 6, (0, 0, 255), 2)
        cv2.putText(img, f"{d.conf:.2f} pied {d.conf_pied:.2f} pointe {d.conf_pointe:.2f}", (x0, y0 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def tester(chemin, source=None):
    import asperge_hauteur as ah
    det = DetecteurYolo(chemin)
    if source:
        for p in sorted(glob.glob(source)):
            img = cv2.imread(p)
            dessiner_detections(img, det.predire(img))
            cv2.imshow("YOLO", img)
            if (cv2.waitKey(0) & 0xFF) == ord("q"):
                break
        return
    cfg = ah.charger_config()
    cap = ah.ouvrir_camera(cfg["camera_index"], cfg["largeur_image"], cfg["hauteur_image"])
    while True:
        ok, img = cap.read()
        if not ok:
            break
        t0 = time.time()
        dets = det.predire(img)
        dessiner_detections(img, dets)
        ah.texte(img, f"{len(dets)} asperge(s)  {1000 * (time.time() - t0):.0f} ms  q = quitter", 30)
        cv2.imshow("YOLO", img)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Données synthétiques (pour vérifier la chaîne sans caméra, PAS pour le robot)
# ---------------------------------------------------------------------------
def synthetique(dossier, n, graine=0):
    import asperge_hauteur as ah
    import test_synthetique as ts
    rng = np.random.default_rng(graine)
    brut, labs = os.path.join(dossier, "brut"), os.path.join(dossier, "labels_brut")
    os.makedirs(brut, exist_ok=True)
    os.makedirs(labs, exist_ok=True)
    cfg = dict(ah.CONFIG_DEFAUT)
    cfg["offset_tige_mm"] = [-22.0, 0.0]
    H = cfg["H_objectif_socle_mm"]
    couleurs = [(60, 160, 90), (150, 60, 140), (40, 140, 230), (200, 120, 40), (90, 200, 200)]
    for k in range(n):
        socle = rng.choice(["noir", "blanc"])
        h = float(rng.uniform(55, 105)) if rng.random() > 0.08 else None
        sc = ts.base(h=h, socle=socle, fond=socle, mode=socle,
                     couleur=couleurs[rng.integers(len(couleurs))],
                     doigt=bool(rng.random() < 0.15), regle=bool(rng.random() < 0.15))
        Tx, Ty = float(rng.uniform(32, 55)), float(rng.uniform(-30, 30))
        img = ts.rendre(cfg, sc, Tx, Ty, rng)
        nom = f"synth_{k:04d}"
        cv2.imwrite(os.path.join(brut, nom + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        asp = []
        if h:
            proj = lambda Z: ts.C + ts.F * np.array([0 - Tx, 0 - Ty]) / Z
            pied, pointe = proj(H), proj(H - h)
            # pointe visible seulement si elle dépasse du disque du haut de la tige
            vis = Tx * 15 > 5 * (H - h) * 0.9
            w_, h_ = img.shape[1], img.shape[0]
            if 0 <= pointe[0] < w_ and 0 <= pointe[1] < h_:
                asp.append((tuple(pied), tuple(pointe), vis))
        ecrire_labels(os.path.join(labs, nom + ".txt"), asp, img.shape[1], img.shape[0])
    print(f"{n} images synthétiques dans {brut}")


def main():
    ap = argparse.ArgumentParser(description="YOLO-pose pied/pointe d'asperge")
    ap.add_argument("action", choices=["collecter", "annoter", "entrainer", "evaluer", "tester", "synthetique"])
    ap.add_argument("--dossier", default=DATASET)
    ap.add_argument("--modele", default=MODELE_DEFAUT)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--base", default="yolo11n-pose.pt", help="modèle de départ (téléchargé)")
    ap.add_argument("--sans-graphiques", action="store_true", help="pas de graphiques (cluster sans internet)")
    ap.add_argument("--workers", type=int, default=4, help="processus de chargement des images")
    ap.add_argument("--images", help="tester sur des fichiers (ex. 'dataset/brut/*.jpg')")
    ap.add_argument("-n", type=int, default=300)
    a = ap.parse_args()
    if a.action == "collecter":
        collecter(a.dossier)
    elif a.action == "annoter":
        annoter(a.dossier)
    elif a.action == "entrainer":
        entrainer(a.dossier, a.epochs, a.imgsz, a.base, a.batch, a.modele, not a.sans_graphiques, a.workers)
    elif a.action == "evaluer":
        evaluer_points(a.dossier, a.modele, a.imgsz)
    elif a.action == "tester":
        tester(a.modele, a.images)
    elif a.action == "synthetique":
        synthetique(a.dossier, a.n)


if __name__ == "__main__":
    main()
