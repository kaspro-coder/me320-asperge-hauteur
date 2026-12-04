#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Test d'un modèle d'IA de profondeur monoculaire (Depth Anything V2 Metric) sur le
montage asperge, pour le comparer à la méthode par parallaxe.

Le modèle estime une profondeur en mètres pour chaque pixel, à partir d'UNE image.
Pour lui donner sa meilleure chance, on corrige son échelle avec le marqueur ArUco
(dont la vraie profondeur H est connue) :

    Z_pointe = Z_modele(pointe) * H / Z_modele(marqueur)
    hauteur  = H - Z_pointe

Installation (une fois, ~1 Go) :
    ~/webcam-test/bin/python -m pip install torch transformers pillow

Usage :
    ~/webcam-test/bin/python test_profondeur_ia.py                 # webcam, ESPACE = analyser
    ~/webcam-test/bin/python test_profondeur_ia.py --image photo_123456.png
    ~/webcam-test/bin/python test_profondeur_ia.py --modele base   # small (défaut) / base / large

Dans la fenêtre résultat : clic gauche = choisir la pointe à la main (si la détection
automatique se trompe), clic droit = choisir le point "socle" à la main.
"""
import argparse
import sys
import time

import cv2
import numpy as np

import asperge_hauteur as ah

MODELES = {
    "small": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
    "base": "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf",
    "large": "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf",
}


class ModeleProfondeur:
    def __init__(self, nom):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.torch = torch
        if torch.backends.mps.is_available():
            self.device = "mps"            # GPU du Mac (Apple Silicon)
        elif torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"
        print(f"[IA] chargement de {MODELES[nom]} sur {self.device} (1er lancement : téléchargement)…")
        self.proc = AutoImageProcessor.from_pretrained(MODELES[nom])
        self.model = AutoModelForDepthEstimation.from_pretrained(MODELES[nom]).to(self.device).eval()

    def profondeur_mm(self, img_bgr):
        from PIL import Image
        rgb = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        entree = self.proc(images=rgb, return_tensors="pt").to(self.device)
        t0 = time.time()
        with self.torch.no_grad():
            sortie = self.model(**entree)
        pred = self.torch.nn.functional.interpolate(
            sortie.predicted_depth.unsqueeze(1), size=img_bgr.shape[:2],
            mode="bicubic", align_corners=False).squeeze().float().cpu().numpy()
        print(f"[IA] inférence {time.time() - t0:.2f} s")
        return pred * 1000.0               # mètres -> mm


def valeur(D, pt, r=3):
    x, y = int(round(pt[0])), int(round(pt[1]))
    h, w = D.shape
    return float(np.median(D[max(0, y - r):min(h, y + r + 1), max(0, x - r):min(w, x + r + 1)]))


def analyser(img, D, cfg, mes, pointe_main=None, socle_main=None):
    """Retourne (texte, points) : hauteur estimée par l'IA."""
    H = cfg["H_objectif_socle_mm"]
    mes.c = np.array([img.shape[1] / 2.0, img.shape[0] / 2.0])
    mes.traiter(img, time.time())
    lignes, pts = [], {}
    actif = None
    if mes.diags:
        actif = min(mes.diags, key=lambda i: np.linalg.norm(mes.diags[i]["coins"].mean(0) - mes.c))
    dg = mes.diags.get(actif, {})
    # point "socle" : centre du marqueur (profondeur connue = H)
    if socle_main is not None:
        socle = np.array(socle_main, float)
        lignes.append("socle : choisi a la main")
    elif dg:
        socle = dg["coins"].mean(0)
        lignes.append(f"socle : centre du marqueur id {actif}")
    else:
        return ["Aucun marqueur : clic droit sur le socle, clic gauche sur la pointe"], pts
    pts["socle"] = socle
    # pointe : détection automatique (même si l'image est rejetée) ou clic
    if pointe_main is not None:
        pointe = np.array(pointe_main, float)
        lignes.append("pointe : choisie a la main")
    elif "pointe" in dg:
        pointe = dg["pointe"]
        lignes.append("pointe : detection auto" + ("" if "h_image" in dg else " (douteuse)"))
    else:
        lignes.append("Pointe non trouvee : clic gauche sur la pointe")
        return lignes, pts
    pts["pointe"] = pointe
    z_socle, z_pointe = valeur(D, socle), valeur(D, pointe)
    echelle = H / z_socle
    zp = z_pointe * echelle
    h_brut = z_socle - z_pointe
    h_ia = H - zp
    lignes += [
        f"IA brute : socle {z_socle:.0f} mm, pointe {z_pointe:.0f} mm -> hauteur brute {h_brut:.1f} mm",
        f"IA recalee sur H = {H:.0f} mm (x{echelle:.2f}) : Z pointe {zp:.1f} mm",
        f"HAUTEUR IA = {h_ia:.1f} mm",
    ]
    if "h_image" in dg and pointe_main is None:
        lignes.append(f"(alignement pied-pointe, meme image : {dg['h_image']:.1f} mm)")
    return lignes, pts


def afficher(img, D, lignes, pts):
    Dn = D.copy()
    lo, hi = np.percentile(Dn, [2, 98])
    carte = cv2.applyColorMap(np.clip((hi - Dn) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8),
                              cv2.COLORMAP_TURBO)
    gauche = img.copy()
    for nom, p in pts.items():
        coul = (0, 0, 255) if nom == "pointe" else (255, 255, 0)
        for im in (gauche, carte):
            cv2.circle(im, tuple(np.int32(p)), 8, coul, 2)
            cv2.putText(im, nom, tuple(np.int32(p + [10, -10])), cv2.FONT_HERSHEY_SIMPLEX, 0.6, coul, 2)
    y = 30
    for l in lignes:
        ah.texte(gauche, l, y, (0, 255, 255) if l.startswith("HAUTEUR") else (255, 255, 255),
                 0.9 if l.startswith("HAUTEUR") else 0.6)
        y += 32
    ah.texte(carte, "profondeur IA (rouge = proche, bleu = loin)", 30)
    return np.hstack([gauche, carte])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="analyser une photo au lieu de la webcam")
    ap.add_argument("--modele", default="small", choices=list(MODELES))
    ap.add_argument("--sans-fenetre", action="store_true", help="afficher seulement le texte")
    args = ap.parse_args()
    cfg = ah.charger_config()
    mes = ah.Mesureur(cfg)
    ia = ModeleProfondeur(args.modele)

    def traiter_image(img):
        D = ia.profondeur_mm(img)
        clic = {"pointe": None, "socle": None}
        lignes, pts = analyser(img, D, cfg, mes)
        print("\n".join(lignes))
        if args.sans_fenetre:
            return lignes
        fen = "IA profondeur : clic G = pointe, clic D = socle, touche = continuer"

        def souris(ev, x, y, *_):
            if ev in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN) and x < img.shape[1]:
                clic["pointe" if ev == cv2.EVENT_LBUTTONDOWN else "socle"] = (x, y)
                l2, p2 = analyser(img, D, cfg, mes, clic["pointe"], clic["socle"])
                print("\n".join(l2))
                cv2.imshow(fen, afficher(img, D, l2, p2))
        cv2.namedWindow(fen, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(fen, souris)
        cv2.imshow(fen, afficher(img, D, lignes, pts))
        cv2.waitKey(0)
        cv2.destroyWindow(fen)
        return lignes

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            sys.exit(f"Image illisible : {args.image}")
        traiter_image(img)
        return
    cap = ah.ouvrir_camera(cfg["camera_index"], cfg["largeur_image"], cfg["hauteur_image"])
    if cap is None:
        sys.exit("Caméra introuvable (lance asperge_hauteur.py --choisir-camera)")
    print("ESPACE = analyser l'image avec l'IA, q = quitter")
    while True:
        ok, img = cap.read()
        if not ok:
            break
        aff = img.copy()
        ah.texte(aff, "ESPACE = analyser avec l'IA (ne bouge pas)   q = quitter", 30)
        cv2.imshow("Webcam", aff)
        t = cv2.waitKey(1) & 0xFF
        if t == ord("q"):
            break
        if t == ord(" "):
            traiter_image(img)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
