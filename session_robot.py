#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Session sur le VRAI dispositif (accès limité) : on ENREGISTRE TOUT.

- vidéo brute (MJPG) de toute la session + horodatage de chaque image ;
- vérité terrain : l'asperge en cours (plan_session.csv) et ses changements ;
- mesure en direct (asperge_hauteur.py) et indicateurs de montage.

Après la session, analyse_session.py retraite la vidéo et recalibre H et le biais
de pointe sur les asperges de hauteur connue (précision maximale), sans avoir
besoin du dispositif.

    ./.venv-ia/bin/python session_robot.py --verifier      # la veille ET sur place
    ./.venv-ia/bin/python session_robot.py --H 182.5       # la session

Touches : 1-9 asperge n° (plan) | n / p suivante / précédente | z passage raté
          r pause/reprise enregistrement | s photo | x nouveau cycle | q quitter
"""
import argparse
import csv
import json
import os
import queue
import shutil
import sys
import threading
import time

import cv2
import numpy as np

import asperge_hauteur as ah

DOSSIER = os.path.dirname(os.path.abspath(__file__))
SESSIONS = os.path.join(DOSSIER, "sessions")
PLAN = os.path.join(DOSSIER, "plan_session.csv")
QUALITE_JPEG = 92


def lire_plan(chemin=PLAN):
    plan = []
    if not os.path.exists(chemin):
        return plan
    for l in csv.DictReader(open(chemin)):
        if not l.get("numero", "").strip():
            continue
        plan.append({
            "numero": int(l["numero"]),
            "id_marqueur": int(l["id_marqueur"]) if l.get("id_marqueur", "").strip() else None,
            "hauteur_mm": float(l["hauteur_mm"]) if l.get("hauteur_mm", "").strip() else None,
            "couleur": l.get("couleur", ""),
            "remarque": l.get("remarque", ""),
        })
    return plan


def verite(plan, ident, numero_courant):
    """Vérité terrain : d'abord par numéro de marqueur, sinon l'asperge choisie au clavier."""
    for e in plan:
        if ident is not None and e["id_marqueur"] == ident:
            return e
    for e in plan:
        if e["numero"] == numero_courant:
            return e
    return None


# ---------------------------------------------------------------------------
# Capture et écriture dans des fils séparés : aucune image perdue pendant les calculs
# ---------------------------------------------------------------------------
class Capture(threading.Thread):
    def __init__(self, cap, file_ecriture):
        super().__init__(daemon=True)
        self.cap, self.q = cap, file_ecriture
        self.verrou = threading.Lock()
        self.dernier = None
        self.n = 0
        self.perdues = 0
        self.enregistre = True
        self.actif = True

    def run(self):
        while self.actif:
            ok, img = self.cap.read()
            t = time.time()
            if not ok:
                time.sleep(0.01)
                continue
            self.n += 1
            with self.verrou:
                self.dernier = (self.n, t, img)
            if self.enregistre:
                try:
                    self.q.put_nowait((self.n, t, img))
                except queue.Full:
                    self.perdues += 1


class Ecrivain(threading.Thread):
    def __init__(self, dossier, taille, file_ecriture):
        super().__init__(daemon=True)
        self.q = file_ecriture
        self.video = cv2.VideoWriter(os.path.join(dossier, "video.avi"), cv2.VideoWriter_fourcc(*"MJPG"),
                                     30.0, taille)
        self.video.set(cv2.VIDEOWRITER_PROP_QUALITY, QUALITE_JPEG)
        self.temps = open(os.path.join(dossier, "temps.csv"), "w", newline="")
        self.w = csv.writer(self.temps)
        self.w.writerow(["index_video", "index_capture", "t"])
        self.n = 0
        self.actif = True

    def run(self):
        while self.actif or not self.q.empty():
            try:
                i, t, img = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            self.video.write(img)
            self.w.writerow([self.n, i, f"{t:.6f}"])
            self.n += 1
            if self.n % 30 == 0:
                self.temps.flush()
        self.video.release()
        self.temps.close()


# ---------------------------------------------------------------------------
def verifier(cfg):
    """Vérification avant la session. Retourne True si tout est bon."""
    ok_global = True

    def ligne(ok, texte, bloquant=True):
        nonlocal ok_global
        print(f"  [{'OK ' if ok else ('ECHEC' if bloquant else 'ATTENTION')}] {texte}")
        if not ok and bloquant:
            ok_global = False

    print("Vérification avant session\n")
    ligne(hasattr(cv2, "aruco"), f"OpenCV {cv2.__version__} avec ArUco")
    libre = shutil.disk_usage(DOSSIER).free / 1e9
    ligne(libre > 10, f"espace disque libre : {libre:.1f} Go (30 min de vidéo ~ 7 Go)")
    plan = lire_plan()
    ligne(len(plan) > 0, f"plan_session.csv : {len(plan)} asperge(s)")
    if plan:
        sans_h = [e["numero"] for e in plan if e["hauteur_mm"] is None]
        ligne(not sans_h, "hauteurs réelles renseignées" + (f" (manquantes : {sans_h})" if sans_h else ""),
              bloquant=False)
        ids = [e["id_marqueur"] for e in plan if e["id_marqueur"] is not None]
        ligne(len(ids) == len(set(ids)), "numéros de marqueurs uniques dans le plan", bloquant=False)
        hs = sorted({e["hauteur_mm"] for e in plan if e["hauteur_mm"]})
        ligne(len(hs) >= 3, f"hauteurs différentes : {hs} (il en faut >= 3 pour bien recalibrer)", bloquant=False)
    H = cfg["H_objectif_socle_mm"]
    ligne(H > cfg["hauteur_max_mm"] + 20, f"H = {H} mm (à mesurer sur place : --H)")
    K, D, taille = ah.charger_calibration()
    ligne(K is not None, "calibration caméra (facultative, peut être faite APRES la session)", bloquant=False)
    cap = ah.ouvrir_camera(cfg["camera_index"], cfg["largeur_image"], cfg["hauteur_image"])
    ligne(cap is not None, f"caméra index {cfg['camera_index']} ouverte")
    if cap is not None:
        t0, n, img = time.time(), 0, None
        while time.time() - t0 < 3:
            ok, im = cap.read()
            if ok:
                n += 1
                img = im
        fps = n / 3
        ligne(img is not None and img.shape[1] == cfg["largeur_image"],
              f"résolution {None if img is None else (img.shape[1], img.shape[0])}")
        ligne(fps > 20, f"{fps:.0f} images/s (MJPG ; il en faut > 20)")
        # test d'écriture vidéo
        d = os.path.join(SESSIONS, "_verification")
        os.makedirs(d, exist_ok=True)
        q = queue.Queue(maxsize=100)
        e = Ecrivain(d, (img.shape[1], img.shape[0]), q)
        e.start()
        for i in range(30):
            q.put((i, time.time(), img))
        e.actif = False
        e.join()
        rc = cv2.VideoCapture(os.path.join(d, "video.avi"))
        relu = int(rc.get(cv2.CAP_PROP_FRAME_COUNT))
        rc.release()
        ligne(relu == 30, f"écriture vidéo MJPG : {relu}/30 images relues")
        shutil.rmtree(d, ignore_errors=True)
        if ah.sys.platform.startswith("linux") and img is not None:
            gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            ligne(gris.mean() > 30, f"luminosité moyenne {gris.mean():.0f}/255", bloquant=False)
        cap.release()
    print("\nRÉSULTAT :", "PRÊT" if ok_global else "À CORRIGER (voir ECHEC)")
    return ok_global


# ---------------------------------------------------------------------------
def nettete(gris, centre, r=120):
    x, y = int(centre[0]), int(centre[1])
    h, w = gris.shape
    z = gris[max(0, y - r):min(h, y + r), max(0, x - r):min(w, x + r)]
    return float(cv2.Laplacian(z, cv2.CV_64F).var()) if z.size else 0.0


def session(cfg, args):
    plan = lire_plan()
    nom = time.strftime("%Y%m%d_%H%M%S")
    dossier = os.path.join(SESSIONS, nom)
    os.makedirs(os.path.join(dossier, "photos"), exist_ok=True)
    json.dump(cfg, open(os.path.join(dossier, "config.json"), "w"), indent=2, ensure_ascii=False)
    if os.path.exists(PLAN):
        shutil.copy2(PLAN, dossier)
    if os.path.exists(ah.FICHIER_CALIB):
        shutil.copy2(ah.FICHIER_CALIB, dossier)
    ev_f = open(os.path.join(dossier, "evenements.csv"), "w", newline="")
    ev = csv.writer(ev_f)
    ev.writerow(["t", "type", "valeur"])

    def evenement(type_, valeur=""):
        ev.writerow([f"{time.time():.6f}", type_, valeur])
        ev_f.flush()

    res_f = open(os.path.join(dossier, "resultats_direct.csv"), "w", newline="")
    res = csv.writer(res_f)
    res.writerow(["t", "id", "numero_plan", "vraie_mm", "h_mm", "sigma_mm", "erreur_mm", "k", "N",
                  "etendue_px", "rms_px", "etat", "raison"])

    K, D, taille = ah.charger_calibration()
    if K is not None and taille != (cfg["largeur_image"], cfg["hauteur_image"]):
        K = D = None
    mes = ah.Mesureur(cfg, K, D)
    cap = ah.ouvrir_camera(cfg["camera_index"], cfg["largeur_image"], cfg["hauteur_image"])
    if cap is None:
        sys.exit("Caméra introuvable : vérifie le câble, puis --verifier")
    ok, img0 = cap.read()
    q = queue.Queue(maxsize=600)
    ecr = Ecrivain(dossier, (img0.shape[1], img0.shape[0]), q)
    capt = Capture(cap, q)
    ecr.start()
    capt.start()
    evenement("debut", f"H={cfg['H_objectif_socle_mm']}")
    numero = plan[0]["numero"] if plan else 1
    evenement("asperge", numero)
    t_debut = time.time()
    dernier_idx, dernier_res, t_res = 0, None, 0.0
    fen = "SESSION ROBOT - enregistrement"
    cv2.namedWindow(fen, cv2.WINDOW_NORMAL)
    print(f"Session : {dossier}")
    print(__doc__.split("Touches :")[1])
    touches, fin = [], False
    while not fin:
        with capt.verrou:
            d = capt.dernier
        if d is None or d[0] == dernier_idx:
            k = cv2.waitKey(5) & 0xFF
            if k != 255:
                touches.append(k)          # ne JAMAIS perdre une touche
            continue
        dernier_idx, t, img = d
        actif, infos = mes.traiter(img, t)
        p = mes.passages.get(actif) if actif is not None else None
        if p is not None:
            if mes.est_arrete(p, t):
                if not p.evalue_a_cet_arret:
                    p.evalue_a_cet_arret = True
                    r, etat, txt = mes.evaluer(p)
                    v = verite(plan, p.id, numero)
                    vraie = v["hauteur_mm"] if v else None
                    err = (r["h"] - vraie) if (r["h"] is not None and vraie is not None) else None
                    f = lambda x: "" if x is None else f"{x:.3f}"
                    res.writerow([f"{t:.6f}", p.id, v["numero"] if v else "", f(vraie), f(r["h"]), f(r["sigma"]),
                                  f(err), f(r["k"]), r["N"], f"{r['etendue']:.0f}", f(r["rms"]), etat, r["raison"]])
                    res_f.flush()
                    dernier_res, t_res = (p.id, r, etat, txt, vraie, err), t
                    cv2.imwrite(os.path.join(dossier, "photos", f"arret_{time.strftime('%H%M%S')}_id{p.id}.jpg"), img)
            else:
                p.evalue_a_cet_arret = False

        aff = img.copy()
        ah.dessiner(aff, mes, actif, infos)
        y = 30
        duree = time.time() - t_debut
        go = ecr.n * img.shape[0] * img.shape[1] * 3 / 1e9 / 12      # ~ taux de compression MJPG
        rec = "REC" if capt.enregistre else "PAUSE"
        cv2.circle(aff, (aff.shape[1] - 30, 30), 12, (0, 0, 255) if capt.enregistre else (128, 128, 128), -1)
        ah.texte(aff, f"{rec} {int(duree // 60):02d}:{int(duree % 60):02d}  {ecr.n} images  ~{go:.1f} Go  "
                      f"perdues {capt.perdues}  file {q.qsize()}", y, (0, 0, 255) if capt.enregistre else (200, 200, 200), 0.6)
        y += 28
        v = verite(plan, actif, numero)
        ah.texte(aff, f"ASPERGE EN COURS : n{numero}" + (f" (marqueur {actif})" if actif is not None else "") +
                 (f"  vraie hauteur {v['hauteur_mm']} mm {v['couleur']}" if v and v["hauteur_mm"] else "  (hauteur inconnue)"),
                 y, (255, 255, 0), 0.6)
        y += 28
        gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if actif is not None and actif in mes.diags:
            dg = mes.diags[actif]
            coins = dg["coins"]
            px_mm = float(np.mean([np.linalg.norm(coins[(j + 1) % 4] - coins[j]) for j in range(4)])) / cfg["taille_marqueur_mm"]
            dist = float(np.linalg.norm(dg["pied"] - mes.c)) / px_mm
            bon = 35 <= dist <= 60
            ah.texte(aff, f"MONTAGE : pied a {dist:.0f} mm de l'axe ({'OK' if bon else 'ideal 35-60 mm'})  "
                          f"marqueur {px_mm * cfg['taille_marqueur_mm']:.0f} px  nettete {nettete(gris, dg['pied']):.0f}  "
                          f"lumiere {gris.mean():.0f}", y, (0, 220, 0) if bon else (0, 165, 255), 0.6)
        else:
            ah.texte(aff, f"MONTAGE : aucun marqueur  nettete centre {nettete(gris, mes.c):.0f}  lumiere {gris.mean():.0f}",
                     y, (0, 165, 255), 0.6)
        y += 28
        if actif is not None:
            raison = infos.get(actif)
            pa = mes.passages.get(actif)
            ah.texte(aff, ("IMAGE : REJETEE - " + raison) if raison else
                     f"IMAGE : pointe suivie (h~{mes.diags[actif]['h_image']:.0f})", y,
                     (0, 165, 255) if raison else (0, 220, 0), 0.6)
            y += 28
            if pa:
                ah.texte(aff, f"PASSAGE : {len(pa.M)} images acceptees, {pa.n_rejets} rejetees - "
                              f"{'ARRET' if mes.est_arrete(pa, t) else 'en mouvement'}", y, (230, 230, 230), 0.6)
                y += 28
        if dernier_res:
            i, r, etat, txt, vraie, err = dernier_res
            if r["h"] is not None:
                e_txt = f"  ERREUR {err:+.2f} mm" if err is not None else ""
                ah.texte(aff, f"DERNIER (id {i}, il y a {t - t_res:.0f} s) : {r['h']:.2f} +/- {r['sigma']:.2f} mm"
                              f"{'  vraie ' + str(vraie) if vraie else ''}{e_txt}", y, ah.COUL[etat], 0.8)
                y += 32
            ah.texte(aff, txt, y, ah.COUL[etat], 0.7)
        cv2.imshow(fen, aff)
        k = cv2.waitKey(1) & 0xFF
        if k != 255:
            touches.append(k)
        while touches:
            k = touches.pop(0)
            if k == ord("q"):
                fin = True
            elif ord("1") <= k <= ord("9"):
                numero = k - ord("0")
                evenement("asperge", numero)
            elif k == ord("n"):
                numero += 1
                evenement("asperge", numero)
            elif k == ord("p") and numero > 1:
                numero -= 1
                evenement("asperge", numero)
            elif k == ord("z"):
                evenement("rate", actif if actif is not None else "")
                print("  passage marqué raté")
            elif k == ord("r"):
                capt.enregistre = not capt.enregistre
                evenement("enregistrement", "on" if capt.enregistre else "off")
            elif k == ord("x"):
                mes.passages.clear()
                evenement("nouveau_cycle")
            elif k == ord("s"):
                nom_p = os.path.join(dossier, "photos", f"photo_{time.strftime('%H%M%S')}.png")
                cv2.imwrite(nom_p, img)
                cv2.imwrite(nom_p.replace(".png", "_ecran.jpg"), aff)
                evenement("photo", os.path.basename(nom_p))
                print(f"  photo : {nom_p}")
    evenement("fin")
    capt.actif = False
    capt.join(timeout=2)
    ecr.actif = False
    print("Écriture des dernières images…")
    ecr.join()
    cap.release()
    cv2.destroyAllWindows()
    ev_f.close()
    res_f.close()
    print(f"\nSession enregistrée : {dossier}\n  {ecr.n} images, {capt.perdues} perdues")
    print(f"Analyse : ./.venv-ia/bin/python analyse_session.py {dossier}")


def main():
    ap = argparse.ArgumentParser(description="Session d'enregistrement sur le vrai dispositif")
    ap.add_argument("--verifier", action="store_true", help="vérification avant session")
    ap.add_argument("--H", type=float, help="H mesuré : objectif -> dessus du socle (mm)")
    ap.add_argument("--offset", type=float, nargs=2, metavar=("DX", "DY"))
    ap.add_argument("--marqueur-mm", type=float)
    ap.add_argument("--socle", choices=["noir", "blanc"])
    a = ap.parse_args()
    cfg = ah.charger_config()
    for cle, val in (("H_objectif_socle_mm", a.H), ("offset_tige_mm", a.offset and list(a.offset)),
                     ("taille_marqueur_mm", a.marqueur_mm), ("couleur_socle", a.socle)):
        if val is not None:
            cfg[cle] = val
    cfg["detecteur"] = "classique"
    if a.H or a.offset or a.marqueur_mm or a.socle:
        ah.sauver_config(cfg)
    if a.verifier:
        sys.exit(0 if verifier(cfg) else 1)
    session(cfg, a)


if __name__ == "__main__":
    main()
