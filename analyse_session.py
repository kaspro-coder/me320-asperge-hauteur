#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analyse HORS LIGNE d'une session enregistrée par session_robot.py.

1. Rejoue la vidéo image par image avec les vrais horodatages : mêmes passages,
   mêmes arrêts, même calcul que sur le robot.
2. Associe chaque mesure à la vraie hauteur (plan_session.csv + touches pendant la session).
3. RECALIBRE par moindres carrés, sur les asperges de hauteur connue :
        h_vraie = H * (1 - 1/k) + e/k + correction
   -> H effectif et biais de pointe (au lieu de la règle).
4. Donne une précision HONNÊTE par validation croisée (chaque asperge est prédite
   par une calibration faite SANS elle) et vérifie la décision > 80 mm.
5. Écrit config_calibree.json, à copier dans config_asperge.json pour le robot.

    ./.venv-ia/bin/python analyse_session.py                      # dernière session
    ./.venv-ia/bin/python analyse_session.py sessions/20261208_101500
    ./.venv-ia/bin/python analyse_session.py --calib calibration_camera.npz   # avec calibration faite après
    ./.venv-ia/bin/python analyse_session.py --regle rms_max_px=4 seuil_v_min=60
"""
import argparse
import csv
import glob
import json
import math
import os
import sys

import cv2
import numpy as np

import asperge_hauteur as ah
import session_robot as sr


def lire_csv(chemin):
    return list(csv.DictReader(open(chemin))) if os.path.exists(chemin) else []


def rejouer(dossier, cfg, K, D, images=True):
    temps = [float(l["t"]) for l in lire_csv(os.path.join(dossier, "temps.csv"))]
    ev = lire_csv(os.path.join(dossier, "evenements.csv"))
    plan = sr.lire_plan(os.path.join(dossier, "plan_session.csv"))
    choix = [(float(e["t"]), int(e["valeur"])) for e in ev if e["type"] == "asperge"]
    rates = [float(e["t"]) for e in ev if e["type"] == "rate"]
    cycles = [float(e["t"]) for e in ev if e["type"] == "nouveau_cycle"]
    sortie = os.path.join(dossier, "analyse")
    os.makedirs(sortie, exist_ok=True)

    def numero_a(t):
        n = None
        for tc, v in choix:
            if tc <= t:
                n = v
        return n

    mes = ah.Mesureur(cfg, K, D)
    video = cv2.VideoCapture(os.path.join(dossier, "video.avi"))
    resultats, serie = [], {}
    i_cycle = 0
    for idx, t in enumerate(temps):
        ok, img = video.read()
        if not ok:
            print(f"  vidéo terminée à l'image {idx} (temps.csv : {len(temps)})")
            break
        while i_cycle < len(cycles) and cycles[i_cycle] <= t:
            mes.passages.clear()
            i_cycle += 1
        actif, infos = mes.traiter(img, t)
        for i, p in mes.passages.items():
            if not hasattr(p, "num_serie"):            # nouveau passage
                serie[i] = serie.get(i, 0) + 1
                p.num_serie, p.t_debut = serie[i], t
        p = mes.passages.get(actif) if actif is not None else None
        if p is None:
            continue
        if mes.est_arrete(p, t):
            if not p.evalue_a_cet_arret:
                p.evalue_a_cet_arret = True
                r, etat, txt = mes.evaluer(p)
                v = sr.verite(plan, p.id, numero_a(t))
                rate = any(p.t_debut <= tr <= t + 2.0 for tr in rates)
                resultats.append({
                    "t": t, "image": idx, "id": p.id, "passage": f"{p.id}-{p.num_serie}",
                    "numero": v["numero"] if v else None, "vraie": v["hauteur_mm"] if v else None,
                    "r": r, "etat": etat, "rate": rate,
                })
                if images:
                    aff = img.copy()
                    ah.dessiner(aff, mes, actif, infos)
                    ah.texte(aff, f"t={t - temps[0]:.1f}s id {p.id} vraie {v['hauteur_mm'] if v else '?'} : "
                                  f"{txt}" + (f" h={r['h']:.2f}" if r['h'] else ""), 30)
                    cv2.imwrite(os.path.join(sortie, f"arret_{len(resultats):03d}_id{p.id}.jpg"), aff,
                                [cv2.IMWRITE_JPEG_QUALITY, 85])
        else:
            p.evalue_a_cet_arret = False
        if idx % 300 == 0:
            print(f"  {idx}/{len(temps)} images, {len(resultats)} arrêts")
    # un passage peut avoir plusieurs arrêts : on garde celui qui a le plus d'images
    meilleurs = {}
    for r in resultats:
        k = r["passage"]
        if k not in meilleurs or r["r"]["N"] >= meilleurs[k]["r"]["N"]:
            meilleurs[k] = r
    return sorted(meilleurs.values(), key=lambda r: r["t"]), cycles


def ajuster(X, Y, poids=None):
    """Moindres carrés y = H*x + c (x = 1 - 1/k)."""
    A = np.column_stack([X, np.ones_like(X)])
    if len(set(np.round(Y, 2))) < 2:          # une seule hauteur : on ne fixe que le biais
        return None, float(np.mean(Y - X * ah.CONFIG_DEFAUT["H_objectif_socle_mm"]))
    sol, *_ = np.linalg.lstsq(A, Y, rcond=None)
    return float(sol[0]), float(sol[1])


def calibrer(utiles, cfg):
    e = cfg["marqueur_au_dessus_socle_mm"]
    k = np.array([u["r"]["k"] for u in utiles])
    X = 1 - 1 / k
    Y = np.array([u["vraie"] for u in utiles]) - e / k
    garde = np.ones(len(utiles), bool)
    for _ in range(3):                         # rejet des mesures aberrantes
        H, c = ajuster(X[garde], Y[garde])
        if H is None:
            H = cfg["H_objectif_socle_mm"]
        res = Y - (H * X + c)
        s = 1.4826 * np.median(np.abs(res[garde])) + 1e-6
        nouv = np.abs(res) < max(4 * s, 0.6)
        if nouv.sum() < 3 or (nouv == garde).all():
            break
        garde = nouv
    H, c = ajuster(X[garde], Y[garde])
    if H is None:
        H = cfg["H_objectif_socle_mm"]
    # validation croisée : on laisse de côté TOUTES les mesures de la même asperge
    pred = np.full(len(utiles), np.nan)
    for i, u in enumerate(utiles):
        autres = garde & np.array([w["numero"] != u["numero"] for w in utiles])
        if autres.sum() >= 2 and len(set(Y[autres].round(2))) >= 2:
            Hi, ci = ajuster(X[autres], Y[autres])
            pred[i] = Hi * X[i] + ci + e / k[i]
    return H, c - 0.0, garde, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session", nargs="?", help="dossier de session (défaut : la plus récente)")
    ap.add_argument("--calib", help="calibration caméra à utiliser (peut être faite après la session)")
    ap.add_argument("--regle", nargs="*", default=[], help="paramètres à changer, ex. rms_max_px=4")
    ap.add_argument("--sans-images", action="store_true")
    a = ap.parse_args()
    dossier = a.session or sorted(d for d in glob.glob(os.path.join(sr.SESSIONS, "2*")) if os.path.isdir(d))[-1]
    print(f"Session : {dossier}")
    cfg = dict(ah.CONFIG_DEFAUT)
    cfg.update(json.load(open(os.path.join(dossier, "config.json"))))
    for reg in a.regle:
        cle, val = reg.split("=")
        cfg[cle] = type(cfg.get(cle, 0.0))(json.loads(val))
    cfg["correction_hauteur_mm"] = 0.0          # on mesure le biais brut
    calib = a.calib or os.path.join(dossier, "calibration_camera.npz")
    K = D = None
    if os.path.exists(calib):
        d = np.load(calib)
        K, D = d["K"], d["D"]
        print(f"Calibration caméra : {calib}")
    res, _ = rejouer(dossier, cfg, K, D, images=not a.sans_images)

    print(f"\n{len(res)} passages mesurés")
    print(f"{'n':>3} {'t(s)':>6} {'id':>3} {'asp':>3} {'vraie':>6} {'h brute':>8} {'N':>4} {'rms':>5}  etat / raison")
    t0 = res[0]["t"] if res else 0
    for j, u in enumerate(res):
        r = u["r"]
        print(f"{j + 1:3d} {u['t'] - t0:6.1f} {u['id']:3d} {str(u['numero'] or '?'):>3} {str(u['vraie'] or '?'):>6} "
              f"{(f'{r[chr(104)]:.2f}' if r['h'] is not None else '—'):>8} {r['N']:4d} "
              f"{(r['rms'] or 0):5.2f}  {u['etat']} {'(RATE) ' if u['rate'] else ''}{r['raison']}")

    utiles = [u for u in res if u["r"]["valide"] and u["vraie"] is not None and not u["rate"]]
    if len(utiles) < 3:
        print("\nPas assez de mesures valides avec hauteur connue pour recalibrer (il en faut >= 3).")
        print("Regarde les images dans", os.path.join(dossier, "analyse"), "et les raisons ci-dessus.")
        return
    H, c, garde, pred = calibrer(utiles, cfg)
    print(f"\nRECALIBRATION sur {int(garde.sum())}/{len(utiles)} mesures : H effectif = {H:.2f} mm "
          f"(saisi : {cfg['H_objectif_socle_mm']}), correction de pointe = {c:+.2f} mm")
    e = cfg["marqueur_au_dessus_socle_mm"]
    cfg_c = dict(cfg)
    cfg_c["H_objectif_socle_mm"] = round(H, 3)
    cfg_c["correction_hauteur_mm"] = round(c, 3)
    err_cv = []
    lignes = []
    for i, u in enumerate(utiles):
        k = u["r"]["k"]
        h_cal = H * (1 - 1 / k) + e / k + c
        ecart = h_cal - u["vraie"]
        cv = pred[i] - u["vraie"] if not np.isnan(pred[i]) else None
        if cv is not None:
            err_cv.append(cv)
        lignes.append((u, h_cal, ecart, cv))
    err_cv = np.array(err_cv)
    print("\nPar hauteur réelle (après recalibration ; 'validation' = prédite sans cette asperge) :")
    print(f"{'vraie':>6} {'n':>3} {'moyenne':>8} {'biais':>7} {'ecart-type':>10} {'pire valid.':>11}")
    for v in sorted({u["vraie"] for u in utiles}):
        g = [(h, cv) for (u, h, _, cv) in lignes if u["vraie"] == v]
        hs = np.array([h for h, _ in g])
        cvs = [abs(cv) for _, cv in g if cv is not None]
        print(f"{v:6.1f} {len(hs):3d} {hs.mean():8.2f} {hs.mean() - v:+7.2f} "
              f"{(hs.std(ddof=1) if len(hs) > 1 else 0):10.2f} {(max(cvs) if cvs else float('nan')):11.2f}")
    if len(err_cv):
        rms_cv = float(np.sqrt(np.mean(err_cv ** 2)))
        print(f"\nPRÉCISION (validation croisée, {len(err_cv)} mesures) : erreur RMS {rms_cv:.2f} mm, "
              f"pire {np.max(np.abs(err_cv)):.2f} mm")
        cfg_c["erreur_systematique_mm"] = round(max(0.2, rms_cv), 2)
    # décision avec la calibration
    dangers, manques = 0, 0
    for u, h_cal, _, _ in lignes:
        r = dict(u["r"])
        r["h"] = h_cal
        r["sigma"] = math.hypot(r["sigma"] or 0, cfg_c["erreur_systematique_mm"])
        etat, _ = ah.decider(r, cfg_c)
        if etat == "OK" and u["vraie"] <= 80:
            dangers += 1
        if etat != "OK" and u["vraie"] > 80:
            manques += 1
    print(f"Décision > 80 mm avec cette calibration : {dangers} récolte(s) à tort, "
          f"{manques} asperge(s) > 80 non récoltée(s) (INCERTAIN ou erreur)")
    sortie = os.path.join(dossier, "config_calibree.json")
    json.dump(cfg_c, open(sortie, "w"), indent=2, ensure_ascii=False)
    with open(os.path.join(dossier, "analyse", "resultats.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "id", "numero", "vraie_mm", "k", "N", "rms_px", "h_brute_mm", "h_calibree_mm",
                    "erreur_mm", "erreur_validation_mm", "utilisee"])
        for (u, h, ecart, cv), g in zip(lignes, garde):
            w.writerow([f"{u['t']:.3f}", u["id"], u["numero"], u["vraie"], f"{u['r']['k']:.6f}", u["r"]["N"],
                        f"{u['r']['rms']:.3f}", f"{u['r']['h']:.3f}", f"{h:.3f}", f"{ecart:.3f}",
                        "" if cv is None else f"{cv:.3f}", int(g)])
    print(f"\nConfiguration calibrée : {sortie}")
    print(f"Pour l'utiliser sur le robot : cp {sortie} config_asperge.json")


if __name__ == "__main__":
    main()
