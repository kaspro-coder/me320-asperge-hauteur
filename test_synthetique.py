#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests SANS caméra, sur images de synthèse en perspective exacte.

Scène : caméra verticale (f = 1000 px, 1280x720), H = 180 mm au-dessus du socle,
axe de la caméra décalé latéralement de 45 mm par rapport à la tige ; marqueur ArUco
collé sur le socle à 22 mm de la tige, côté caméra. Le chariot avance à vitesse
irrégulière (aller ou retour), puis s'arrête devant l'asperge.

Scénarios : hauteurs 77.5 / 80 / 82.5 dans les deux sens, socle noir et blanc,
marqueur seul, règle et doigt près du pied, corps de tige invisible, pied mal placé,
socle noir sur fond blanc. Le test échoue si une asperge <= 80 mm donne "OK".

    ~/webcam-test/bin/python test_synthetique.py           # tous les scénarios (~2 min)
    ~/webcam-test/bin/python test_synthetique.py rapide    # seulement 77.5 / 80 / 82.5
    ~/webcam-test/bin/python test_synthetique.py yolo      # avec le détecteur YOLO-pose
"""
import sys
import numpy as np
import cv2
import asperge_hauteur as ah

F, W, Hh = 1000.0, 1280, 720
C = np.array([W / 2, Hh / 2])
DECALAGE = 45.0                       # axe caméra <-> axe tige, mm
COUL_SOCLE = {"noir": (28, 28, 28), "blanc": (238, 238, 238)}
COUL_FOND = {"noir": (14, 14, 14), "blanc": (225, 225, 225)}
COUL_TIGE = (60, 160, 90)             # vert
_MARQ = {}


def marqueur(ident, s):
    if ident not in _MARQ:
        n = 600
        dico = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        mk = cv2.aruco.generateImageMarker(dico, ident, n)
        bord = int(n * 4 / s)
        _MARQ[ident] = (cv2.copyMakeBorder(mk, bord, bord, bord, bord, cv2.BORDER_CONSTANT, value=255), n)
    return _MARQ[ident]


def rendre(cfg, sc, Tx, Ty, rng, ident=3):
    H = cfg["H_objectif_socle_mm"]
    s = cfg["taille_marqueur_mm"]
    img = np.full((Hh, W, 3), COUL_FOND[sc["fond"]], np.uint8)
    proj = lambda X, Y, Z: C + F * np.array([X - Tx, Y - Ty]) / Z
    # tige en (ex, 0) ; marqueur en (22, 0) -> offset_tige = [-22, 0]
    ox, oy = cfg["offset_tige_mm"]
    Xm, Ym = -ox, -oy
    a = proj(-18, -18, H)
    b = proj(Xm + 14, 18, H)
    cv2.rectangle(img, tuple(np.int32(a)), tuple(np.int32(b)), COUL_SOCLE[sc["socle"]], -1)
    if sc.get("regle"):                # règle posée sur le socle, à côté de la tige
        for X0 in np.arange(-40, -4, 1.0):
            p0, p1 = proj(X0, 6.5, H), proj(X0 + 1, 13, H)
            v = 250 if int(X0) % 5 else 60   # graduations
            cv2.rectangle(img, tuple(np.int32(p0)), tuple(np.int32(p1)), (v, v, v), -1)
    mk, n = marqueur(ident, s)
    echelle = F / H * s / n
    ctr = proj(Xm, Ym, H)
    half = mk.shape[0] / 2
    Maff = np.array([[echelle, 0, ctr[0] - echelle * half], [0, echelle, ctr[1] - echelle * half]])
    warped = cv2.warpAffine(cv2.cvtColor(mk, cv2.COLOR_GRAY2BGR), Maff, (W, Hh), flags=cv2.INTER_AREA)
    msk = cv2.warpAffine(np.full(mk.shape, 255, np.uint8), Maff, (W, Hh))
    img[msk > 128] = warped[msk > 128]
    h_t = sc.get("h")
    if h_t:
        ex = sc.get("erreur_pied", 0.0)
        for zh in np.linspace(0, h_t, 600):
            r = 5.0 if zh < h_t - 15 else max(0.25, 5.0 * (h_t - zh) / 15)
            Z = H - zh
            p = proj(ex, sc.get("erreur_pied_y", 0.0), Z)
            coul = tuple(int(v) for v in sc.get("couleur", COUL_TIGE))
            if sc.get("corps_invisible") and zh < h_t - 12:
                coul = COUL_SOCLE[sc["socle"]] if zh < 3 else COUL_FOND[sc["fond"]]
            cv2.circle(img, tuple(np.int32(p * 16)), max(1, int(F * r / Z * 16)), coul, -1, cv2.LINE_AA, shift=4)
    if sc.get("doigt"):                # doigt (Ø16 mm) tendu à 70 mm au-dessus du socle, près de la tige
        for X0 in np.linspace(-60, -8, 80):
            Z = H - 70
            p = proj(X0, 14, Z)
            cv2.circle(img, tuple(np.int32(p * 16)), int(F * 8 / Z * 16), (140, 165, 215), -1, cv2.LINE_AA, shift=4)
    img = cv2.GaussianBlur(img, (3, 3), 0.8)
    return np.clip(img.astype(float) + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)


def un_passage(sc, rng):
    cfg = dict(ah.CONFIG_DEFAUT)
    cfg["offset_tige_mm"] = [-22.0, 0.0]
    cfg["couleur_socle"] = sc["mode"]
    cfg.update(CFG_EN_PLUS)
    mes = ah.Mesureur(cfg)
    sens = sc.get("sens", +1)
    ys = list(-sens * 30 * (1 - np.linspace(0, 1, 45) ** 1.7)) + [0.0] * 25   # vitesse irrégulière, arrêt
    t, res = 0.0, None
    for Ty in ys:
        img = rendre(cfg, sc, DECALAGE, Ty + rng.normal(0, 0.05), rng)
        actif, infos = mes.traiter(img, t)
        p = mes.passages.get(actif)
        if p and mes.est_arrete(p, t) and not p.evalue_a_cet_arret:
            p.evalue_a_cet_arret = True
            res = mes.evaluer(p) + (p,)
        t += 1 / 30 + rng.uniform(0, 0.01)
    return res


CFG_EN_PLUS = {}     # ex. {"detecteur": "yolo"} via l'argument "yolo"


def base(**kw):
    sc = {"socle": "noir", "fond": "noir", "mode": "noir", "sens": +1}
    sc.update(kw)
    return sc


SCENARIOS = [
    ("77.5 aller, socle noir", base(h=77.5), "COURT"),
    ("80.0 aller, socle noir", base(h=80.0), "COURT|INC"),
    ("82.5 aller, socle noir", base(h=82.5), "OK"),
    ("77.5 retour, socle noir", base(h=77.5, sens=-1), "COURT"),
    ("80.0 retour, socle noir", base(h=80.0, sens=-1), "COURT|INC"),
    ("82.5 retour, socle noir", base(h=82.5, sens=-1), "OK"),
    ("77.5 aller, socle blanc", base(h=77.5, socle="blanc", fond="blanc", mode="blanc"), "COURT"),
    ("80.0 retour, socle blanc", base(h=80.0, socle="blanc", fond="blanc", mode="blanc", sens=-1), "COURT|INC"),
    ("82.5 aller, socle blanc", base(h=82.5, socle="blanc", fond="blanc", mode="blanc"), "OK"),
]
SCENARIOS_PIEGES = [
    ("marqueur seul (pas de tige)", base(), "INC"),
    ("marqueur seul, socle blanc", base(socle="blanc", fond="blanc", mode="blanc"), "INC"),
    ("80.0 + regle pres du pied", base(h=80.0, regle=True), "COURT|INC"),
    ("77.5 + regle pres du pied, socle blanc", base(h=77.5, regle=True, socle="blanc", fond="blanc", mode="blanc"), "COURT|INC"),
    ("80.0 + doigt pres de la tige", base(h=80.0, doigt=True), "COURT|INC"),
    ("77.5 + doigt, socle blanc", base(h=77.5, doigt=True, socle="blanc", fond="blanc", mode="blanc"), "COURT|INC"),
    ("82.5 corps invisible (pointe seule)", base(h=82.5, corps_invisible=True), "INC"),
    ("82.5 pied decale de 3 mm", base(h=82.5, erreur_pied_y=3.0), "OK|INC"),
    ("80.0 socle noir sur fond blanc", base(h=80.0, fond="blanc"), "COURT|INC"),
    ("80.0 socle noir sur fond blanc, mode blanc", base(h=80.0, fond="blanc", mode="blanc"), "COURT|INC"),
]


if __name__ == "__main__":
    rapide = "rapide" in sys.argv[1:]
    if "yolo" in sys.argv[1:]:
        CFG_EN_PLUS["detecteur"] = "yolo"
        print("Détecteur : YOLO-pose")
    liste = SCENARIOS if rapide else SCENARIOS + SCENARIOS_PIEGES
    rng = np.random.default_rng(7)
    dangers, ecarts = 0, 0
    print(f"{'scenario':42s} {'mesure':>16s}  {'etat':5s} {'attendu':9s}  acc/rej  remarque")
    for nom, sc, attendu in liste:
        out = un_passage(sc, rng)
        if out is None:
            print(f"{nom:42s} {'pas d arret':>16s}")
            ecarts += 1
            continue
        r, etat, txt, p = out
        hm = "—" if r["h"] is None else f"{r['h']:.2f}±{r['sigma']:.2f}"
        danger = etat == "OK" and sc.get("h", 0) <= 80.0
        ok = etat in attendu.split("|")
        dangers += danger
        ecarts += not ok
        rej = p.rejets.most_common(1)
        rem = r["raison"] if not r["valide"] else ""
        if not rem and rej:
            rem = f"(rejets: {rej[0][0]})"
        print(f"{nom:42s} {hm:>16s}  {etat:5s} {attendu:9s}  {len(p.M):3d}/{p.n_rejets:<3d}  "
              f"{'DANGER ' if danger else ''}{'' if ok else 'ECART '}{rem[:60]}")
    print(f"\nRécoltes à tort (<= 80 mm classé OK) : {dangers}   écarts à l'attendu : {ecarts}")
    sys.exit(1 if dangers else 0)
