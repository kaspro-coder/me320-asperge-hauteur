# Session de 30 min sur le vrai dispositif

**Règle d'or : sur place, on ENREGISTRE, on ne débogue pas.** `session_robot.py` filme toute
la session en vidéo brute. Si la mesure en direct est mauvaise ou rejetée, on continue les
passages : réglages, recalibration et précision fine se font **après**, chez soi, sur la
vidéo (`analyse_session.py`). Une seule chose ne se rattrape pas : un passage qui n'a pas été
filmé, ou dont on ne connaît pas la vraie hauteur.

## A. La veille / le matin (sans le dispositif)

1. **Imprimer** `marqueurs_aruco_A4.pdf` en **taille réelle / 100 %** (pas « ajuster à la page »).
   Mesurer au réglet le côté du carré noir (≈ 15 mm) : c'est `--marqueur-mm`.
2. **Découper** les marqueurs id 1 à 9 en gardant **≥ 4 mm de blanc** autour.
3. **Matériel** : webcam + câble USB, portable **chargé** + chargeur, réglet ≥ 30 cm, pied à
   coulisse si possible, scotch double face, ciseaux, clé USB (sauvegarde), téléphone (photos).
4. **Remplir `plan_session.csv`** : une ligne par asperge, `id_marqueur` = marqueur collé sur
   son socle, `hauteur_mm` = vraie hauteur **mesurée au pied à coulisse** (socle → pointe).
   Il faut **au moins 3 hauteurs différentes** connues, idéalement 70 / 77,5 / 80 / 82,5 / 90.
5. **Vérifier**, webcam branchée :
   ```bash
   cd ~/Documents/apserge
   ./.venv-ia/bin/python session_robot.py --verifier
   ```
   → doit afficher **PRÊT** (caméra trouvée, ≥ 20 img/s, écriture vidéo OK, disque ≥ 10 Go).
   La refaire **sur place** juste avant la session.

## B. Sur place : déroulé minute par minute

| Minutes | Quoi |
|---|---|
| **0 – 5** | Fixer la webcam **à la verticale** sur le chariot, décalée **≈ 45 mm** sur le côté de la rangée de tiges. Coller chaque marqueur **à plat** sur le dessus de son socle, **flèche vers la tige**, côté caméra, centre à **22 mm** de l'axe de la tige (sinon mesurer la distance réelle → `--offset 0 -<distance>`). Mesurer **H** au réglet : face avant de l'objectif → dessus du socle. **Photo du montage** au téléphone. |
| **5 – 7** | Lancer la session (commande ci-dessous). Vérifier à l'écran : point rouge **REC**, ligne **MONTAGE** en vert (pied à 35–60 mm de l'axe), **IMAGE : pointe suivie** quand une asperge est sous la caméra. |
| **7 – 25** | **Passages**. Pour chaque asperge : pousser le chariot à vitesse **régulière et lente**, **s'arrêter ≥ 1 s** au-dessus d'elle (caméra immobile), repartir. Faire **chaque asperge ≥ 3 fois**, dans **les deux sens**. Priorité : 77,5 / 80 / 82,5, puis les autres. |
| **25 – 28** | Touche **s** (photo) sur quelques asperges ; remesurer H au réglet ; touche **q** pour terminer proprement (attendre « Session enregistrée »). |
| **28 – 30** | **Copier le dossier `sessions/<date>` sur la clé USB.** Ranger. |

Commande de session (remplacer les valeurs mesurées) :
```bash
cd ~/Documents/apserge
./.venv-ia/bin/python session_robot.py --H 182.5 --offset 0 -22 --marqueur-mm 15.0 --socle noir
```

### Touches pendant la session
| Touche | Effet |
|---|---|
| **1 … 9** | numéro de l'asperge passée (sert seulement si son socle **n'a pas** de marqueur propre dans le plan) |
| **z** | le passage qui vient d'avoir lieu est **raté** (main dans le champ, asperge bousculée…) : il sera ignoré |
| **s** | photo (image brute + écran) |
| **r** | pause / reprise de l'enregistrement (à éviter) |
| **x** | nouveau cycle (oublie les passages en cours) |
| **q** | terminer et fermer la vidéo proprement |

**Deux façons de connaître la vraie hauteur**, à choisir avant de commencer :
- **A (recommandée)** : chaque asperge reste sur son socle, avec son propre marqueur (id 1…9
  dans le plan). Rien à taper : la vérité est retrouvée par le numéro du marqueur.
- **B** : un seul socle, on change d'objet entre les passages. **Vider la colonne
  `id_marqueur`** du plan, et **taper le numéro de l'asperge avant chaque passage**.

### Ce que l'écran affiche
- `REC mm:ss … perdues 0` : **perdues** doit rester à **0** (sinon fermer les autres programmes).
- `ASPERGE EN COURS` : numéro + vraie hauteur selon le plan. **Vérifier que c'est la bonne.**
- `MONTAGE` : distance pied ↔ axe optique, taille du marqueur en pixels, netteté, lumière.
- `DERNIER` : mesure en direct, avec l'**erreur** par rapport à la vraie hauteur quand elle est connue.

Si l'écran affiche des rejets (`IMAGE : REJETEE - …`) : noter la raison, corriger seulement si
c'est évident en < 2 min (marqueur mal collé, `--offset` faux, ombre de la main), sinon
**continuer à enregistrer** : l'analyse hors ligne permet de changer les réglages après coup.

## C. Après la session (chez soi, sans le dispositif)

```bash
cd ~/Documents/apserge
./.venv-ia/bin/python analyse_session.py                       # analyse la dernière session
```
Le programme rejoue la vidéo et **recalibre H et le biais de pointe** par moindres carrés sur
les asperges de hauteur connue. Il donne ensuite la **précision honnête**, par validation
croisée : chaque asperge est prédite par une calibration faite sans elle. Il vérifie aussi
la décision > 80 mm et écrit `sessions/<date>/config_calibree.json`, à copier en
`config_asperge.json` pour le robot.

- Images de chaque arrêt annotées : `sessions/<date>/analyse/arret_*.jpg`
- Changer un réglage et ré-analyser : `--regle offset_tige_mm=[0,-25] seuil_v_min=60`
- Calibration de la caméra faite **plus tard** avec la même webcam :
  `--calib calibration_camera.npz` (corrige la distorsion de l'objectif)

Test complet sans caméra de toute cette chaîne : `./.venv-ia/bin/python test_session.py`
(fausse session avec un H faux de 3 mm → H retrouvé, erreur RMS 0,12 mm).
