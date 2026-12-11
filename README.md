# ME-320 – Hauteur des asperges par webcam

> **Méthode actuelle : vue de côté avec seuillage de couleur HSV (`hsv_cote.py`), section 0 ci-dessous.**
> Elle correspond au montage réel : la webcam est fixée sur le robot, près de la pince, et voit
> l'asperge de côté. Les sections 1 à 10 décrivent l'**ancienne méthode en vue de dessus**
> (parallaxe et marqueurs ArUco), conservée pour référence.

## 0. Méthode actuelle : mesure en vue de côté (`hsv_cote.py`)

### Principe

Vue de côté, la hauteur de l'asperge se lit directement dans l'image : c'est la longueur de sa
silhouette, de la sortie du socle jusqu'à la pointe.

1. Une **zone** tracée à la souris délimite l'asperge.
2. Dans cette zone, les pixels de la couleur de l'asperge (**seuils HSV**, verte ou noire) forment
   un masque. Le programme garde la plus grande silhouette.
3. Il trace l'**axe** de la silhouette par une droite robuste (Huber), qui ignore les pixels
   parasites collés au bord. La **longueur en pixels** se mesure le long de cet axe.
4. La longueur est la **médiane des 20 dernières images**, ce qui réduit le bruit à une fraction
   de pixel. Le montage réel donne environ 8 px par mm.
5. Un **étalonnage** sur des asperges de hauteur connue convertit les pixels en mm :
   - avec 1 point : un simple facteur d'échelle, `h = a × px` ;
   - avec 2 points ou plus : une droite `h = a × px + b`, qui absorbe la partie cachée dans
     le socle et la perspective.
6. **Décision** : on récolte si `h − 2σ > 81,25 mm`, et on laisse si `h + 2σ < 81,25 mm`.
   Sinon, c'est **INCERTAIN**. Le seuil de 81,25 mm se trouve à mi-chemin entre 80 et 82,5.

À l'écran, un **trait rouge perpendiculaire à l'asperge** marque **80 mm depuis la base** :
si la pointe le dépasse, on récolte. Deux traits gris fins marquent 77,5 et 82,5 mm.

### Montage

- **Webcam fixée sur le robot**, sans jeu. L'asperge doit être vue de profil, à peu près
  perpendiculaire à l'axe de la caméra. Dans l'image, elle peut être horizontale : ce n'est pas
  un problème.
- **Le robot doit s'arrêter toujours à la même distance du socle.** L'échelle en pixels par mm
  dépend de cette distance : 1 cm d'écart change la mesure d'environ 4 %, soit environ 3 mm.
- **Fond clair derrière la pointe.** L'asperge noire se confond avec les pièces noires du robot,
  comme la pince. Colle un papier blanc ou jaune derrière la pointe, dans l'image.
- La plaque du socle, gris foncé et brillante, n'entre pas dans le masque « noir ». La mesure
  part donc de la **surface du socle**, ce qui est exactement la référence de hauteur. C'est
  pour ça que `--socle-mm` vaut 0 par défaut.

### Lancer

```bash
cd ~/Documents/apserge
./.venv-ia/bin/python hsv_cote.py --couleur noire     # ou --couleur verte
```

Le programme utilise la caméra de `config_asperge.json`. Sous Linux, la webcam USB est
retrouvée automatiquement si son numéro change.

1. **Trace la zone** à la souris autour de l'asperge, plus large qu'elle, avec du fond tout
   autour, puis appuie sur **ENTRÉE** ou **ESPACE**. Ne touche pas à **c** à ce moment-là :
   ça annule la sélection.
2. Vérifie le **masque**, en petit en bas à droite : seule l'asperge doit y apparaître en blanc.
   Sinon, règle les curseurs de la fenêtre « HSV ».
3. Vérifie les **croix** : la **jaune** doit être sur la **pointe**, la **magenta** sur la
   **base**, à la sortie du socle. Si elles sont inversées, appuie sur **i** : le choix est
   retenu, même après un redémarrage.
4. **Étalonne**, robot arrêté à sa position de mesure :
   - asperge noire de 90 mm en place : **c**, tape `90`, puis **ENTRÉE** ;
   - asperge verte de 80 mm, **au même endroit** : **v**, **z** pour retracer la zone, puis
     **c**, tape `80`, puis **ENTRÉE**.

   Avec deux points, la ligne des 80 mm est juste. À partir de trois points, la précision
   s'affiche (« rms … mm »).
5. **Mesure** : la hauteur s'affiche en direct, avec RECOLTER, LAISSER ou INCERTAIN. Pour
   l'enregistrer avec la vraie hauteur : **m**, tape la hauteur (ou ENTRÉE si elle est
   inconnue), puis **ENTRÉE**.

### Touches

| Touche | Effet |
|---|---|
| **z** | retracer la zone |
| **v** / **n** | asperge **verte** / **noire** (seuils HSV par défaut de cette couleur) |
| **i** | inverser la pointe et la base, choix mémorisé |
| **c** | étalonner : taper la vraie hauteur dans la fenêtre, puis ENTRÉE (ÉCHAP annule) |
| **m** | enregistrer la mesure dans `mesures_hsv.csv`, avec la vraie hauteur si on la connaît |
| **e** | effacer l'étalonnage |
| **s** | photo brute (`photo_cote_*.png`) |
| **q** | quitter (l'étalonnage est sauvegardé) |

**N'utilise pas les boutons de la barre d'outils** en haut de la fenêtre : ce sont ceux
d'OpenCV, pas ceux du programme.

### Messages

| Message | Signification / que faire |
|---|---|
| `pas de silhouette stable` | aucune silhouette de la couleur choisie : vérifie la couleur (**v**/**n**), la zone (**z**) et les curseurs HSV |
| `COUPE au bord de la zone` | la silhouette touche le bord de la zone : elle continue sur une pièce de même couleur (pince, socle). Agrandis la zone ou mets un fond clair. **Aucune mesure n'est donnée**, plutôt qu'une mesure fausse |
| `pas etalonne` | aucun point d'étalonnage : **c** + hauteur connue |
| `HAUTEUR : … INCERTAIN` | trop proche de 80 mm pour décider avec cette incertitude : on laisse l'asperge |

### Fichiers

| Fichier | Contenu |
|---|---|
| `hsv_cote.py` | le programme |
| `hsv_calib.json` | étalonnage (points px → mm, base mémorisée), propre au montage, pas sur GitHub |
| `mesures_hsv.csv` | mesures enregistrées avec **m**, avec l'erreur quand la vraie hauteur est connue |

Options : `--couleur verte|noire`, `--socle-mm X` (épaisseur à retirer si le socle est
compté dans la silhouette), `--n 20` (nombre d'images pour la médiane), `--video fichier.avi`
(rejouer une vidéo au lieu de la caméra).

---

# Ancienne méthode : vue de dessus (parallaxe + ArUco)

> Session sur le dispositif avec cette méthode : [PROTOCOLE_SESSION.md](PROTOCOLE_SESSION.md)
> (`session_robot.py` enregistre tout, `analyse_session.py` recalibre après coup).

## 1. Principe : pourquoi ça marche avec une seule webcam

Une seule image prise du dessus ne donne pas la profondeur. **Le déplacement du chariot,
lui, la donne.** Un **marqueur ArUco** (petit carré noir et blanc imprimé) est collé sur le
**dessus du socle**, à côté de la tige. Quand la caméra avance de ΔX :

```
le marqueur  (profondeur connue Hm) se déplace dans l'image de  Δu_m = f·ΔX / Hm
la pointe    (profondeur Z inconnue) se déplace de              Δu_p = f·ΔX / Z

  k = Δu_p / Δu_m = Hm / Z        Z = Hm / k        hauteur h = H − Z
```

* **ΔX (vitesse à la main) et f (focale) s'annulent** : on n'a besoin ni de mesurer
  le déplacement, ni de connaître la focale. Le marqueur, situé à une profondeur connue,
  sert de règle.
* `k` n'est pas calculé sur 2 images mais par **régression sur toutes les images du passage**
  (30 à 50 images). Les images aberrantes sont rejetées, ce qui réduit le bruit et fournit une
  incertitude ±σ.
* **Le numéro du marqueur identifie l'asperge**, aussi bien à l'aller qu'au retour. Quand le
  marqueur sort du champ, un nouveau passage commence.
* **Le déclenchement est automatique** : on accumule des images pendant que le chariot roule.
  Quand le marqueur reste immobile 0,5 s (le chariot s'est arrêté devant l'asperge), on
  calcule et on envoie **une seule** mesure valide à l'Arduino.
* **Où est la pointe ?** Avec une caméra verticale, toutes les verticales se projettent
  sur des droites qui passent par le centre de l'image. Le point le plus haut de la tige est
  donc celui qui est **le plus loin du centre de l'image**.

### ⚠️ Contrainte géométrique découverte en simulation (importante)

Si la caméra passe **juste au-dessus** de la tige, la pointe se cache dans le disque formé
par le haut de la tige : on ne la voit pas. La caméra doit voir la tige **un peu de biais**.
Il faut un **décalage latéral** entre l'axe de la caméra et l'axe des tiges tel que :

```
décalage Y  >  rayon de la tige × profondeur de la pointe / longueur du cône de la pointe
```

Avec une tige de Ø10 mm et une pointe conique de 15 mm de long, cela donne **Y ≈ 45 mm**.
Le programme vérifie à chaque image que la pointe est bien fine. Sinon, il affiche
`bout large : pointe cachee (decaler la camera) ou objet contre la tige`.

### Comment le programme s'assure qu'il suit LA pointe (et pas un parasite)

Caméra verticale ⇒ une tige verticale se projette sur une **droite qui passe par le centre de
l'image** (croix verte). Le pied et la pointe sont sur cette droite, et la pointe est plus loin
du centre que le pied. Le rapport des deux distances donne déjà une hauteur approximative sur
**une seule image**. Pour chaque image, le programme :

1. cherche la tige **uniquement dans un secteur étroit** (contour cyan) qui part du centre de
   l'image et passe par le pied prévu (croix cyan) ;
2. vérifie que **le fond est uniforme** dans une zone plus large (contour gris) ;
3. exige une **silhouette continue qui part du pied** (rond cyan = pied retrouvé ; s'il est
   décalé de plus de 2 mm, l'écart s'affiche) ;
4. rejette si un **morceau séparé** continue plus loin (corps invisible, objet), si la
   silhouette est **trop large** (main) ou **collée à un objet qui sort du secteur** (doigt,
   règle, ombre) ;
5. exige un **bout fin** ;
6. calcule la **hauteur sur cette image** (`pointe h~83`) et rejette l'image si elle est hors de
   55-110 mm ± 15 mm. C'est ce contrôle qui aurait rejeté le point à 5,8 mm de ton essai.

À la fin du passage, la hauteur précise (parallaxe) doit concorder à ±15 mm avec la médiane
des hauteurs « image ». Sinon, le résultat est **INCERTAIN : incohérence**.

Résultats sur **images de synthèse** (`test_synthetique.py`, 19 scénarios), **0 récolte à
tort** :

| scénario | résultat |
|---|---|
| 77,5 / 80 / 82,5, aller et retour, socle noir ou blanc | COURT / COURT ou INC / OK |
| marqueur seul | INC (`rien au pied prevu`) |
| règle posée contre le pied | INC (images rejetées) |
| doigt tendu près de la tige | INC (`objet colle a la tige`) |
| corps de tige invisible, pointe seule visible | INC (`rien au pied prevu`) |
| pied décalé de 3 mm par rapport à `--offset` | OK, 82,88 mm |
| socle noir sur fond blanc | INC (`fond non uniforme`) |

**Orientation de la webcam** : tourne-la pour que le **grand côté de l'image soit
perpendiculaire au rail**. Le décalage de 45 mm tombe alors dans la largeur de l'image.

Résultat de `test_synthetique.py` (H = 180 mm, décalage 45 mm, **sans calibration**) :

| vraie | mesurée | décision |
|---|---|---|
| 77,5 | 77,82 ± 0,40 | COURT |
| 80,0 | 80,47 ± 0,40 | INCERTAIN → pince ouverte (corrigé en COURT après calibration) |
| 82,5 | 82,91 ± 0,40 | OK |
| 100 | 100,22 ± 0,40 | OK |

Le biais d'environ +0,4 mm vient de la forme de la pointe. **La calibration sur un objet de
référence le supprime** (§5). Ce sont des images de synthèse : seul l'essai réel compte.

---

## 2. PREMIER ESSAI PHYSIQUE (avant tout le reste)

But : savoir si **cette** webcam, montée verticalement, distingue 80 de 82,5 mm.

1. **Netteté de près.** Mets la webcam à environ 180 mm au-dessus de la table, objectif
   vers le bas. Place un crayon taillé vertical (pâte à fixe) à 80 mm de haut. Si la pointe
   est floue dans l'aperçu, monte la caméra (200 à 220 mm) ou ajoute une lentille
   d'appoint (+2 dioptries). **Une pointe floue suffit à rendre l'essai inexploitable.**
2. **Pointe visible.** Décale la caméra d'environ 45 mm sur le côté et vérifie que
   l'aperçu montre un **cercle rouge sur la pointe**, et non sur le bord de la tige.
3. **Distinction.** Fais 5 passages avec un objet de 80 mm, puis 5 avec un objet de
   82,5 mm (§6), et lance `--analyser`. Il faut que `max(80) < 81,25 < min(82,5)`.

Si la précision est insuffisante, voici ce qui rend le montage exploitable, par ordre
d'efficacité :
* **un fond noir mat** (feutrine) sous les socles et sur le profilé : la tige ressort
  nettement quel que soit l'éclairage ;
* la **calibration de distorsion** (`--calibrer-camera`, damier imprimé) ;
* un **objet de référence imprimé à 80,0 mm exactement**, avec la même pointe que les
  asperges, pour la calibration de H (§5) ;
* une **course d'au moins 3 cm** avant l'arrêt, pour que le marqueur se déplace d'au moins
  80 px ;
* un **éclairage local** (LED blanche diffuse près de la caméra) si la salle est sombre.

Tant que ces critères ne sont pas atteints, laisse **la pince désactivée** : la mesure
s'affiche et l'Arduino répond, mais il ne récolte pas.

---

## 2 bis. Sur Linux (au lieu du Mac)

Tout fonctionne aussi sur Linux. La PC-LM1E y est **`/dev/video2`**, soit **l'index 2**,
déjà enregistré dans `config_asperge.json`. L'environnement Python se trouve dans
`.venv-ia` (OpenCV, torch, ultralytics). Dans **toutes** les commandes de ce README, remplace
`~/webcam-test/bin/python` par `./.venv-ia/bin/python` et lance-les depuis le dossier du
projet :
```bash
cd ~/Documents/apserge
./.venv-ia/bin/python asperge_hauteur.py --test             # mesure, sans Arduino
./.venv-ia/bin/python yolo_asperge.py collecter             # photos pour YOLO
./.venv-ia/bin/python yolo_asperge.py annoter
```
* La caméra passe automatiquement en MJPG : 30 images/s en 1280×720 au lieu de 10.
* **Arduino** : sous Linux, le port est `/dev/ttyACM0`, détecté par `--port auto`. Il faut
  appartenir au groupe `dialout`, une seule fois :
  `sudo usermod -aG dialout $USER`, puis ferme ta session et reconnecte-toi.
* SCITAS : depuis ce Linux, avec le VPN EPFL, l'envoi vers Kuma se fait avec la commande
  `rsync` du §9.3, en remplaçant `~/webcam-test/asperge/` par `~/Documents/apserge/`.

## 3. Installation (Terminal du Mac)

Copie le dossier du projet dans `~/webcam-test/asperge` (clé USB, AirDrop…), puis :

```bash
cd ~/webcam-test/asperge
~/webcam-test/bin/python -c "import cv2; print(cv2.__version__, hasattr(cv2, 'aruco'))"
```
* Si tu vois `False` ou une version inférieure à 4.7 :
  `~/webcam-test/bin/python -m pip install --upgrade opencv-python`
* Pour la liaison série : `~/webcam-test/bin/python -m pip install pyserial`
* Si l'image reste noire : **Réglages Système → Confidentialité et sécurité → Caméra →
  autoriser Terminal**, puis relance le Terminal.

Vérification sans caméra (doit finir par `Récoltes à tort ... : 0`) :
```bash
~/webcam-test/bin/python test_synthetique.py rapide   # 9 scénarios, ~1 min
~/webcam-test/bin/python test_synthetique.py          # 19 scénarios avec pièges, ~4 min
```

## 4. Choisir la PC-LM1E et imprimer les repères

```bash
~/webcam-test/bin/python asperge_hauteur.py --choisir-camera
```
Chaque caméra s'affiche l'une après l'autre. Appuie sur **o** quand tu vois l'image de la
PC-LM1E (pas ton visage), **n** pour passer à la suivante. L'index est enregistré dans
`config_asperge.json`.

```bash
~/webcam-test/bin/python asperge_hauteur.py --generer-impressions
open marqueurs_aruco_A4.png
```
Imprime à **100 %** (pas « ajuster à la page »). Mesure ensuite **au pied à coulisse le
côté du carré noir** d'un marqueur, par exemple 15,1 mm. Garde le bord blanc autour du carré.

Calibration de distorsion (optionnelle mais conseillée) : imprime
`damier_calibration_A4.png`, colle-le sur un carton rigide et lance
`~/webcam-test/bin/python asperge_hauteur.py --calibrer-camera`. Présente le damier sous la
caméra dans **15 positions différentes** (coins de l'image, damier incliné) en appuyant sur
**ESPACE** à chaque position, puis sur **c**.

## 4 bis. Couleur du socle : noir/gris ou blanc

Indique la couleur du **dessus du socle** et du fond autour. Le choix est enregistré, tu ne le
fais qu'une fois :

```bash
~/webcam-test/bin/python asperge_hauteur.py --test --socle noir    # socle noir ou gris foncé (défaut)
~/webcam-test/bin/python asperge_hauteur.py --test --socle blanc   # socle blanc ou clair
```

| socle | comment la tige est trouvée | condition |
|---|---|---|
| `noir` (ou gris foncé) | pixels **plus clairs** que le fond | la tige n'est pas noire |
| `blanc` (ou clair) | pixels de **couleur différente** du fond | la tige a une couleur nette (vert, violet…). **Une tige blanche ou beige sur socle blanc ne peut pas être mesurée.** |

Avec le mode `blanc`, **les ombres** de la tige sur le socle peuvent être prises pour la tige.
Utilise un éclairage diffus (LED derrière du papier calque), pas une lampe ponctuelle. Vérifie
avec la touche **d** : seule la tige doit être blanche dans le masque. Le choix actuel
s'affiche en haut de la fenêtre (`socle noir` / `socle blanc`).
Si tu peux coller un rond noir mat sur un socle blanc, c'est toujours le plus fiable (mode `noir`).

## 5. Les distances à mesurer et où les saisir

| Quoi | Entre quels points | Où la saisir |
|---|---|---|
| **H** | **face avant de l'objectif** (lentille) → **dessus du socle noir**, à la verticale | `--H 180.5` |
| côté du marqueur | côté du carré **noir** imprimé | `--marqueur-mm 15.1` |
| position de la tige | **centre du marqueur → axe de la tige** (ex. 22 mm) | `--offset 0 -22` |
| hauteur de cale du marqueur | si le marqueur n'est pas collé directement sur le dessus du socle | `marqueur_au_dessus_socle_mm` dans `config_asperge.json` |

**Pose du marqueur** : colle-le à plat sur le dessus du socle, **flèche imprimée tournée
vers la tige**, et du **côté où passe la caméra**, sinon l'image de la tige le masque. Si le
socle est trop petit, colle le marqueur sur une petite plaque noire dont le dessus est à la
même hauteur que le dessus du socle. Mets **un marqueur différent par asperge** (id 0, 1, 2…).

**Calibration de H** (chez toi avec la hauteur provisoire, puis à refaire sur le robot) :
mesure H à la règle et saisis-le avec `--H`. Ensuite, avec un objet de référence d'exactement
80,0 mm :
```bash
~/webcam-test/bin/python asperge_hauteur.py --test --ref 80.0
```
Fais un passage, attends le résultat, puis appuie sur **c**. Recommence 5 fois, puis appuie
sur **w** pour enregistrer la moyenne de H. Cette calibration absorbe l'erreur de la règle
et le biais de pointe.

## 6. Protocole d'essai (objets 77,5 / 80 / 82,5 mm)

**Objets** : trois asperges imprimées de 77,5, 80,0 et 82,5 mm (dessus du socle → pointe),
vérifiées au pied à coulisse, avec la **même forme de pointe** que les vraies.

Pour chaque objet, fais 10 passages. Un passage consiste à partir à environ 4 cm avant
l'objet, pousser le chariot, s'arrêter devant et attendre le résultat. Varie la vitesse et
fais-en la moitié **dans le sens retour**.
```bash
~/webcam-test/bin/python asperge_hauteur.py --test --vrai 77.5
~/webcam-test/bin/python asperge_hauteur.py --test --vrai 80
~/webcam-test/bin/python asperge_hauteur.py --test --vrai 82.5
~/webcam-test/bin/python asperge_hauteur.py --analyser
```
Toutes les mesures sont enregistrées dans `mesures.csv`. `--analyser` affiche, pour chaque
hauteur, la moyenne, le biais, l'écart-type, le min/max et le nombre de OK / COURT / INC.

**Critères pour activer la pince** :
1. **aucun OK pour 77,5 ni pour 80** (le programme affiche `DANGER: recolte a tort` sinon) ;
2. `max(80) < 81,25 < min(82,5)` → `OUI` ;
3. séparation 80 / 82,5 > 4 σ ;
4. |biais| < 0,5 mm, sinon refaire la calibration de H ;
5. moins de 20 % d'INCERTAIN pour 82,5 (sinon on perd des récoltes, mais sans danger).

Recommence le protocole sur le robot avec la vraie valeur de H, sous l'éclairage de la démo.

**Mode 2 vues (premier test simple, sans rail)** : place l'objet, appuie sur **ESPACE**
(vue 1), fais glisser la caméra de 3 cm le long d'une règle, appuie sur **ESPACE** (vue 2).
La hauteur s'affiche. Appuie sur **m** pour l'enregistrer et **x** pour recommencer. La
distance de 3 cm n'entre pas dans le calcul : elle sert seulement à avoir assez de
déplacement.

## 7. Touches de la fenêtre

| touche | action |
|---|---|
| q | quitter |
| ESPACE | capturer une vue (mode 2 vues) |
| m | mesurer et envoyer maintenant |
| x | remise à zéro (nouveau cycle) |
| c / w | calibration de H avec `--ref` / enregistrer H |
| d | colorer en vert les pixels considérés comme « tige » |
| s | photo de l'image brute |

### Ce qu'on voit à l'écran

| dessin | signification |
|---|---|
| petite croix verte | centre de l'image (centre optique) |
| cadre magenta + `id N` | marqueur détecté |
| contour cyan (secteur) | là où la tige a le droit d'être |
| contour gris | zone où le fond doit être uniforme |
| croix cyan | pied **prévu** (marqueur + `--offset`) : s'affiche même sans tige |
| rond cyan | pied **retrouvé** sur l'image (+ `pied decale X mm` si écart) |
| contour jaune | silhouette retenue comme tige |
| **rond rouge + `pointe h~83`** + trait vert depuis le centre | **pointe suivie, image acceptée** |
| rond orange barré | extrémité trouvée mais **image rejetée** |

Le texte en haut sépare trois niveaux :
* **IMAGE ACTUELLE** : acceptée (vert, avec sa hauteur approximative) ou **REJETEE** avec la
  raison (orange). Cela ne concerne que l'image affichée.
* **PASSAGE EN COURS** : nombre d'images acceptées et rejetées depuis que le marqueur est
  apparu, avec la raison de rejet la plus fréquente. « 45 acceptées » et « image actuelle
  rejetée » peuvent donc s'afficher ensemble.
* **DERNIER RESULTAT (il y a N s)** : la mesure calculée au dernier arrêt, avec Z, HAUTEUR ± σ
  et l'état (vert OK, rouge TROP COURT, orange INCERTAIN + raison).

| message de rejet | que faire |
|---|---|
| `rien au pied prevu` | pas de tige, ou `--offset` faux : la croix cyan doit être au pied |
| `fond non uniforme` | fond d'une seule couleur, mat, sur ~5 cm au-delà de la tige |
| `objet colle a la tige` | retirer main, règle ; éclairage diffus (ombres) |
| `silhouette coupee` | tige trop proche de la couleur du fond, ou objet dans l'axe |
| `bout large` | décaler la caméra de 5 mm de plus sur le côté ; ou objet contre la tige |
| `point suivi trop bas/haut` | le point trouvé n'est pas la pointe : regarder le contour jaune |
| `pied sous l'axe optique` | décaler la caméra latéralement |

## 8. Liaison série Python → Arduino

**Message** (9600 bauds, une ligne) : `L,<id>,<longueur en 1/10 mm>,<etat>`

```
L,3,826,OK       asperge 3, 82,6 mm, longueur > 80 mm certaine
L,3,801,COURT    80,1 mm : on laisse
L,3,-1,INC       pointe absente ou mesure ambiguë : on laisse
```
L'Arduino répond par exemple `ACK,3,RECOLTE`, `ACK,3,LAISSE_COURTE`, `ACK,3,LAISSE_INCERTAIN`
ou `ACK,3,LAISSE_COULEUR`. La réponse s'affiche dans la fenêtre.

* Python n'envoie **qu'une mesure valide (OK/COURT) par passage**. Un INC peut être renvoyé
  si l'opérateur repousse le chariot puis l'arrête de nouveau.
* `arduino/asperge_recolte/asperge_recolte.ino` récolte **seulement si** l'état est `OK`,
  la longueur > 800 dixièmes, la mesure a moins de 5 s **et** `couleurOK()` est vrai. Dans
  tous les autres cas, **la pince reste ouverte**. Chaque mesure n'est utilisée qu'une fois.
* Ton sketch existant n'était pas dans le projet. Copie le bloc **« BLOC D'INTÉGRATION
  WEBCAM »** et les 3 lignes `[INTEG]`, puis remplace `couleurOK()` et `sequenceRecolte()`
  par ton code (LED 7 / LDR A0, pince 11, bras 12).
* **Ferme le moniteur série de l'IDE Arduino** avant de lancer Python : un seul programme à la
  fois peut ouvrir le port.

Lancement sur le robot :
```bash
cd ~/webcam-test/asperge
~/webcam-test/bin/python asperge_hauteur.py --port auto
```
Si plusieurs ports existent : `ls /dev/cu.usbmodem*`, puis `--port /dev/cu.usbmodemXXXX`.

## 9. Variante YOLO-pose (détection du pied et de la pointe par IA)

Un petit modèle **YOLO11n-pose**, entraîné sur **tes** photos, trouve le **pied** et la
**pointe** de chaque asperge. Il remplace le seuillage tige / fond, sensible à l'éclairage
et aux couleurs. La **hauteur reste calculée par parallaxe** avec le marqueur, et les
contrôles restent actifs : pied près du pied prévu, une seule tige candidate, pied et pointe
sûrs, pointe **alignée** sur la droite centre → pied, hauteur plausible sur chaque image,
cohérence sur le passage. Une pointe que le modèle juge invisible donne un rejet explicite.

### 9.1 Collecter (sur le Mac)
```bash
cd ~/webcam-test/asperge && git pull
~/webcam-test/bin/python -m pip install ultralytics
~/webcam-test/bin/python yolo_asperge.py collecter
```
**a** lance une photo automatique toutes les 0,4 s pendant que tu pousses le chariot ;
**ESPACE** prend une seule photo. Vise **300 à 500 photos** :
* toutes les hauteurs (60 à 100 mm) et toutes les couleurs de tige ;
* aller **et** retour, chariot à différentes positions ;
* éclairages variés : lampe, fenêtre, pénombre, éclairage du SPOT si possible ;
* environ 10 % avec une main, une règle ou un stylo dans le champ, et environ 10 % sans
  aucune asperge (marqueur seul).

### 9.2 Annoter (sur le Mac)
```bash
~/webcam-test/bin/python yolo_asperge.py annoter
```
Pour chaque asperge : **clic sur le PIED** (centre de la tige au ras du dessus du socle),
puis **clic sur la POINTE**. **i** marque la pointe comme cachée (bout arrondi visible,
pointe invisible). **u** annule, **n** ou **ESPACE** enregistre et passe à l'image suivante,
**p** revient en arrière. Une image sans asperge : appuie juste sur **n**. N'annote que les
asperges, jamais les mains ni les règles. Compte environ 5 s par image.

### 9.3 Entraîner sur SCITAS (cluster Kuma, GPU)
Connecte-toi au **VPN EPFL** (ou au réseau du campus) : Kuma n'est pas joignable sans. Puis,
depuis le Mac, envoie le projet avec tes photos :
```bash
rsync -av --exclude '.venv-ia' --exclude 'dataset/yolo' ~/webcam-test/asperge/ kasbane@kuma.hpc.epfl.ch:/scratch/kasbane/asperge/
ssh kasbane@kuma.hpc.epfl.ch
```
Puis, sur Kuma :
```bash
cd /scratch/kasbane/asperge
bash scitas/installer.sh                                   # une seule fois
sbatch --account=cs-433 scitas/entrainer_yolo.sbatch        # 1 GPU L40S (attente possible)
# démarrage plus rapide (tranche d'H100, max 5 cœurs) :
# sbatch --account=cs-433 --partition=mig24gb --cpus-per-task=5 --mem=24G --export=ALL,WORKERS=4 scitas/entrainer_yolo.sbatch
squeue -u $USER                                            # état du calcul
tail -f scitas/yolo_*.out                                  # suivi (Ctrl-C pour sortir)
```
Le calcul prend de 10 à 30 minutes une fois démarré. La fin du fichier `.out` affiche
`Validation : erreur pied … pointe … px`. **Une erreur médiane de pointe inférieure à 3 px
est bonne.** Récupère ensuite le modèle sur le Mac :
```bash
mkdir -p ~/webcam-test/asperge/modeles
scp kasbane@kuma.hpc.epfl.ch:/scratch/kasbane/asperge/modeles/asperge_pose.pt ~/webcam-test/asperge/modeles/
```
Si tu n'as pas accès à SCITAS, l'entraînement marche aussi sur le Mac, en 1 à 2 h :
`~/webcam-test/bin/python yolo_asperge.py entrainer`.

### 9.4 Utiliser le modèle
```bash
~/webcam-test/bin/python yolo_asperge.py tester                       # détections brutes
~/webcam-test/bin/python asperge_hauteur.py --test --detecteur yolo   # mesure complète
```
En haut de l'écran s'affiche `yolo`. Autour de la tige apparaît un cadre gris avec
`YOLO 0.93 pied 0.97 pointe 0.95` (confiances). Le **rond rouge** doit rester sur la pointe
pendant tout le déplacement. Pour revenir à l'ancienne méthode : `--detecteur classique`.
**Refais le protocole du §6 avec YOLO** avant d'activer la pince.

Messages propres à YOLO : `aucune tige au pied prevu`, `tige peu sure`, `plusieurs tiges
candidates`, `pointe non visible` (décaler la caméra), `pointe pas alignee avec le pied`
(tige penchée ou autre objet).

## 10. Test avec la caméra TENUE À LA MAIN (`main_libre.py`)

Pour tester sans support fixe. Une **planche A4** porte une grande zone noire, où l'on
plante le stylo, et 8 marqueurs ArUco sur les côtés. À chaque image, les marqueurs donnent la
**position et l'orientation exactes de la caméra**, donc la main peut bouger et pencher. La
pointe est cherchée sur la verticale du pied, puis **triangulée** avec toutes les images. Le
programme indique aussi si le stylo penche ; un stylo penché donne INCERTAIN, jamais une
fausse mesure.

Résultats sur images de synthèse (`test_main_libre.py`) : 77,5 → 77,99 (COURT),
80 → 80,45 (INCERTAIN), 82,5 → 82,97 (OK), 100 → 100,42 (OK), stylo penché de 3° → rejeté.
Le biais de +0,45 mm vient de la finesse de la pointe : il s'enlève avec la touche **c** et
un objet de référence.

1. **Imprimer** `planche_main_libre_A4.png` à 100 %. Mesure la barre « 100 mm » au bas de la
   feuille, par exemple 100,4 mm. Pose la feuille **bien à plat** (scotchée sur la table).
2. **Calibrer la caméra**, une seule fois :
   `./.venv-ia/bin/python main_libre.py --calibrer --echelle 100.4`. Filme la planche sous
   15 angles différents (penchée, dans les coins de l'image, de près, de loin) en appuyant sur
   **ESPACE** à chaque angle, puis sur **c**. L'erreur affichée doit être inférieure à 1 px.
3. **Planter le stylo** (opaque, de couleur, pas noir) **bien vertical**, pointe en haut, au
   croisement des repères blancs, avec de la pâte à fixe. Mesure sa hauteur au-dessus de la
   feuille.
4. **Mesurer** :
   `./.venv-ia/bin/python main_libre.py --echelle 100.4 --vrai 80`. Tiens la caméra à environ
   20 cm, **du côté du texte « camera de CE cote »**, en visant le stylo **de biais (15 à 45°)**.
   Les marqueurs des deux côtés doivent rester visibles. Tourne lentement d'un côté à l'autre :
   l'« ouverture » doit dépasser 12°. Appuie sur **m** pour enregistrer le résultat et **x**
   pour recommencer.
5. **Calibrer la pointe** (une fois, avec un objet de hauteur exacte) :
   `./.venv-ia/bin/python main_libre.py --echelle 100.4 --ref 80.0`, attends un résultat, puis
   appuie sur **c**.
6. **Analyser** : `./.venv-ia/bin/python main_libre.py --analyser`.

À l'écran :
* cadres magenta : marqueurs vus ;
* trait cyan : verticale du pied ;
* trait jaune : silhouette suivie ;
* rond rouge + `h~80.5` : pointe trouvée.

Si l'image est refusée, le texte en haut en donne la raison, par exemple « caméra trop
verticale : pencher davantage » ou « fond hors de la zone noire ».
