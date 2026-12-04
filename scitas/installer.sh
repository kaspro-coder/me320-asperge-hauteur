#!/bin/bash
# À lancer UNE fois sur le nœud de connexion de Kuma (kuma.hpc.epfl.ch), dans le dossier du projet :
#     bash scitas/installer.sh
# Crée un environnement Python avec ultralytics (torch CUDA inclus) et télécharge
# les poids de départ (les nœuds de calcul n'ont pas forcément accès à internet).
set -e
module load gcc python
python -m venv ~/venvs/yolo-asperge
source ~/venvs/yolo-asperge/bin/activate
pip install --upgrade pip
pip install ultralytics opencv-python-headless
cd "$(dirname "$0")/.."
python - <<'PY'
from ultralytics import YOLO
YOLO("yolo11n-pose.pt")   # modèle de départ
YOLO("yolo11n.pt")        # utilisé par le contrôle AMP au début de l'entraînement
PY
python -c "import torch; print('torch', torch.__version__, 'CUDA compilé :', torch.version.cuda)"
echo "Installation terminée."
