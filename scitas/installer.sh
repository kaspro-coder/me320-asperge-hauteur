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
# Le pilote NVIDIA de Kuma est en CUDA 12.6 : torch doit être compilé pour CUDA 12.6
pip install --force-reinstall --no-deps --index-url https://download.pytorch.org/whl/cu126 torch torchvision
pip install --index-url https://download.pytorch.org/whl/cu126 torch torchvision
cd "$(dirname "$0")/.."
python - <<'PY'
from ultralytics import YOLO
YOLO("yolo11n-pose.pt")   # modèle de départ
YOLO("yolo11n.pt")        # utilisé par le contrôle AMP au début de l'entraînement
PY
python -c "import torch; print('torch', torch.__version__, 'CUDA compilé :', torch.version.cuda)"
echo "Installation terminée."
