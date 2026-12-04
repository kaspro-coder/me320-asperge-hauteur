#!/bin/bash
# Entraînement YOLO-pose pied/pointe sur un GPU L40S complet de Kuma (le plus gros permis pour cs-433).
# Démarrage plus rapide : ajouter --partition=mig24gb (tranche d H100, suffit pour YOLO11n).
#     sbatch --account=cs-433 scitas/entrainer_yolo.sbatch
# Paramètres (variables d'environnement, facultatives) :
#     DOSSIER=dataset  BASE=yolo11n-pose.pt  EPOCHS=150  IMGSZ=640  SORTIE=modeles/asperge_pose.pt
#     ex. : sbatch --account=cs-433 --export=ALL,DOSSIER=dataset_synth,SORTIE=modeles/synth.pt scitas/entrainer_yolo.sbatch
#SBATCH --job-name=yolo-asperge
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=scitas/yolo_%j.out

set -e
module load gcc python
source ~/venvs/yolo-asperge/bin/activate
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch, sys; ok = torch.cuda.is_available(); print('torch', torch.__version__, 'GPU utilisable :', ok); sys.exit(0 if ok else 1)" \
  || { echo "ERREUR : torch ne voit pas le GPU (pilote trop ancien pour ce torch ?)"; exit 1; }
python yolo_asperge.py entrainer --dossier "${DOSSIER:-dataset}" --base "${BASE:-yolo11n-pose.pt}" \
       --epochs "${EPOCHS:-150}" --imgsz "${IMGSZ:-640}" --modele "${SORTIE:-modeles/asperge_pose.pt}" \
       --batch 64 --workers ${WORKERS:-12} --sans-graphiques
