#!/bin/bash
# Entraînement YOLO-pose pied/pointe sur un GPU de Kuma.
#     sbatch scitas/entrainer_yolo.sbatch
# À ADAPTER : --account (ton compte Slurm : `sacctmgr show assoc user=$USER format=account`)
#SBATCH --job-name=yolo-asperge
#SBATCH --account=CHANGER_MOI
#SBATCH --partition=l40s
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=scitas/yolo_%j.out

set -e
module load gcc python
source ~/venvs/yolo-asperge/bin/activate
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
python yolo_asperge.py entrainer --dossier dataset --epochs ${EPOCHS:-150} --imgsz ${IMGSZ:-640} \
       --batch 32 --workers 8 --sans-graphiques
