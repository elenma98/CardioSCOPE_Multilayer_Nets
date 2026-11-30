#!/bin/sh
#SBATCH --mail-type=ALL
#SBATCH --mail-user=emarinello@fbk.eu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=l40s
#SBATCH --nodelist=maryam
#SBATCH --mem=32G
#SBATCH --time=23:59:59
#SBATCH --container-mounts="/storage/DSH/projects/cardioscope:/my_data"
#SBATCH --container-image=/storage/DSH/projects/cardioscope/main/Codes/ElenasCode/container_elena_cardioscope.sqsh
#SBATCH --output=logs/output_%j.txt
#SBATCH --error=logs/error_%j.txt

echo "job starting"

cd /my_data/main/Codes/CardioSCOPE_Multilayer_Pipeline/Pipeline

# python3 -u 5_benchmarks.py

python3 -u 7_shap.py --mirna hsa-miR-208b-3p hsa-miR-208a-3p hsa-miR-499a-5p hsa-miR-302a-5p hsa-miR-302d-3p

echo "job finished"