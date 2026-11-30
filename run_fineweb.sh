printf '#!/bin/bash
#SBATCH --job-name=fineweb_166m_rls
#SBATCH --account=cpsc7770
#SBATCH --gpus=a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=fineweb_166m_rls_seed42.log

module load PyTorch/2.9.1-foss-2024a-CUDA-12.8.0
source .venv-cuda/bin/activate

python -u train_fineweb_rls.py \
  --modes rls_frozen_basis_full dot_product_leaky dot_product \
  --batch_size 8 --grad_accum 4 \
  --steps 2000 --warmup 200 --eval_every 500 \
  --seed 42 \
  --out_json fineweb_166m_rls_seed42.json
' > run_fineweb.sh && head -n 2 run_fineweb.sh && sbatch run_fineweb.sh
