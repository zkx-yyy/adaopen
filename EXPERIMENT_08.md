# Experiment 08 Snapshot

This branch preserves the code used by experiment 08 without changing `main`.

## Result

- THUMOS14 average mAP: 72.44
- Best epoch: 53
- Seed: 42
- Training GPUs: 2

## Entry Point

```bash
torchrun --nnodes=1 --nproc_per_node=2 \
  --rdzv_backend=c10d --rdzv_endpoint=localhost:0 \
  tools/train.py \
  configs/adatad/thumos/e2e_thumos_videomae_b_768x1_160_qwen_llm_image_tokens_fusion0075_e100.py \
  --seed 42 --id 0
```

Key settings:

- Qwen last hidden-state image-token features
- `fusion_init_scale = 0.075`
- corrected foreground contrastive loss weight: `0.1`
- training and scheduler length: 100 epochs

## Recovery Provenance

- `SSA_qwen.py` was recovered from the complete source snapshot read immediately
  before experiment 10 introduced multi-layer semantic fusion.
- `backbone_wrapper.py`, `actionformer.py`, and `anchor_free_head.py` were
  recovered from the pre-experiment-09 backup made on 2026-08-08.
- The restored clean tree was compiled and the complete experiment-08 model was
  successfully constructed before this branch was created.

Datasets, extracted Qwen features, pretrained weights, experiment logs, and
checkpoints are external artifacts and are not stored in this branch.
