# R-Genie: Image Editing from Implicit Instructions via Latent Intention-to-Visual Conditioning

[![REditBench dataset on Hugging Face](https://img.shields.io/badge/Hugging%20Face-REditBench-FFD21E?logo=huggingface)](https://huggingface.co/datasets/hlf2001/REditBench)

R-Genie is an image editor for instructions that imply the target or operation. It infers the intended edit from the source image and instruction, grounds it in the relevant region, and uses that visual condition to guide a Show-o-based discrete diffusion decoder.

![Explicit and implicit editing instructions and how R-Genie grounds an implicit edit](docs/images/motivation.png)

## Method Overview

1. A learned `<REASON>` token prompts the multimodal model to derive target, rationale, and edit states from the source image and instruction.
2. The Hierarchical Reasoning Module (HRM) refines these states with global visual context. The Reasoning-Attention Bridge (RAB) combines the target and edit states with local visual features and produces an attention map that initializes the inference mask.
3. The discrete denoiser uses the resulting visual condition to reconstruct masked image tokens. Inference keeps the reasoning states latent throughout.

![R-Genie pipeline from latent intention states through HRM and RAB to discrete diffusion](docs/images/architecture.png)

## REditBench

[Download REditBench on Hugging Face](https://huggingface.co/datasets/hlf2001/REditBench). The Parquet release contains **11,082** samples, with **9,974** in the `train` split and **1,108** in the `test` split. Each sample pairs a source photograph and a reference edit with an English instruction. The dataset includes editing-operation and reasoning-category annotations, with pixel-level masks where available. All test instructions are implicit.

Examples cover recoloring, enlargement, shrinking, replacement, movement, removal, and anchored addition.

![Representative REditBench source images, implicit instructions, and reference edits](docs/images/reditbench.png)

## Qualitative Results

### Instruction-based editors

The comparison shows how different editors respond to the same implicit instructions. R-Genie's reasoning-attention maps are overlaid on the source images.

![R-Genie compared with InstructPix2Pix, MagicBrush, MGIE, and SmartEdit, with R-Genie attention maps](docs/images/editing-comparison.png)

### Unified multimodal models

The same instructions are used to compare R-Genie with unified multimodal models.

![R-Genie compared with VILA-U, Emu-3, OmniGen, and SEED-X on the same implicit instructions](docs/images/unified-model-comparison.png)

## Code

The implementation caches frozen Qwen3.5-4B features from each source image and instruction. The training and inference entry points use those features to condition a Show-o decoder. See the [architecture notes](docs/rgenie_architecture.md).

```text
configs/rgenie.yaml               Training and inference settings
training/train_rgenie.py          Distributed training
training/infer_rgenie.py          Inference with a trained checkpoint
training/cache_qwen_features.py   Source-only Qwen3.5 feature extraction
training/cache_edit_tokens.py     MAGVIT-v2 token extraction for training pairs
training/prepare_reditbench.py    Parquet preprocessing
```

### Prepare the data and Show-o weights

Use a Linux environment with CUDA and a CUDA-enabled PyTorch build. Install the Show-o dependencies in that environment.

```bash
python -m pip install -r requirements.txt
hf download hlf2001/REditBench --repo-type dataset \
  --revision 73f60f5dc722a6daf75f113d4332bcc2663444c1 \
  --include 'data/*.parquet' --local-dir data/REditBench-parquet
python -m training.prepare_reditbench --parquet data/REditBench-parquet
hf download showlab/show-o config.json pytorch_model.safetensors \
  --revision c2c6f548c00444432a97bc8fbbce7b2fd73fc9b5 --local-dir hf_model/show-o
hf download showlab/magvitv2 config.json pytorch_model.safetensors \
  --revision 5c3fa78f8b3523347c5cd1a4c97f3c4e96f33d5d --local-dir hf_model/magvitv2
python -m torch.distributed.run --standalone --nproc_per_node=2 \
  --module training.cache_edit_tokens --data artifacts/reditbench \
  --manifests artifacts/reditbench/manifests --vq hf_model/magvitv2 \
  --output artifacts/reditbench/tokens
```

Preparation takes a seeded 500-sample validation subset from the published training split and keeps the published test split intact. On first use, Show-o loads its compatible tokenizer and decoder configuration from a pinned Hugging Face revision. The decoder weights come from the Show-o download above.

### Cache Qwen3.5 features

Use a separate CUDA-enabled environment with the newer Transformers version listed in `requirements-qwen.txt`. Run these commands from the repository root.

```bash
python -m pip install -r requirements-qwen.txt
hf download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
  --local-dir hf_model/Qwen3.5-4B
python -m training.cache_qwen_features --model hf_model/Qwen3.5-4B \
  --data artifacts/reditbench --manifests artifacts/reditbench/manifests \
  --output artifacts/reditbench/qwen-features
```

### Train R-Genie

Switch back to the Show-o environment. The default configuration uses two GPUs and writes the validation-selected checkpoint to `runs/rgenie/best.pt`.

```bash
bash run.sh --config configs/rgenie.yaml
```

The launcher runs `training.train_rgenie` with PyTorch distributed training. Add `--resume` to continue the same run from `latest.pt`.

### Run inference

Use the training run's configuration and checkpoint. Inference reads only the source images and instructions from the requested split and writes edited PNGs and RAB attention maps.

```bash
python -m training.infer_rgenie --config runs/rgenie/config.yaml \
  --checkpoint runs/rgenie/best.pt --data artifacts/reditbench --split test \
  --output results/rgenie
```
