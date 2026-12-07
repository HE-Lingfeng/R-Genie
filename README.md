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

## Repository Structure

```text
configs/
  RGenie_tuning_for_editing.yaml
docs/
  images/
  rgenie_architecture.md
models/
  RGenie.py
  rgenie_components.py
  modeling_showo.py
  modeling_magvitv2.py
  phi.py
training/
  train_edit.py
  rgenie_pipeline.py
  edit_dataset.py
  prompting_utils.py
  utils.py
```

## Data Format

The training code expects the following layout under `data/`.

```text
data/
  imgs/
  gt/
  editing_instruction_dict.json
```

`imgs/` stores source images, `gt/` stores target edited images, and `editing_instruction_dict.json` maps image ids to instructions.

## Model Components

Download or prepare the following model folders:

- `hf_model/show-o`
- `hf_model/magvitv2`
- `hf_model/phi-1_5`
- `hf_model/R-Genie`

The current training entrypoint uses `configs/RGenie_tuning_for_editing.yaml` by default.

## Training

```bash
deepspeed --master_port=24999 training/train_edit.py config=./configs/RGenie_tuning_for_editing.yaml exp_name=showo-edit
```

You can also run:

```bash
bash run.sh
```

## Architecture Notes

See [docs/rgenie_architecture.md](docs/rgenie_architecture.md) for notes on the training code in this repository.
