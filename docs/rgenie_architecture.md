# R-Genie Implementation

R-Genie uses frozen Qwen3.5-4B features and a Show-o discrete diffusion decoder. [Architecture figure](arch.pdf)

1. `training/cache_qwen_features.py` reads each source image and instruction with Qwen3.5-4B. It saves the hidden state at the target cue and the native visual token grid.
2. `models/editor.py` projects the readout into latent intention states. The Hierarchical Reasoning Module (HRM) incorporates global image context. The Reasoning-Attention Bridge (RAB) pools local visual features and provides the attention map used to initialize the inference mask.
3. `training/train_rgenie.py` trains Show-o adapters and the conditioning modules. Training uses masked target-token reconstruction and hybrid alignment between source tokens and instructions. A fixed validation masking recipe selects `best.pt`.
4. `training/infer_rgenie.py` masks source tokens selected by RAB, reconstructs those tokens, and decodes the edited image with MAGVIT-v2.

`training/prepare_reditbench.py` builds the manifests from the public Parquet shards. `training/cache_edit_tokens.py` caches MAGVIT-v2 source and target tokens for training and validation. Preprocessing verifies image hashes, and training and inference verify that their caches match the manifests.

- [REditBench editing examples](dataset_sample.pdf)
- [Qualitative comparisons with instruction-based and unified multimodal models](results.pdf)
