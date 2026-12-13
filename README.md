# Code for MACRec (AAAI 2026 Oral)

This repo is for source code of AAAI 2026 paper "Multi-Aspect Cross-modal Quantization for Generative Recommendation".


### Pseudo-label Generation

```
cd data
python kmeans.py
```

### Training the Cross-modal Quantitative RQ-VAE
```
cd cross_index
bash script/run_rqvae.sh          # Run training  
bash script/gen.sh # Generate code  
```


### Fine-tuning
```
bash script/run_finetune.sh
```


### Citation
```
@article{zhang2025multi,
  title={Multi-Aspect Cross-modal Quantization for Generative Recommendation},
  author={Zhang, Fuwei and Liu, Xiaoyu and Xi, Dongbo and Yin, Jishen and Chen, Huan and Yan, Peng and Zhuang, Fuzhen and Zhang, Zhao},
  journal={arXiv preprint arXiv:2511.15122},
  year={2025}
}
```

### Acknowledgment
This code is based on https://github.com/zhaijianyang/MQL4GRec. 

### History-conditioned attention

Run these commands from the repository root with Python 3.10 or newer. The
Instruments interaction file is included in the checkout. Copy the pretrained
LLaMA and ViT item features to the following paths, keeping the original item
ID row order:

- `data/Instruments/Instruments.emb-llama-td.npy` (6250 × 4096)
- `data/Instruments/Instruments.emb-ViT-L-14.npy` (6250 × 768)

Arts and Games can be run with their corresponding feature files under
`data/`. For GPU execution, use a PyTorch build compatible with the server.

```sh
python -m pip install -r requirements-history-attention.txt
RUN=logs/history_attention/instruments_pilot
python -m history_attention.train --datasets Instruments --device auto \
  --epochs 3 --train-limit 16384 --valid-limit 4096 --negatives 512 --layers 1 \
  --output "$RUN"
python -m history_attention.plot --run "$RUN" --datasets Instruments --split train
python -m history_attention.plot --run "$RUN" --datasets Instruments --split test
python -m history_attention.plot_users --run "$RUN" --dataset Instruments --clusters 8
```

The pilot samples training prefixes and validation prefixes for checkpoint
selection. Exports include all prefixes in each requested split. Remove the
sample limits and `--negatives` to train on all training prefixes with full
catalog cross-entropy. Use `--export-only` to recompute embeddings from an
existing checkpoint.

Each split archive stores `z`, two attention weights in text/image order,
candidate fusion weights (`gate`), and the user/target position and original
item ID needed to identify each prefix. The plot shows modality weight
histograms and a separately fitted PCA of `z` for each dataset.

After inspecting the attention plots, the pipeline can fit global
routing centers on training-prefix embeddings, train one shared RQ-VAE across
the cluster/catalog pairs, and train a T5 on the resulting SID vocabulary.

```sh
python -m history_attention.index --run "$RUN" --dataset Instruments --clusters 8
python -m history_attention.recommend --run "$RUN" --dataset Instruments --device cpu
```

Use `--device cuda` for T5 when PyTorch can access a GPU. The T5 is
initialized from scratch with a vocabulary for SID levels, collision
disambiguation, and cluster IDs. The frozen upstream model routes each prefix
using its history to choose the input encoding and training label. At inference
a global trie admits the distinct SIDs from all clusters. Beam scores include
EOS and are summed in probability space by original item ID before taking
top-k. Aliases with the same quantized prefix and item ID share a suffix, and
distinct items with the same prefix receive separate suffixes. Rebuild any
previous conditional index and retrain T5 after switching to this SID format.

T5 training uses PCTX-style SID augmentation. Each history item and the target
independently uses a different SID for the same item with probability 0.7
when an alternative exists. Use `--augmentation-probability 0` for an
unaugmented baseline. Validation and test use the routed encoding.
