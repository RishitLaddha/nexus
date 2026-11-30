# Nexus

In this repo the fixed rule is called the **Kronecker codec**, and the model that uses it is called **NibbleNet**. Every token is turned into a fixed vector built from its UTF-8 bytes and their positions, and one trainable linear layer projects that vector to the model's width. The tokenizer and the rest of the transformer stay exactly as they are.

The whole study is written up as an IEEE-style report: [`paper/Nexus_Paper.pdf`](paper/Nexus_Paper.pdf).

Demo video: [Watch on Google Drive](https://drive.google.com/file/d/1JjX5lAm3o8AmgJ_SzryfAYNE4G_pNl_x/view?usp=sharing)

---

## Results at a glance

Everything below comes from one run per arm (seed 1337) of a 30M-parameter model trained on about 49M tokens. Read Claim 3 with that scale in mind.

| Claim | Question | Outcome | Main number |
|---|---|---|---|
| 1 | Do trained embedding tables group tokens by word relationships? | No, mostly by spelling (case and spacing variants) | loose@5 on run+tion: trained 0.48 vs codec 0.88 |
| 2 | Do the codec's on-paper properties hold on real vocabularies? | Yes, exactly | unit norm on all 50,257 GPT-2 tokens; cosine = (L − k)/L on every same-length pair |
| 3 | Does the codec match a learned table on validation loss? | **No, not at this scale** | NibbleNet 5.0263 vs BPE-tied 4.8176 nats (+4.33%), behind at 31/31 checkpoints |
| 4 | Is the codec model steadier under typos? | Yes, even though it is the worse model | KL(clean ‖ typo) 26% lower, lower on 33 of 40 pairs |
| 5 | Do early layers build word families? | No, in either arm | strict@10: BPE 0.03 to 0.05, NibbleNet flat at 0.11 |

Parameter accounting (Claim 3): NibbleNet's input side is 92% smaller (1,572,864 vs 19,298,688), but it has to carry its own untied output head. That makes it 1,572,864 parameters **larger** in total (31,596,672 vs 30,023,808).

---

## Repository layout

```
nexus/
├── README.md
├── requirements.txt
├── .gitignore
├── nexus/                        # shared package
│   ├── __init__.py
│   ├── codec.py                  # Kronecker codec + NibbleNetEmbedding
│   ├── model.py                  # nanoGPT-style GPT with "bpe" and "nibble" arms
│   └── probe_utils.py            # canonical form, centred retrieval, @k metrics, probe families
├── claim1_cross_model_probe.py   # Claim 1: probe 4 public embedding tables
├── claim2_codec_properties.py    # Claim 2: 7 checks on the codec, no training
├── claim2_multilingual_probe.py  # extra Claim 2 probe (written, NOT run; no results reported)
├── prepare_data.py               # streams FineWeb-Edu into data/train.bin and data/val.bin
├── claim3_train.py               # Claim 3: trains one arm (bpe or nibble)
├── claim3_analyze.py             # Claim 3: compares the two runs
├── claim4_robustness.py          # Claim 4: 40 clean/typo prompt pairs
├── claim5_layered_probe.py       # Claim 5: word-family probe at Eraw, L0, L1
├── notebooks/
│   └── claim1_claim2_colab.ipynb # the Colab run of Claims 1 and 2
├── results/                      # every output file used in the paper
│   ├── claim1/  claim2/  claim3/  claim4/  claim5/
├── runs/                         # training logs (checkpoints are NOT in git, see below)
│   ├── bpe_s1337/log.json
│   └── nibble_s1337/log.json
├── logs/
│   ├── claim12output.txt         # Colab console output for Claims 1 and 2
│   └── tmux_full_log.txt         # full EC2 console log of the final run
└── paper/
    └── Nexus_Paper.pdf
```

Run every script from the repo root, so `from nexus.codec import ...` resolves.

---

## Setup

```bash
git clone https://github.com/RishitLaddha/nexus.git
cd nexus
pip install -r requirements.txt
```

Tested on:
- AWS EC2 `g5.xlarge` (1× NVIDIA A10G, 24 GB) with the Deep Learning OSS Nvidia Driver AMI (PyTorch, Python 3.13) for the full run
- Google Colab CPU runtime for Claims 1 and 2

Claims 1 and 2 need no GPU. Claims 3 to 5 need a CUDA GPU. Each training run took about 8 minutes on an A10G.

---

## Reproducing the paper

### Claims 1 and 2 (no training)

```bash
python claim1_cross_model_probe.py     # downloads gpt2, SmolLM2-135M, pythia-160m, Qwen2.5-0.5B
python claim2_codec_properties.py
```

Outputs go to `results/claim1/` and `results/claim2/`. Claim 1 takes roughly 10 to 15 minutes, mostly downloads.

### Claim 3 (training)

```bash
python prepare_data.py                         # 60M train + 2M val GPT-2 tokens of FineWeb-Edu (sample-10BT)
python claim3_train.py --arm bpe    --seed 1337
python claim3_train.py --arm nibble --seed 1337
python claim3_analyze.py
```

If streaming from Hugging Face is slow, `prepare_data.py --dataset wikitext` falls back to WikiText-103. The paper uses FineWeb-Edu.

Training writes `runs/{arm}_s{seed}/log.json` and `ckpt.pt`. The analysis writes `results/claim3/`.

### Claims 4 and 5 (need both checkpoints from Claim 3)

```bash
python claim4_robustness.py    --seed 1337
python claim5_layered_probe.py --seed 1337
```

### Everything in one go

This is the exact command used for the paper's run:

```bash
python claim1_cross_model_probe.py && python claim2_codec_properties.py && \
python prepare_data.py && \
python claim3_train.py --arm bpe --seed 1337 && python claim3_train.py --arm nibble --seed 1337 && \
python claim3_analyze.py && python claim4_robustness.py --seed 1337 && python claim5_layered_probe.py --seed 1337
```

---

## Claim 3 configuration

All of these are the `claim3_train.py` defaults, and both arms use them.

| Setting | Value |
|---|---|
| Model | 6 layers, 6 heads, width 384, context 256, dropout 0 |
| Vocabulary | GPT-2, 50,257 tokens |
| Codec | d_p = 16 positions, D = 256 × 16 = 4096, per-token z-normalised |
| Optimiser | AdamW, betas (0.9, 0.95), weight decay 0.1, grad clip 1.0 |
| Learning rate | 6e-4 peak, 100 linear warmup steps, cosine decay to 6e-5 |
| Batch | micro-batch 16 × 256 tokens × 4 accumulation = 16,384 tokens per step |
| Steps | 3,000 (about 49.2M sampled training positions) |
| Precision | fp16 autocast with GradScaler |
| Evaluation | every 100 steps on the same 40 fixed validation batches (31 checkpoints) |
| Seed | 1337 |

Measured on the A10G: 155.4 ms per step for BPE-tied and 160.5 ms for NibbleNet (3.3% slower). Total run time was 8.2 and 8.4 minutes.

---

## Model checkpoints

The two checkpoints (`ckpt.pt`, about 120 MB and 127 MB) are over GitHub's 100 MB file limit, so they are not in git. Download `bpe_s1337_ckpt.pt` and `nibble_s1337_ckpt.pt` from the [Releases page](https://github.com/RishitLaddha/nexus/releases), then rename and place them at:

```
runs/bpe_s1337/ckpt.pt
runs/nibble_s1337/ckpt.pt
```

You only need them to re-run Claims 4 and 5 without retraining.

---

## Things to know before reading the numbers

These are all covered in the paper's Limitations section. They're listed here so nobody over-reads the results.

- **One seed.** `results/claim3/final_summary.csv` shows `std = 0.0` because there is only one run per arm, not because the runs agreed.
- **Not a perfectly clean control.** The two arms differ in input pathway, output-head tying (forced by the codec), and starting body weights. Seed 1337 does not give them identical initial body weights.
- **Claim 1 uses the top 5 neighbours**, not 10. Multi-token probes (most of the magnet and compute families) are averaged for trained tables and inflate their scores. That's why the run+tion subset is the headline number.
- **Claim 4's typos** are 32 swaps of neighbouring letters and 8 dropped letters, with no substitutions. The (L − k)/L formula only covers the same-length edits.
- **Claim 5:** 9 of the 16 probes are multi-token in GPT-2, and the probe looks at single tokens at position 0 only.
- **The unit-norm check in Claim 2** is on the raw codec. The model itself uses the z-normalised codec.
- **`claim2_multilingual_probe.py`** was written but not run, and no results from it are reported anywhere.

---

## Attribution

The training model follows the structure of Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT). The data is [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (Penedo et al., NeurIPS 2024 Datasets and Benchmarks).

## Citation

```bibtex
@techreport{laddha2026nexus,
  author      = {Rishit Laddha},
  title       = {Nexus: Investigating Byte-Level Structured Embeddings for Parameter-Efficient Language Models},
  institution = {ATLAS SkillTech University, Mumbai},
  year        = {2026}
}
```

## Acknowledgements

Thanks to Prof. Yogesh Jadhav, Prof. Kunal Meher and Prof. Naresh Kaushik for their mentorship, and to ATLAS SkillTech University for the resources.
