"""
CLAIM 2 EXTENSION - multilingual / non-Latin behavior of the codec.

Standalone: no GPU, no claim 1 trained-model downloads, no claim 3 training.
Only needs a few small tokenizer files (vocab/merges/tokenizer.json), not
model weights, so this runs in a couple of minutes on a laptop.

Part A needs no tokenizer at all: the codec is defined on raw UTF-8 bytes,
so we can test the closed-form edit prediction directly on non-Latin script
pairs, mirroring claim2's raw_cos check but for Hindi/Chinese/Japanese/
Arabic/emoji instead of English.

Part B uses three multilingual tokenizers (byte-level BPE, two Sentence-
Piece variants) purely for their vocab files, to test dp-coverage and
OOV retrieval on non-Latin content, extending claim2's dp_coverage.csv
and neighbors.json to scripts the original run never touched.

Outputs: results/claim2_multilingual/*.csv, *.json
Runtime: ~2-3 min (three small tokenizer downloads, no model weights).
"""

import argparse, csv, json, os
import torch
from transformers import AutoTokenizer

from nexus.codec import (build_byte_buffer, codec_from_bytes,
                         NibbleNetEmbedding, token_to_bytes,
                         utf8_safe_truncate)
from nexus.probe_utils import canonical_form, centered_neighbors

# ---------------------------------------------------------------------
# Part A: raw byte-level edit pairs, no tokenizer needed at all.
# One pair per script: (correct, one-character edit).
# ---------------------------------------------------------------------
EDIT_PAIRS = [
    ("hindi",    "नमस्ते",  "नमास्ते"),   # insertion
    ("hindi",    "भारत",    "भरत"),      # deletion
    ("chinese",  "你好",     "你号"),      # 1-char substitution (same length)
    ("chinese",  "北京",     "北进"),      # 1-char substitution (same length)
    ("japanese", "こんにちは", "こんばちは"),  # 1-char substitution (same length)
    ("arabic",   "مرحبا",   "مرحبأ"),    # 1-char substitution (same length)
    ("emoji",    "😀😀😀",   "😀😃😀"),    # 1 emoji substitution (same length)
]


def raw_cos(a: str, b: str, dp: int) -> float:
    v = codec_from_bytes([a.encode("utf-8"), b.encode("utf-8")], dp, znorm=False)
    return torch.nn.functional.cosine_similarity(v[0:1], v[1:2]).item()


def part_a(outdir: str, dp: int = 32):
    rows = []
    for script, a, b in EDIT_PAIRS:
        La, Lb = len(a.encode("utf-8")), len(b.encode("utf-8"))
        c = raw_cos(a, b, dp)
        if La == Lb:
            k = sum(x != y for x, y in
                    zip(a.encode("utf-8"), b.encode("utf-8")))
            pred = (La - k) / La
        else:
            pred = float("nan")  # length change: no same-L formula
        rows.append([script, a, b, La, Lb,
                    round(c, 3), "" if pred != pred else round(pred, 3)])
        print(f"[A] {script:9s} {a!r:12s} / {b!r:12s}  "
              f"cos={c:.3f}  predicted={'-' if pred!=pred else f'{pred:.3f}'}")
    with open(f"{outdir}/multilingual_edit_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["script", "original", "edited", "len_a_bytes",
                    "len_b_bytes", "measured_cos", "closed_form_(L-k)/L"])
        w.writerows(rows)
    same_len_ok = all(
        r[6] != "" and abs(r[5] - r[6]) < 1e-3 for r in rows if r[3] == r[4])
    print(f"[A] closed-form still exact on same-length non-Latin pairs: "
          f"{same_len_ok}")
    return same_len_ok


# ---------------------------------------------------------------------
# Part B: multilingual tokenizers, vocab files only (no model weights).
#   - Qwen2.5-0.5B: byte-level BPE, already multilingual
#   - google/mt5-small: SentencePiece, 250k multilingual vocab
#   - xlm-roberta-base: SentencePiece, 100 languages
# ---------------------------------------------------------------------
TOKENIZERS = ["Qwen/Qwen2.5-0.5B", "google/mt5-small", "xlm-roberta-base"]

NON_LATIN_PROBES = {
    "hindi":    ["नमस्ते", "भारत", "धन्यवाद"],
    "chinese":  ["你好", "北京", "谢谢"],
    "japanese": ["こんにちは", "東京", "ありがとう"],
    "arabic":   ["مرحبا", "القاهرة", "شكرا"],
    "emoji":    ["😀", "🚀", "❤️"],
}


def part_b(outdir: str, dp_list=(16, 32, 64)):
    cov_rows = []
    oov = {}
    for name in TOKENIZERS:
        tok = AutoTokenizer.from_pretrained(name)
        vocab = tok.get_vocab()
        lens = [len(token_to_bytes(s)) for s in vocab.keys()]
        n = len(lens)
        row = [name] + [round(100 * sum(l <= d for l in lens) / n, 2)
                        for d in dp_list]
        cov_rows.append(row)
        print(f"[B] {name:25s} " +
              "  ".join(f"dp{d} {row[i+1]}%" for i, d in enumerate(dp_list)))

        # OOV retrieval: encode this tokenizer's own vocab as the codec
        # space, then query non-Latin probe strings against it.
        dp = 32
        tb, tl = build_byte_buffer(tok, dp)
        ke = NibbleNetEmbedding(tb, tl, d_model=8, dp=dp)
        V = tb.shape[0]
        E = torch.cat([ke.codec(torch.arange(s, min(s + 4096, V)))
                       for s in range(0, V, 4096)])
        inv = {i: s for s, i in vocab.items()}
        oov[name] = {}
        for script, probes in NON_LATIN_PROBES.items():
            oov[name][script] = {}
            for p in probes:
                qv = codec_from_bytes([p.encode("utf-8")], dp, znorm=True)
                idxs, _ = centered_neighbors(E, [None], K=5, query_vecs=qv)
                oov[name][script][p] = [inv.get(int(i), "?") for i in idxs[0]]
        del E

    with open(f"{outdir}/multilingual_dp_coverage.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tokenizer"] + [f"dp={d} %" for d in dp_list])
        w.writerows(cov_rows)
    with open(f"{outdir}/multilingual_oov_neighbors.json", "w") as f:
        json.dump(oov, f, indent=2, ensure_ascii=False)


def main(outdir: str):
    os.makedirs(outdir, exist_ok=True)
    ok = part_a(outdir)
    part_b(outdir)
    print(f"\nDone. Artifacts in {outdir}/  "
          f"(closed-form on non-Latin same-length pairs: {ok})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="results/claim2_multilingual")
    main(ap.parse_args().outdir)
