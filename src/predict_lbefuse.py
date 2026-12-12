"""Scan a single protein for overlapping candidate peptide intervals."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

from preprocessing.lbefuse_workflow import msa_worker
from training.model import LBEFuse

ROOT = Path(__file__).resolve().parents[1]


def read_sequence(text):
    lines = text.strip().splitlines()
    name = "query"
    if lines and lines[0].startswith(">"):
        name = (lines.pop(0)[1:].strip() or name).split()[0]
    sequence = "".join("".join(lines).split()).upper()
    if not sequence or not sequence.isascii() or not sequence.isalpha():
        raise ValueError("Expected one ungapped amino-acid sequence or one FASTA record")
    return name, sequence


def plan(sequence, length):
    windows = {}
    for start in range(len(sequence) - length + 1):
        left = max(0, min(start // 384 * 384, len(sequence) - 512))
        segment = sequence[left:left + 512]
        key = hashlib.sha256(segment.encode()).hexdigest()
        if key not in windows:
            windows[key] = (segment, [])
        windows[key][1].append((start, start - left))
    return windows


def extract(folder, windows, device):
    rows = [dict(protein_id=key, sequence=value[0]) for key, value in windows.items()]
    proteins = folder / "proteins.csv"
    with proteins.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["protein_id", "sequence"])
        writer.writeheader()
        writer.writerows(rows)
    (folder / "windows.json").write_text(json.dumps([dict(row, source_msa=None) for row in rows]))
    paths = {name: os.environ.get("LBEFUSE_" + name) for name in ("ESM", "OPENFOLD", "AF_WEIGHTS")}
    for name, path in paths.items():
        if not path or not Path(path).exists():
            raise ValueError(f"Set LBEFUSE_{name} to an existing local path")
    msa_worker(folder, 0, 1)
    scripts = ROOT / "src/preprocessing"
    common = ["--proteins", str(proteins), "--device", device]
    subprocess.run([sys.executable, str(scripts / "lbefuse_extract_esm.py"), *common,
                    "--model", paths["ESM"], "--output", str(folder / "esm")], check=True)
    subprocess.run([sys.executable, str(scripts / "lbefuse_extract_openfold.py"), *common,
                    "--openfold", paths["OPENFOLD"], "--weights", paths["AF_WEIGHTS"],
                    "--msa-dir", str(folder / "msa"), "--output", str(folder / "evo")], check=True)


def load_models():
    models = []
    for number in range(1, 6):
        path = ROOT / "weights" / f"LBEFuse_{number:02d}.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = LBEFuse(1280, 128, "gate", evo_dim=384, inference=True)
        model.adaptive = True
        state = {key: value for key, value in checkpoint["model"].items()
                 if not key.startswith(("project_a.", "project_b."))}
        model.load_state_dict(state, strict=True)
        models.append((model.eval(), checkpoint["stats"]))
    return models


@torch.inference_mode()
def score(models, matrices, offsets, length):
    pooled = [torch.stack([matrix[offset:offset + length].mean(0) for offset in offsets])
              for matrix in matrices]
    probabilities = []
    for model, stats in models:
        inputs = [(values - mean) / std for values, (mean, std) in zip(pooled, stats, strict=True)]
        probabilities.append(model(*inputs)[0].sigmoid())
    result = torch.stack(probabilities).mean(0)
    if not torch.isfinite(result).all():
        raise ValueError("Non-finite model output")
    return result.tolist()


def predict(folder, sequence, length, windows, models):
    candidates = []
    for key, (segment, positions) in windows.items():
        matrices = []
        for branch, width in (("esm", 1280), ("evo", 384)):
            array = np.load(folder / branch / f"{key}.npy", allow_pickle=False)
            if array.shape != (len(segment), width) or not np.isfinite(array).all():
                raise ValueError(f"Invalid {branch} features for {key}")
            matrices.append(torch.as_tensor(array, dtype=torch.float32))
        scores = score(models, matrices, [offset for _, offset in positions], length)
        for (start, _), probability in zip(positions, scores, strict=True):
            candidates.append((start + 1, start + length, sequence[start:start + length], probability))
    return sorted(candidates, key=lambda row: (-row[3], row[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--sequence")
    source.add_argument("--fasta", type=Path)
    parser.add_argument("--length", type=int, default=9)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=Path("candidates.csv"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    name, sequence = read_sequence(args.fasta.read_text(encoding="utf-8-sig") if args.fasta else args.sequence)
    if not 1 <= args.length <= min(128, len(sequence)) or not 0 <= args.threshold <= 1:
        parser.error("Length must fit the sequence and be 1–128. Threshold must be 0–1.")
    if args.output.exists():
        parser.error("Choose a new output filename")
    windows = plan(sequence, args.length)
    models = load_models()
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        extract(folder, windows, args.device)
        results = predict(folder, sequence, args.length, windows, models)
    selected = [row for row in results if row[3] >= args.threshold]
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["protein", "start", "end", "peptide", "probability"])
        writer.writerows((name, *row) for row in selected)
    print(f"{len(selected)} of {len(results)} windows selected. Output: {args.output}")


if __name__ == "__main__":
    main()
