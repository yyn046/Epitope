"""Export per-residue embeddings from the local pretrained ESM-2 checkpoint."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from transformers import EsmModel, EsmTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("proteins", "model", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    with args.proteins.open(encoding="utf-8-sig",newline="") as f:
        cached_rows=list(csv.DictReader(f))
    hidden_size=json.loads((args.model/"config.json").read_text())["hidden_size"]
    all_cached=True
    for row in cached_rows:
        key=row["protein_id"]
        if Path(key).name!=key or key in ("",".",".."):raise ValueError(key)
        path=args.output/(key+".npy")
        if not path.exists():
            all_cached=False
            break
        values=np.load(path,allow_pickle=False,mmap_mode="r")
        if values.shape!=(len(row["sequence"].strip()),hidden_size) or not np.isfinite(values).all():
            raise ValueError(f"{key}: invalid cached ESM representation")
    if all_cached:
        print("all ESM features validated; skipping model loading",len(cached_rows),flush=True)
        return
    tokenizer = EsmTokenizer.from_pretrained(args.model, local_files_only=True)
    model = EsmModel.from_pretrained(args.model, local_files_only=True, add_pooling_layer=False).to(args.device).eval()
    args.output.mkdir(parents=True, exist_ok=True)
    with args.proteins.open(encoding="utf-8-sig", newline="") as handle, torch.inference_mode():
        for row in csv.DictReader(handle):
            key, sequence = row["protein_id"], row["sequence"].strip().upper()
            if Path(key).name != key or key in ("", ".", ".."):
                raise ValueError(f"invalid protein identifier: {key}")
            cached = args.output / f"{key}.npy"
            if cached.exists():
                values = np.load(cached, allow_pickle=False)
                if values.shape != (len(sequence), model.config.hidden_size) or not np.isfinite(values).all():
                    raise ValueError(f"{key}: invalid cached ESM representation")
                continue
            encoded = tokenizer(sequence, return_tensors="pt", return_special_tokens_mask=True)
            mask = ~encoded.pop("special_tokens_mask")[0].bool()
            if int(mask.sum()) != len(sequence):
                raise ValueError(f"{key}: token count differs from residue count")
            if encoded["input_ids"].shape[1] >= model.config.max_position_embeddings:
                raise ValueError(f"{key}: sequence exceeds checkpoint position limit")
            features = model(**encoded.to(args.device)).last_hidden_state[0].cpu()[mask].numpy()
            temporary = cached.with_suffix(".pending")
            with temporary.open("wb") as output:
                np.save(output, features)
            temporary.replace(cached)
            print(key, features.shape, flush=True)


if __name__ == "__main__":
    main()

