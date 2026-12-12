"""Paired ESM-2/Evoformer classifier and controlled alignment experiments."""
import argparse
import csv
import json
import math
if __package__:
    from .improved_alignment import projected_loss, schedule
    from .alignment_objectives import js_consistency, alignment_weight, joint_objective
else:
    from improved_alignment import projected_loss, schedule
    from alignment_objectives import js_consistency, alignment_weight, joint_objective
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, matthews_corrcoef, roc_auc_score)
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


def parse_vector(raw, dim):
    values = np.asarray([float(x) for x in raw.strip().strip("[]").replace(",", " ").split()],
                        dtype=np.float32)
    if values.shape != (dim,) or not np.isfinite(values).all():
        raise ValueError(f"expected {dim} finite feature values, received {values.size}")
    return values


def load_split(path, dim, evo_dim=None):
    esm, evo, labels, ids, peptides, identities = [], [], [], set(), set(), {}
    groups = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for line, row in enumerate(csv.DictReader(handle), 2):
            try:
                protein = row["protein_id"].strip()
                peptide = row["peptide"].strip().upper()
                label = float(row["label"])
                if not protein or not peptide or label not in (0, 1):
                    raise ValueError("missing protein or peptide, or invalid binary label")
                esm.append(parse_vector(row["esm_vector"], dim))
                evo.append(parse_vector(row["af256_vector"], evo_dim or dim))
                identity = (protein, int(row["start"]), int(row["end"]))
                group, previous_label, previous_peptide = identities.setdefault(
                    identity, (len(identities), label, peptide))
                if previous_peptide != peptide:
                    raise ValueError(f"conflicting annotations at {identity}")
                groups.append(group)
                labels.append(label)
                ids.add(protein)
                peptides.add(peptide)
            except (ValueError, KeyError, AttributeError) as exc:
                raise ValueError(f"{path}:{line}: {exc}") from exc
    if set(labels) != {0, 1}:
        raise ValueError(f"{path}: both classes are required")
    arrays = [torch.from_numpy(np.stack(x)) for x in (esm, evo)]
    return arrays, torch.tensor(labels), ids, peptides, torch.tensor(groups)


def alignment_loss(esm, evo, temperature, groups=None):
    scores = F.normalize(esm) @ F.normalize(evo).T / temperature
    if groups is None:
        groups = torch.arange(len(scores), device=scores.device)
    positive = groups[:, None] == groups[None, :]
    positive_scores = scores.masked_fill(~positive, -torch.inf)
    return sum((scores.logsumexp(dim) - positive_scores.logsumexp(dim)).mean()
               for dim in (0, 1)) / 2


def retrieval(esm, evo, groups=None):
    """Exact paired retrieval with bounded similarity-matrix memory."""
    output = {}
    if groups is None:
        groups = torch.arange(len(esm), device=esm.device)
    for name, query, key in (("esm_to_evo", esm, evo), ("evo_to_esm", evo, esm)):
        query, key = F.normalize(query), F.normalize(key)
        hits = torch.zeros(2)
        for start in range(0, len(query), 256):
            scores = query[start:start + 256] @ key.T
            indices = scores.topk(min(5, len(key)), dim=1).indices
            expected = groups[start:start + len(scores)]
            matched = groups[indices].eq(expected[:, None])
            hits += torch.stack((matched[:, 0].sum(), matched.any(dim=1).sum())).cpu()
        for k, count in zip((1, 5), hits.tolist()):
            output[f"{name}_r{k}"] = count / len(query)
    return output


if __package__:
    from .model import LBEFuse
else:
    from model import LBEFuse


@torch.no_grad()
def evaluate(model, loader, device, prediction_path=None):
    model.eval()
    labels, scores, esm, evo, groups = [], [], [], [], []
    branch_a, branch_b = [], []
    for a, b, y, group in loader:
        logits, z_a, z_b = model(a.to(device), b.to(device))
        branch_a.append(model.esm_head(z_a).squeeze(-1).sigmoid().cpu())
        branch_b.append(model.evo_head(z_b).squeeze(-1).sigmoid().cpu())
        labels.append(y)
        groups.append(group)
        scores.append(logits.sigmoid().cpu())
        esm.append(model.project_a(z_a).cpu() if model.use_projection else z_a.cpu())
        evo.append(model.project_b(z_b).cpu() if model.use_projection else z_b.cpu())
    y, p = torch.cat(labels).numpy(), torch.cat(scores).numpy()
    pred = p >= 0.5
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    metrics = dict(auroc=roc_auc_score(y, p), average_precision=average_precision_score(y, p),
                   accuracy=accuracy_score(y, pred), mcc=matthews_corrcoef(y, pred),
                   sensitivity=float(tp / (tp + fn)), specificity=float(tn / (tn + fp)),
                   confusion=dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp)))
    if model.modality == "both":
        metrics.update(retrieval(torch.cat(esm), torch.cat(evo), torch.cat(groups)))
    for name, values in (("esm_branch",branch_a),("evo_branch",branch_b)):
        probability=torch.cat(values).numpy()
        metrics[name]=dict(auroc=float(roc_auc_score(y,probability)),
                          average_precision=float(average_precision_score(y,probability)))
    metrics["mean_prediction_gap"]=float((torch.cat(branch_a)-torch.cat(branch_b)).abs().mean())
    for name,values in (("esm",esm),("evo",evo)):
        z=torch.cat(values)
        metrics[name+"_embedding_std"]=float(z.std(dim=0,unbiased=False).mean())
    if prediction_path is not None:
        np.savez_compressed(prediction_path,labels=y,probability=p,
            esm_probability=torch.cat(branch_a).numpy(),evo_probability=torch.cat(branch_b).numpy(),
            groups=torch.cat(groups).numpy())
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-attention",action="store_true")
    parser.add_argument("--legacy-attention", action="store_true", help="Explicitly use the historical attention block without Pre-LN, for legacy checkpoint compatibility.")
    for split in ("train", "val", "test"):
        parser.add_argument(f"--{split}", type=Path, required=split != "test")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("none", "fixed", "dynamic"), default="none")
    parser.add_argument("--alignment", choices=("none","nce","js","hybrid"),default="nce")
    parser.add_argument("--aux-weight",type=float,default=0.)
    parser.add_argument("--schedule-unit",choices=("step","epoch"),default="step")
    parser.add_argument("--project-alignment",action="store_true")
    parser.add_argument("--mask-related-negatives",action="store_true")
    parser.add_argument("--adaptive-residual",action="store_true")
    parser.add_argument("--controlled-schedule",action="store_true")
    parser.add_argument("--warmup-epochs",type=int,default=2)
    parser.add_argument("--selection-metric",choices=("auroc","average_precision"),default="average_precision")
    parser.add_argument("--fusion", choices=("gate", "concat"), default="gate")
    parser.add_argument("--modality", choices=("both", "esm", "evo"), default="both")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--lr",type=float,default=1e-3)
    parser.add_argument("--weight-decay",type=float,default=.01)
    parser.add_argument("--dropout",type=float,default=.1)
    parser.add_argument("--patience",type=int,default=0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--evo-dim", type=int)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--preserve-source-test", action="store_true", help="retain the user-designated test set and report its overlaps")
    parser.add_argument("--allow-development-peptide-overlap", action="store_true", help="retain original labels while protein-disjoint development subsets may share short peptides")
    parser.add_argument("--allow-val-overlap", action="store_true",
                        help="exploratory validation only; forbidden with a test set")
    args = parser.parse_args()
    if (min(args.epochs, args.dim, args.width) < 1 or args.width % 4
            or args.batch_size < 2 or args.temperature <= 0 or not 0 <= args.alpha < 1):
        parser.error("positive epochs/dim/temperature, width divisible by 4, batch >= 2, alpha in [0,1)")
    if args.lr<=0 or args.weight_decay<0 or not 0<=args.dropout<1 or args.patience<0:parser.error("invalid optimization parameters")
    if args.test:parser.error("v2 development is validation-only; no test input permitted")
    if args.aux_weight<0:parser.error("aux-weight must be nonnegative")
    if args.alignment in ("js","hybrid") and args.aux_weight<=0:
        parser.error("nonlinear LBEFuse prediction alignment requires supervised branch heads")
    if args.mode!="none" and args.alignment=="none":parser.error("active alignment mode requires an alignment objective")
    if args.modality != "both" and args.aux_weight>0:parser.error("single modality baseline uses no auxiliary heads")
    if args.modality != "both" and args.mode != "none":
        parser.error("alignment requires both modalities")
    if args.test and args.allow_val_overlap:
        parser.error("test evaluation requires disjoint development splits")
    paths = {name: getattr(args, name) for name in ("train", "val", "test") if getattr(args, name)}
    splits = {name: load_split(path, args.dim, args.evo_dim) for name, path in paths.items()}
    for i, (name, (_, _, ids, peptides, _)) in enumerate(splits.items()):
        for other, (_, _, other_ids, other_peptides, _) in list(splits.items())[:i]:
            shared = len(ids & other_ids), len(peptides & other_peptides)
            print(f"{other}/{name}: shared proteins={shared[0]}, shared peptides={shared[1]}", flush=True)
            if (shared[0] or (shared[1] and not args.allow_development_peptide_overlap)) and not args.allow_val_overlap and not (name == "test" and args.preserve_source_test):
                raise ValueError("split overlap; prepare protein-disjoint splits and remove shared peptides")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    training = splits["train"][0]
    stats = [(x.mean(0), x.std(0, unbiased=False).clamp_min(1e-6)) for x in training]
    loaders = {}
    for name, (features, labels, _, _, groups) in splits.items():
        dataset = TensorDataset(*[(x - mean) / std for x, (mean, std) in zip(features, stats)], labels, groups)
        loaders[name] = DataLoader(dataset, batch_size=args.batch_size, shuffle=name == "train",
                                   generator=torch.Generator().manual_seed(args.seed))
    model = LBEFuse(args.dim, args.width, args.fusion, args.modality, args.evo_dim, attention_prenorm=not args.legacy_attention).to(args.device)
    model.no_attention=args.no_attention
    model.adaptive=args.adaptive_residual
    model.use_projection=args.project_alignment
    with args.train.open() as f:source_rows=list(csv.DictReader(f))
    identity_map={};protein_map={};peptide_map={};metadata=[]
    for row in source_rows:
        identity=(row["protein_id"],int(row["start"]),int(row["end"]))
        if identity not in identity_map:
            identity_map[identity]=len(identity_map)
            protein=protein_map.setdefault(row["protein_id"],len(protein_map))
            peptide=peptide_map.setdefault(row["peptide"].upper(),len(peptide_map))
            metadata.append((protein,peptide))
    metadata=torch.tensor(metadata,device=args.device)
    for module in model.modules():
        if isinstance(module,nn.Dropout):module.p=args.dropout
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,weight_decay=args.weight_decay)
    best, step, history = -1, 0, []
    stale_epochs=0
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses={key:0. for key in ("fusion","auxiliary","nce","js","total","alpha")}
        batches=0
        for esm, evo, y, groups in loaders["train"]:
            step += 1
            optimizer.zero_grad()
            logits, a, b = model(esm.to(args.device), evo.to(args.device))
            target=y.to(args.device)
            fusion_loss=F.binary_cross_entropy_with_logits(logits,target)
            auxiliary=fusion_loss.new_zeros(())
            js=fusion_loss.new_zeros(())
            nce=fusion_loss.new_zeros(())
            if args.aux_weight>0:
                pa=model.esm_head(a).squeeze(-1);pb=model.evo_head(b).squeeze(-1)
                auxiliary=.5*(F.binary_cross_entropy_with_logits(pa,target)+F.binary_cross_entropy_with_logits(pb,target))
                js=js_consistency(pa,pb)
            if args.mode!="none" and args.alignment in ("nce","hybrid"):
                za=model.project_a(a) if args.project_alignment else a
                zb=model.project_b(b) if args.project_alignment else b
                if args.mask_related_negatives:
                    nce=projected_loss(za,zb,groups.to(args.device),metadata[groups.to(args.device)],args.temperature)
                else:
                    nce=alignment_loss(za,zb,args.temperature,groups.to(args.device))
            alpha=alignment_weight(args.mode,step,args.alpha,len(loaders["train"]),args.schedule_unit)
            if args.controlled_schedule and args.mode!="none":
                alpha=schedule(step,args.epochs*len(loaders["train"]),len(loaders["train"]),args.alpha,args.warmup_epochs)
            task=fusion_loss+args.aux_weight*auxiliary
            loss=joint_objective(task,nce,js,args.alignment,alpha)
            for key,value in (("fusion",fusion_loss),("auxiliary",auxiliary),("nce",nce),
                              ("js",js),("total",loss),("alpha",alpha)):
                losses[key]+=float(value.detach()) if torch.is_tensor(value) else value
            batches+=1
            loss.backward()
            optimizer.step()
        val = evaluate(model, loaders["val"], args.device)
        history.append(dict(epoch=epoch,train_loss={k:v/batches for k,v in losses.items()}, **val))
        print(json.dumps(history[-1]), flush=True)
        if val[args.selection_metric] > best:
            stale_epochs=0
            best = val[args.selection_metric]
            best_epoch = epoch
            torch.save(dict(model=model.state_dict(), stats=stats, architecture=dict(name="LBEFuse",attention_prenorm=not args.legacy_attention,projection="linear_layernorm_gelu",width=args.width,esm_dim=args.dim,evo_dim=args.evo_dim or args.dim)), args.output / "best.pt")
        else:
            stale_epochs+=1
        if args.patience and stale_epochs>=args.patience:
            print("EARLY_STOP",epoch,flush=True)
            break
    result = dict(config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  best_epoch=best_epoch, validation=history)
    if "test" in loaders:
        model.load_state_dict(torch.load(args.output / "best.pt", map_location=args.device,
                                         weights_only=True)["model"])
        result["test"] = evaluate(model, loaders["test"], args.device, args.output/"test_predictions.npz")
    result["branch_metrics_interpretable"] = args.aux_weight>0
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

