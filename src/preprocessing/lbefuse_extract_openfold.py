"""Extract pretrained AlphaFold2 single representations from verified query/MSA pairs."""
import argparse, csv, hashlib, json, os, sys, tempfile, time, random
from pathlib import Path
import numpy as np
import torch

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("proteins","msa-dir","weights","openfold","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--limit",type=int)
    a=p.parse_args()
    sys.path.insert(0,str(a.openfold.resolve()))
    from openfold.config import model_config
    from openfold.model.model import AlphaFold
    from openfold.utils.import_weights import import_jax_weights_
    from openfold.data import data_pipeline,feature_pipeline,parsers
    config=model_config("model_1")
    config.data.predict.max_msa_clusters = 64
    config.data.common.max_extra_msa = 128
    config.globals.chunk_size = 128
    config.model.template.template_pair_stack.tune_chunk_size = False
    config.model.extra_msa.extra_msa_stack.tune_chunk_size = False
    config.model.evoformer_stack.tune_chunk_size = False
    config.globals.use_lma = True
    model=AlphaFold(config).eval().to(a.device)
    import_jax_weights_(model,str(a.weights),version="model_1")
    processor=feature_pipeline.FeaturePipeline(config.data)
    a.output.mkdir(parents=True,exist_ok=True)
    with a.proteins.open() as f:
        rows=list(csv.DictReader(f))
    for row in rows[:a.limit]:
        key,seq=row["protein_id"],row["sequence"].strip().upper()
        if Path(key).name!=key: raise ValueError(key)
        target=a.output/(key+".npy")
        if target.exists():
            cached = np.load(target, allow_pickle=False)
            if cached.shape != (len(seq), 384) or not np.isfinite(cached).all():
                raise ValueError(f"{key}: invalid cached Evoformer representation")
            continue
        msa_path=a.msa_dir/key/"msa.a3m"
        msa_text=msa_path.read_text().rstrip("\x00")
        if "\x00" in msa_text: raise ValueError(f"{key}: internal binary MSA separator")
        msa=parsers.parse_a3m(msa_text)
        if msa.sequences[0]!=seq:
            raise ValueError(f"{key}: MSA query differs from protein sequence")
        with tempfile.TemporaryDirectory() as temp:
            fasta=Path(temp)/"query.fasta"
            fasta.write_text(">"+key+"\n"+seq+"\n")
            clean_msa=Path(temp)/"alignments"
            clean_msa.mkdir()
            (clean_msa/"msa.a3m").write_text(msa_text)
            features=data_pipeline.DataPipeline(None).process_fasta(str(fasta),str(clean_msa))
        feature_seed=int(hashlib.sha256(seq.encode()).hexdigest()[:8],16) % (2**31-1)
        random.seed(feature_seed)
        np.random.seed(feature_seed)
        torch.manual_seed(feature_seed)
        processed=processor.process_features(features,mode="predict")
        batch={k:torch.as_tensor(v,device=a.device) for k,v in processed.items()}
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        began=time.perf_counter()
        retry_small_chunk=False
        try:
            with torch.inference_mode():
                result=model(batch)
        except torch.cuda.OutOfMemoryError:
            retry_small_chunk=True
        if retry_small_chunk:
            torch.cuda.empty_cache()
            model.globals.chunk_size=32
            print(key,"retrying with chunk_size=32 after OOM",flush=True)
            with torch.inference_mode():
                result=model(batch)
        torch.cuda.synchronize()
        single=result["single"].float().cpu().numpy()
        if single.ndim!=2 or single.shape[0]!=len(seq) or not np.isfinite(single).all():
            raise ValueError(f"{key}: invalid output")
        temporary = target.with_suffix(".pending")
        with temporary.open("wb") as f: np.save(f,single)
        temporary.replace(target)
        metadata=dict(protein_id=key,sequence_sha256=hashlib.sha256(seq.encode()).hexdigest(),
                      weights=str(a.weights),preset="model_1",msa=str(msa_path),
                      representation="single",shape=list(single.shape),templates=False,feature_seed=feature_seed,chunk_size=model.globals.chunk_size,auto_chunk_tuning=False)
        target.with_suffix(".json").write_text(json.dumps(metadata,indent=2))
        print(key,single.shape,"peak_GPU_GiB",round(torch.cuda.max_memory_allocated()/2**30,2),"seconds",round(time.perf_counter()-began,2),flush=True)
        del result, batch, processed, features, single
        torch.cuda.empty_cache()

if __name__=="__main__": main()

