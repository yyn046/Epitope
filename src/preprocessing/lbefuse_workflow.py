"""Run the original fixed train/test dataset through verified context windows."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import signal
import shutil
import time

import numpy as np
if __package__:
    from .msa_validation import restore_query
else:
    from msa_validation import restore_query


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def crop_msa(path, sequence, start, end):
    records, lines, name = [], [], None
    text = path.read_text().rstrip("\x00")
    if "\x00" in text:
        raise ValueError("internal binary MSA separator")
    for line in text.splitlines():
        if line.startswith(">"):
            if name is not None:
                records.append((name, "".join(lines)))
            name, lines = line, []
        elif line.strip():
            lines.append(line.strip())
    if name is not None:
        records.append((name, "".join(lines)))
    records = [(name, "".join(c for c in seq if not c.islower() and c!="."))
               for name,seq in records]
    query = records[0][1]
    positions = [i for i,c in enumerate(query) if c!="-"]
    if query.replace("-","") != sequence:
        raise ValueError("MSA query identity mismatch")
    output=[]
    for name,seq in records[:64]:
        if len(seq)!=len(query):
            raise ValueError("unaligned MSA")
        output.extend([name,"".join(seq[i] for i in positions[start:end])])
    return "\n".join(output)+"\n"


def plan(root, project, workers):
    root.mkdir(parents=True,exist_ok=True)
    sources={}
    for split in ("train","test"):
        for row in read(project/"data/original_split"/f"{split}_proteins.csv"):
            path=project/"run/seq"/row["protein_id"]/"msa.a3m"
            if path.exists(): sources.setdefault(row["sequence"],str(path))
    windows,samples={},[]
    for split in ("train","test"):
        proteins={r["protein_id"]:r["sequence"] for r in read(project/"data/original_split"/f"{split}_proteins.csv")}
        for row in read(project/"data/original_split"/f"{split}_peptides.csv"):
            sequence=proteins[row["protein_id"]]
            start,end=int(row["start"]),int(row["end"])
            width=max(512,end-start+128)
            left=max(0,min(start//384*384,len(sequence)-width))
            if end>left+width: left=max(0,min(start-64,len(sequence)-width))
            right=min(len(sequence),left+width)
            window=sequence[left:right]
            if window[start-left:end-left]!=row["peptide"]: raise ValueError(row)
            key=hashlib.sha256(window.encode()).hexdigest()
            windows.setdefault(key,dict(protein_id=key,sequence=window,full_sequence=sequence,
                                        start=left,end=right,source_msa=sources.get(sequence)))
            samples.append(dict(**row,split=split,window=key,window_start=left,
                                full_hash=hashlib.sha256(sequence.encode()).hexdigest()))
    items=sorted(windows.values(),key=lambda r:len(r["sequence"]))
    (root/"windows.json").write_text(json.dumps(items))
    write(root/"samples.csv",samples)
    for rank in range(workers):
        write(root/f"shard{rank}.csv",[dict(protein_id=r["protein_id"],sequence=r["sequence"])
                                    for r in items[rank::workers]])
    print(dict(samples=len(samples),windows=len(items)),flush=True)


def msa_worker(root, rank, workers):
    binary = os.environ.get("LBEFUSE_MMSEQS", "/opt/mmseqs-cuda/bin/mmseqs")
    database = os.environ.get("LBEFUSE_DB", "/mnt/lvm_data/download/uniref90/uniref90_db_complete_pad")
    items = json.loads((root/"windows.json").read_text())[rank::workers]
    pending = []
    for row in items:
        job = root/"msa"/row["protein_id"]
        job.mkdir(parents=True, exist_ok=True)
        destination = job/"msa.a3m"
        if destination.exists():
            crop_msa(destination, row["sequence"], 0, len(row["sequence"]))
            continue
        if row["source_msa"]:
            try:
                text = crop_msa(Path(row["source_msa"]), row["full_sequence"], row["start"], row["end"])
                destination.write_text(text)
            except (ValueError, IndexError):
                pass
        if not destination.exists():
            pending.append(row)
    if not pending:
        return
    batch = root/f"msa_batch_{rank}"
    batch.mkdir(exist_ok=True)
    query = batch/"query.fasta"
    query.write_text("".join(">"+r["protein_id"]+"\n"+r["sequence"]+"\n" for r in pending))
    commands = [
        [binary,"createdb",str(query),str(batch/"query")],
        [binary,"search",str(batch/"query"),database,str(batch/"result"),str(batch/"tmp"),
         "--gpu","1","--threads","2","--max-seqs","64","-e","1e-6"],
        [binary,"result2msa",str(batch/"query"),database,str(batch/"result"),str(batch/"raw.a3m"),
         "--msa-format-mode","5","--threads","2"]]
    with (batch/"search.log").open("w") as log:
        for command in commands:
            subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT)
    lookup = {r["protein_id"]:r for r in pending}
    with (batch/"raw.a3m").open("rb") as raw, (batch/"raw.a3m.index").open() as index:
        for line in index:
            _,offset,length = map(int,line.split()[:3])
            raw.seek(offset)
            record = raw.read(length).rstrip(b"\x00").decode()
            key = record.splitlines()[0].lstrip(">").split()[0]
            if key not in lookup:
                raise ValueError(f"unexpected query in MSA output: {key}")
            target = root/"msa"/key/"msa.a3m"
            record = restore_query(record, lookup[key]["sequence"])
            temporary = target.with_suffix(".pending")
            temporary.write_text(record)
            crop_msa(temporary, lookup[key]["sequence"], 0, len(lookup[key]["sequence"]))
            temporary.replace(target)
            crop_msa(target, lookup[key]["sequence"], 0, len(lookup[key]["sequence"]))
    missing = [r["protein_id"] for r in pending if not (root/"msa"/r["protein_id"]/"msa.a3m").exists()]
    if missing:
        raise ValueError(f"missing MSA records: {len(missing)}")



def worker(root,project,rank,workers):
    msa_worker(root,rank,workers)
    script = Path(__file__).resolve().parent
    common=["--proteins",str(root/f"shard{rank}.csv"),"--device","cuda:0"]
    subprocess.run([sys.executable,str(script/"lbefuse_extract_esm.py"),*common,
        "--model",str(project/"models/esm2_t33_650M_UR50D"),"--output",str(root/"esm")],check=True)
    subprocess.run([sys.executable,str(script/"lbefuse_extract_openfold.py"),*common,
        "--msa-dir",str(root/"msa"),"--weights","/mnt/lvm_data/download/params/params_model_1.npz",
        "--openfold",str(project/"openfold"),"--output",str(root/"evo")],check=True)


def assemble(root):
    samples=read(root/"samples.csv")
    groups=sorted({r["full_hash"] for r in samples if r["split"]=="train"})
    source_training_hashes=set(groups)
    rng=np.random.default_rng(42);rng.shuffle(groups)
    val=set(groups[:max(1,round(.2*len(groups)))])
    outputs={name:[] for name in ("train","val","test")}
    for row in samples:
        if row["split"]=="test" and row["full_hash"] in source_training_hashes:
            continue
        start=int(row["start"])-int(row["window_start"])
        end=int(row["end"])-int(row["window_start"])
        vectors=[]
        for name,dim in (("esm",1280),("evo",384)):
            array=np.load(root/name/(row["window"]+".npy"),allow_pickle=False)
            if array.ndim!=2 or array.shape[1]!=dim or end>len(array) or not np.isfinite(array).all():
                raise ValueError(f"bad features: {row['window']}")
            vectors.append(json.dumps(array[start:end].mean(0).tolist()))
        split=row["split"]
        if split=="train" and row["full_hash"] in val: split="val"
        outputs[split].append(dict(protein_id=row["full_hash"],start=row["start"],end=row["end"],
            peptide=row["peptide"],label=row["label"],original_id=row["protein_id"],
            esm_vector=vectors[0],af256_vector=vectors[1]))
    for split,rows in outputs.items(): write(root/(split+".csv"),rows)
    print({name:len(rows) for name,rows in outputs.items()},flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("run","worker","plan","assemble"))
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--project",type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--rank",type=int,default=0)
    args=parser.parse_args()
    if args.action=="plan": return plan(args.root,args.project,args.workers)
    if args.action=="worker": return worker(args.root,args.project,args.rank,args.workers)
    if args.action=="assemble": return assemble(args.root)
    import fcntl
    lock=(args.root/"extraction.lock").open("a")
    print("waiting for any active prefetch to finish",flush=True)
    fcntl.flock(lock,fcntl.LOCK_EX)
    runtime=args.root/"runtime_config.json"
    if runtime.exists():
        args.workers=int(json.loads(runtime.read_text())["feature_workers"])
    if not 1<=args.workers<=6:raise ValueError("feature_workers must be 1..6")
    plan(args.root,args.project,args.workers)
    processes=[]
    for rank in range(args.workers):
        log=(args.root/f"worker{rank}.log").open("a")
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(rank),OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2")
        processes.append(subprocess.Popen([sys.executable,__file__,"worker","--root",str(args.root),
            "--workers",str(args.workers),"--rank",str(rank),"--project",str(args.project)],
            stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True))
        log.close()
    while any(p.poll() is None for p in processes):
        if any(p.poll() not in (None,0) for p in processes):
            for p in processes:
                if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
            for p in processes:p.wait()
            raise RuntimeError("worker failed; review logs before resuming")
        time.sleep(10)
    if any(p.returncode for p in processes): raise RuntimeError("worker failed")
    assemble(args.root)



if __name__=="__main__":main()

