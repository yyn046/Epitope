"""Validate MMseqs query normalization without changing original sample sequences."""
def restore_query(record, sequence):
    lines=record.rstrip("\x00").splitlines()
    if not lines or not lines[0].startswith(">"):
        raise ValueError("missing MSA query header")
    stop=next((i for i in range(1,len(lines)) if lines[i].startswith(">")),len(lines))
    query="".join(lines[1:stop])
    allowed={"B":"D","Z":"E","J":"L","U":"X","O":"X"}
    if len(query)!=len(sequence) or any(a!=b and allowed.get(a)!=b for a,b in zip(sequence,query)):
        raise ValueError("MSA query mismatch beyond known MMseqs normalization")
    return "\n".join([lines[0],sequence,*lines[stop:]])+"\n"

