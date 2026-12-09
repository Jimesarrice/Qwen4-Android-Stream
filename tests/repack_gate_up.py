"""Repack the first eight IQ2_S layers of the Qwen4 two-shard model without requantizing."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "AndroidAIHarness/references/BigMoeOnEdge/third_party/llama.cpp/gguf-py"))
from gguf import GGUFReader


def repack(src, out):
    paths = sorted(src.glob("*-of-00002.gguf"))
    if len(paths) != 2:
        raise ValueError("Expected the two Qwen4 shards")
    readers = [GGUFReader(str(p)) for p in paths]
    if readers[0].fields["general.architecture"].contents() != "qwen4exp":
        raise ValueError("Expected qwen4exp")
    for i, r in enumerate(readers):
        if (r.byte_order != "I" or sys.byteorder != "little"
                or r.fields["split.no"].contents() != i or r.fields["split.count"].contents() != 2):
            raise ValueError("Expected little-endian shards in split order")
    if [t.name for t in readers[1].tensors] != ["per_layer_token_embd.weight"]:
        raise ValueError("Expected a dedicated PLE second shard")
    total = sum(len(r.tensors) for r in readers)
    first = {t.name:t for t in readers[0].tensors}
    pairs, omit = {}, set()
    for layer in range(8):
        gate, up = (first[f"blk.{layer}.ffn_{k}_exps.weight"] for k in ("gate","up"))
        if not all(t.tensor_type.name=="IQ2_S" and tuple(t.shape)==(2048,512,256) for t in (gate,up)):
            raise ValueError("Unexpected IQ2_S expert geometry")
        pairs[gate.name] = up
        omit.add(up.name)
    out.mkdir(parents=True, exist_ok=False)
    result = []
    for idx,(path,r) in enumerate(zip(paths,readers)):
        with path.open("rb") as f:
            header = bytearray(f.read(r.tensors[0].field.offset))
        field = r.fields["split.tensors.count"]
        if field.contents()!=total or field.parts[-1].nbytes!=4:
            raise ValueError("Invalid split metadata")
        pos = field.offset + sum(a.nbytes for a in field.parts[:-1])
        struct.pack_into("<I", header, pos, total-8)
        entries = []
        offset = 0
        for t in r.tensors:
            if t.name in omit:
                continue
            up = pairs.get(t.name)
            dims = list(map(int,t.shape))
            name = t.name
            if up is not None:
                name = name.replace("ffn_gate_", "ffn_gate_up_")
                dims[1] *= 2
            encoded = name.encode()
            header += struct.pack("<Q",len(encoded))+encoded+struct.pack("<I",len(dims))
            header += struct.pack("<"+"Q"*len(dims)+"IQ", *dims, int(t.tensor_type),offset)
            entries.append((name,t,up))
            size = t.n_bytes * (2 if up is not None else 1)
            offset += size + (-size)%r.alignment
        struct.pack_into("<Q",header,8,len(entries))
        header += bytes((-len(header))%r.alignment)
        dest = out/path.name
        digest = hashlib.sha256()
        with dest.open("xb") as f:
            def put(data):
                f.write(data)
                digest.update(data)
            put(header)
            for _,t,up in entries:
                if up is None:
                    for start in range(t.data_offset,t.data_offset+t.n_bytes,8<<20):
                        put(r.data[start:min(start+(8<<20),t.data_offset+t.n_bytes)])
                else:
                    for expert in range(256):
                        put(t.data[expert])
                        put(up.data[expert])
                put(bytes((-(t.n_bytes*(2 if up is not None else 1)))%r.alignment))
        rr=GGUFReader(str(dest))
        if len(rr.tensors)!=len(entries) or rr.fields["split.tensors.count"].contents()!=total-8:
            raise ValueError("Invalid generated tensor table")
        for tensor,(name,t,up) in zip(rr.tensors,entries):
            if tensor.name!=name or tensor.tensor_type!=t.tensor_type:
                raise ValueError(name)
            if up is None:
                if tuple(tensor.shape)!=tuple(t.shape):
                    raise ValueError(name)
                for i in range(0,t.n_bytes,8<<20):
                    n=min(8<<20,t.n_bytes-i)
                    if not (rr.data[tensor.data_offset+i:tensor.data_offset+i+n]==r.data[t.data_offset+i:t.data_offset+i+n]).all():
                        raise ValueError(name)
            else:
                if tuple(tensor.shape)!=(2048,1024,256):
                    raise ValueError(name)
                for e in range(256):
                    if not (tensor.data[e,:512]==t.data[e]).all() or not (tensor.data[e,512:]==up.data[e]).all():
                        raise ValueError(f"{name} expert {e}")
        result.append(dict(file=dest.name,sha256=digest.hexdigest(),bytes=dest.stat().st_size,tensors=len(entries)))
    (out/"layout.json").write_text(json.dumps(dict(fused_layers=list(range(8)),shards=result),indent=2)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("models",type=Path)
    ap.add_argument("output",type=Path)
    args=ap.parse_args()
    repack(args.models,args.output)
