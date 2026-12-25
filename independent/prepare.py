"""Write the small device index and tokenize the benchmark prompts on the host."""
from pathlib import Path
import json
import argparse
from tokenizers import Tokenizer
from weights import directory
from qwen4_codec import load_qwen4_codec

QUESTIONS = {
    "code": "Write a complete C++ program for binary search on a sorted vector of integers. Include the headers, the search function, and a main function that demonstrates a successful and an unsuccessful search. Use standard C++ and explain the running time after the code.",
    "compiler": "Explain how a compiler turns a simple loop into machine code, including parsing, optimization and register allocation. Use one example and show the steps in order so that a new student can follow the whole process with ease.",
}
def model_index(model, path):
    meta={}
    with model.open("rb") as f:
        tensors=directory(f,meta)
    required={"block_count":40,"embedding_length":2048,"expert_count":256,"expert_used_count":8,
              "ple.layers":[1],"hyper_connection.count":4,"full_attention_interval":4}
    if any(meta.get("qwen4exp."+key)!=value for key,value in required.items()):
        raise ValueError("unsupported target model")
    manifest=model.parent.parent/"experts-htp-tiled/manifest.json"
    layout=json.loads(manifest.read_text(encoding="utf8"))
    specs={"ffn_gate_exps":([2048,512,256],0),"ffn_up_exps":([2048,512,256],344064),
           "ffn_down_exps":([512,2048,256],688128)}
    if layout.get("backend_layout")!="hexagon-tiled-v1" or "expert_order" in layout:
        raise ValueError("unsupported expert layout")
    seen=set()
    for item in layout["entries"]:
        l,name=item["layer"],item["tensor_family"]
        if (name not in specs or not 0<=l<40 or (l,name) in seen or item["quant_type"]!="Q2_K"
            or (item["shape"],item["repacked_offset"])!=specs[name]
            or item["expert_stride"]!=1032192 or item["repacked_file"]!=f"layer_{l:03d}.bin"):
            raise ValueError("unexpected expert record")
        seen.add((l,name))
    if len(seen)!=120: raise ValueError("incomplete expert pack")
    with path.open("w") as f:
        print(model.stat().st_size,len(tensors),file=f)
        for name,(shape,kind,off) in tensors.items():
            cols,*rows=shape
            if len(rows)>1: raise ValueError(name)
            print(name,cols,rows[0] if rows else 1,kind,off,file=f)
        for key in ("layer_multipliers","head_offsets","head_vocab_sizes"):
            print(*meta["qwen4exp.ple."+key],file=f)
def prepare(model, tokenizer, out):
    from run import encode_question
    out.mkdir(parents=True,exist_ok=True)
    model_index(model,out/"index.txt")
    tok=load_qwen4_codec(tokenizer) or Tokenizer.from_file(str(tokenizer))
    for label,q in QUESTIONS.items():
        ids=encode_question(tok,q)
        print(label,len(ids))
        (out/(label+".ids")).write_text(" ".join(map(str,ids)))
def draft_index(model,path):
    from math import prod
    meta={}
    with model.open("rb") as f: data=directory(f,meta)
    if meta["dflash.block_size"]!=8 or meta["dflash.selector_top_k"]!=16:
        raise ValueError("unsupported draft configuration")
    with path.open("w") as f:
        print(model.stat().st_size,len(data),file=f)
        for name,(shape,kind,off) in data.items():
            print(name,shape[0],prod(shape[1:]),kind,off,file=f)
        print(*meta["dflash.target_layers"],file=f)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("model","tokenizer","out"): p.add_argument(key,type=Path)
    p.add_argument("--draft",type=Path)
    args=p.parse_args()
    if args.draft:
        args.out.mkdir(parents=True,exist_ok=True)
        draft_index(args.draft,args.out/"draft-index.txt")
    prepare(args.model,args.tokenizer,args.out)
