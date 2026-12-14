"""FP32 reference using canonical GGUF weights and independent dense tile expansion."""
import argparse
import json
from pathlib import Path
import zlib
import numpy as np
from weights import directory

def half(b):
    return np.ascontiguousarray(b).view("<f2").astype(np.float32)

def decode(raw, kind):
    if kind == 0:
        return raw.view("<f4").ravel()
    if kind == 2:
        b = raw.reshape(-1,18)
        nib = b[:,2:]
        return ((np.concatenate([nib & 15,nib >> 4],axis=1).astype(np.float32)-8)*half(b[:,:2])).ravel()
    if kind == 10:
        b = raw.reshape(-1,84)
        p = b[:,16:80].reshape(-1,2,1,32)
        q = ((p >> np.array([0,2,4,6],np.uint8)[None,None,:,None]) & 3).reshape(-1,16,16)
        s = b[:,:16]
        return ((q*(s & 15)[:,:,None])*half(b[:,80:82])[:,:,None] -
                (s >> 4)[:,:,None]*half(b[:,82:84])[:,:,None]).ravel()
    raise ValueError(kind)

def expand(data,rows,cols):
    tile = np.frombuffer(data,np.uint8).reshape(rows//32,cols//256,8,336)
    factors = half(tile[...,320:]).reshape(rows//32,cols//256,2,32)
    sc = tile[...,256:320].reshape(rows//32,cols//256,8,2,32)
    d = factors[:,:,0,None,None,:]*(sc & 15)
    m = factors[:,:,1,None,None,:]*(sc >> 4)
    packed = tile[...,:256].reshape(rows//32,cols//256,8,2,32,1,4)
    shift = np.array([0,2,4,6],np.uint8).reshape(4,1)
    q = ((packed >> shift) & 3).reshape(*sc.shape,16)
    return (q*d[...,None]+m[...,None]).transpose(0,4,1,2,3,5).reshape(rows,cols)

def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-80,80)))

def silu(x):
    return x*sigmoid(x)

def rms(x):
    return x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+1e-6)

def first_layer(file, token):
    index = directory(file)
    def tensor(key, row=None):
        shape,kind,offset = index[key]
        unit,size = {0:(1,4),2:(32,18),10:(256,84)}[kind]
        count = int(np.prod(shape)) if row is None else shape[0]
        file.seek(offset+(0 if row is None else row*count//unit*size))
        raw=np.frombuffer(file.read(count//unit*size),np.uint8)
        return decode(raw,kind).reshape(tuple(reversed(shape)) if row is None else (-1,))
    def weight(name):
        return tensor("blk.0."+name+".weight")
    def mix(h,part):
        v=(rms(h)*weight(part+"_norm").reshape(4,-1)).ravel()
        gate=weight(part+"_up") @ silu((weight(part+"_down") @ v)*0.25)
        inj=2*sigmoid((weight(part+"_inject") @ v)*0.25)
        return (v*sigmoid(gate)).reshape(4,-1).mean(axis=0),inj[:,None]
    h=np.tile(tensor("token_embd.weight",token),(4,1))
    x,inj=mix(h,"hc_attn")
    first=silu((weight("attn_qkv") @ x)*weight("ssm_conv1d")[:,-1])
    q,k,v=np.split(first,[2048,4096])
    def heads(vec):
        mat=vec.reshape(16,128)
        return np.tile(mat/np.maximum(np.linalg.norm(mat,axis=1,keepdims=True),1e-6),(2,1))
    strength=(heads(q)*heads(k)).sum(axis=1)/np.sqrt(np.float32(128))
    beta=sigmoid(weight("ssm_beta") @ x)
    recur=v.reshape(32,128)*(strength*beta)[:,None]
    gated=rms(recur)*weight("ssm_norm")*sigmoid(weight("attn_gate") @ x).reshape(32,128)
    h=h+inj*(weight("ssm_out") @ gated.ravel())
    x,_=mix(h,"hc_ffn")
    logits=weight("ffn_gate_inp") @ x
    ids=np.argsort(-logits)[:8]
    p=np.exp(logits[ids]-logits[ids[0]])
    return x,ids,p/p.sum()

def fixture(root,out):
    out.mkdir(exist_ok=True,parents=True)
    with (root/"models/qwen4-les-hexagon.gguf").open("rb") as f:
        x,ids,prob=first_layer(f,248045)
    # Alternate resident hits, partial replacements, and unrelated routes.
    shifted=(ids+101)%256
    extra=[int(v) for v in shifted if v not in ids]
    extra+= [j for j in range(256) if j not in ids and j not in extra]
    mixed=np.r_[ids[:4],extra[:4]]
    other=np.array(extra[4:12])
    sets=[ids,mixed,other]
    schedule=[0,0,0,1,1,2,2,0]*4
    x.astype("<f4").tofile(out/"input.f32")
    manifest=json.loads((root/"experts-htp-tiled/manifest.json").read_text())
    crc=manifest["hexagon_conversion"]["expert_checksums"]["layer_000.bin"]["crc32"]
    with (root/"experts-htp-tiled/layer_000.bin").open("rb") as f:
        cache={}
        for expert in np.unique(sets):
            f.seek(int(expert)*1032192)
            raw=f.read(1032192)
            assert zlib.crc32(raw)==crc[expert]
            g,u,d=[expand(raw[i*344064:(i+1)*344064],*shape) for i,shape in enumerate([(512,2048),(512,2048),(2048,512)])]
            cache[expert]=d @ (silu(g @ x)*(u @ x))
    lines=[]
    for step,which in enumerate(schedule):
        choices=sets[which]
        lines.append(" ".join(f"{e} {p:.9g}" for e,p in zip(choices,prob)))
        (prob @ np.stack([cache[e] for e in choices])).astype("<f4").tofile(out/f"ref-{step:04d}.f32")
    (out/"routes.txt").write_text("\n".join(lines)+"\n",encoding="ascii")
    print("first token expert IDs",ids,"probabilities",prob)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("weights",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    fixture(a.weights,a.out)
