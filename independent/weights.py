"""Read the GGUF v3 tensor directory without loading tensor or tokenizer data."""
import struct

SIZES = {0:1, 1:1, 2:2, 3:2, 4:4, 5:4, 6:4, 7:1, 10:8, 11:8, 12:8}

def directory(file, metadata=None):
    def num(fmt):
        return struct.unpack("<"+fmt, file.read(struct.calcsize("<"+fmt)))[0]
    def string():
        return file.read(num("Q")).decode("utf-8")
    def skip(kind, count=1):
        if kind in SIZES:
            file.seek(SIZES[kind]*count, 1)
        elif kind == 8:
            for _ in range(count):
                file.seek(num("Q"), 1)
        elif kind == 9:
            for _ in range(count):
                skip(num("I"), num("Q"))
        else:
            raise ValueError(f"unknown GGUF field type {kind}")
    if file.read(4) != b"GGUF" or num("I") != 3:
        raise ValueError("expected GGUF v3")
    tensors, fields = num("Q"), num("Q")
    alignment = 32
    for _ in range(fields):
        key, kind = string(), num("I")
        if metadata is not None and key.startswith(("qwen4exp.","dflash.")) and kind not in (8,):
            fmts = {0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
            if kind == 9:
                elem, count = num("I"), num("Q")
                metadata[key] = [num(fmts[elem]) for _ in range(count)]
            else:
                metadata[key] = num(fmts[kind])
        elif key == "general.alignment" and kind == 4:
            alignment = num("I")
        else:
            skip(kind)
    entries = {}
    for _ in range(tensors):
        key = string()
        shape = tuple(num("Q") for _ in range(num("I")))
        entries[key] = (shape, num("I"), num("Q"))
    start = (file.tell()+alignment-1)//alignment*alignment
    return {k:(s,t,start+o) for k,(s,t,o) in entries.items()}
