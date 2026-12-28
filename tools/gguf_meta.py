#!/usr/bin/env python3
"""Minimal GGUF metadata dumper (no deps). usage: gguf_meta.py file.gguf [key-regex]"""
import struct, sys, re
T = {0:'<B',1:'<b',2:'<H',3:'<h',4:'<I',5:'<i',6:'<f',7:'<?',10:'<Q',11:'<q',12:'<d'}
def rd(f, t):
    if t == 8:
        n = struct.unpack('<Q', f.read(8))[0]; return f.read(n).decode('utf8', 'replace')
    if t == 9:
        et = struct.unpack('<I', f.read(4))[0]; n = struct.unpack('<Q', f.read(8))[0]
        return [rd(f, et) for _ in range(n)]
    fmt = T[t]; return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
def main():
    p = sys.argv[1]; pat = re.compile(sys.argv[2]) if len(sys.argv) > 2 else None
    with open(p, 'rb') as f:
        assert f.read(4) == b'GGUF'
        ver = struct.unpack('<I', f.read(4))[0]; nt = struct.unpack('<Q', f.read(8))[0]; nk = struct.unpack('<Q', f.read(8))[0]
        print(f"gguf_version={ver} tensors={nt} kv={nk}")
        for _ in range(nk):
            n = struct.unpack('<Q', f.read(8))[0]; k = f.read(n).decode()
            t = struct.unpack('<I', f.read(4))[0]; v = rd(f, t)
            if isinstance(v, list) and len(v) > 12: v = f"[{len(v)} items] {v[:6]}..."
            elif isinstance(v, str) and len(v) > 120: v = v[:120] + '...'
            if not pat or pat.search(k): print(f"{k} = {v}")
main()
