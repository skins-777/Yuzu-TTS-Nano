# SPDX-License-Identifier: Apache-2.0
"""Compact interleaved rANS decoder for Yuzu Nano."""
import numpy as np
import json,lzma,struct
N=256

def unpack(path):
    raw=memoryview(path.read_bytes())
    if raw[:4]!=b'YZF2':
        raise ValueError('Unsupported voice')
    m,t=struct.unpack_from('<II',raw,4)
    table=json.loads(lzma.decompress(raw[12:12+m]))
    aux=lzma.decompress(raw[12+m:12+m+t])
    p=0
    bits=np.frombuffer(raw[12+m+t:],'<u2')
    state=bits[:2*N].view('<u4').copy()
    j=2*N
    data={}
    for name,shape,kind,*info in table:
        n=int(np.prod(shape))
        if kind=='f':
            w=np.frombuffer(aux,'<f2',n,p).astype('f')
            p+=2*n
        elif kind=='b':
            w=np.frombuffer(aux,'i1',n,p).astype('f')*info[0]
            p+=n
        else:
            r,c,groups=info
            scales=[]
            for size in [r,c]:
                top,step=np.frombuffer(aux,'<f4',2,p)
                p+=8
                scales.append(np.exp2(top-step*np.frombuffer(aux,'u1',size,p).astype('f')))
                p+=size
            w=np.empty(r*c,dtype='f')
            size=w.size//len(groups)
            for g,(low,counts) in enumerate(groups):
                freq=np.array(counts,dtype=np.uint32)
                start=np.cumsum(freq,dtype=np.uint32)-freq
                lut=np.repeat(np.arange(len(freq),dtype=np.int32),freq.astype(int))
                if len(lut)!=4096:
                    raise ValueError('Invalid frequency table')
                y=w[g*size:g*size+size]
                for i in range(0,size,N):
                    s=state[:size-i]
                    rem=s&4095
                    sym=lut[rem]
                    y[i:i+N]=sym+low
                    s[:]=freq[sym]*(s>>12)+rem-start[sym]
                    take=s<65536
                    end=j+int(take.sum())
                    s[take]=(s[take]<<16)|bits[j:end]
                    j=end
            w=w.reshape(r,c)*scales[0][:,None]*scales[1][None,:]
        data[name]=w.reshape(shape)
    if p!=len(aux) or j!=len(bits) or np.any(state!=65536):
        raise ValueError('Corrupt voice')
    return data
