import numpy as np, sys, itertools
def s2l(c): c=np.asarray(c); return np.where(c<=0.04045,c/12.92,((c+0.055)/1.055)**2.4)
def hex2lin(h): return s2l(np.array([int(h[i:i+2],16)/255 for i in (1,3,5)]))
def oklab(l):
    M1=np.array([[0.4122214708,0.5363325363,0.0514459929],[0.2119034982,0.6806995451,0.1073969566],[0.0883024619,0.2817188376,0.6299787005]])
    lms=np.cbrt(M1@l)
    M2=np.array([[0.2104542553,0.7936177850,-0.0040720468],[1.9779984951,-2.4285922050,0.4505937099],[0.0259040371,0.7827717662,-0.8086757660]])
    return M2@lms
# Machado 2009 severity 1.0
CVD={'prot':np.array([[0.152286,1.052583,-0.204868],[0.114503,0.786281,0.099216],[-0.003882,-0.048116,1.051998]]),
     'deut':np.array([[0.367322,0.860646,-0.227968],[0.280085,0.672501,0.047413],[-0.011820,0.042940,0.968881]]),
     'trit':np.array([[1.255528,-0.076749,-0.178779],[-0.078411,0.930809,0.147602],[0.004733,0.691367,0.303900]])}
def lum(l): return 0.2126*l[0]+0.7152*l[1]+0.0722*l[2]
cols=sys.argv[1].split(','); surf=sys.argv[2] if len(sys.argv)>2 else '#ffffff'
L=[hex2lin(c) for c in cols]
for c,l in zip(cols,L):
    lab=oklab(l); s=lum(hex2lin(surf)); y=lum(l)
    print(c,'L=%.2f C=%.3f contrast=%.2f'%(lab[0],np.hypot(lab[1],lab[2]),(max(y,s)+.05)/(min(y,s)+.05)))
for i,j in itertools.combinations(range(len(cols)),2):
    n=100*np.linalg.norm(oklab(L[i])-oklab(L[j]))
    cv=min(100*np.linalg.norm(oklab(np.clip(M@L[i],0,1))-oklab(np.clip(M@L[j],0,1))) for M in CVD.values())
    print(cols[i],cols[j],'normal=%.1f cvd_min=%.1f %s'%(n,cv,'OK' if n>=15 and cv>=8 else ('WARN' if cv>=6 and n>=15 else 'FAIL')))
