# Construit le paquet « voix douce v2 » d'Hibiyori à partir de Kokoro v1.0 (Apache 2.0) en pleine précision.
import onnx, numpy as np, sys, os, shutil, zipfile
from onnx import numpy_helper, helper, TensorProto
src, out = sys.argv[1], sys.argv[2]          # dossier kokoro-multi-lang-v1_0, dossier de sortie
KEEP = [2,3,16,21,26,28,29,30,31,33,35,36,42,43]
DICTS = {'en_dict','fr_dict','es_dict','it_dict','pt_dict','hi_dict'}
os.makedirs(out, exist_ok=True)
m = onnx.load(os.path.join(src,'model.onnx'))
cons = {}
for n in m.graph.node:
    for x in n.input: cons.setdefault(x,[]).append(n.op_type)
newinit=[]; nodes=[]
for t in m.graph.initializer:
    a = numpy_helper.to_array(t); users = cons.get(t.name,[])
    if a.dtype==np.float32 and a.size>=4096 and users and all(u in ('Conv','ConvTranspose') for u in users):
        ax = 1 if users[0]=='ConvTranspose' else 0
        red = tuple(i for i in range(a.ndim) if i!=ax)
        sc = (np.abs(a).max(axis=red)/127.0).astype(np.float32); sc[sc==0]=1e-8
        shp=[1]*a.ndim; shp[ax]=-1
        q = np.clip(np.round(a/sc.reshape(shp)),-127,127).astype(np.int8)
        newinit += [numpy_helper.from_array(q,t.name+'_q'), numpy_helper.from_array(sc,t.name+'_s'), numpy_helper.from_array(np.zeros(sc.shape,np.int8),t.name+'_z')]
        nodes.append(helper.make_node('DequantizeLinear',[t.name+'_q',t.name+'_s',t.name+'_z'],[t.name],axis=ax,name=t.name+'_dq'))
    elif a.dtype==np.float32 and a.size>=4096:
        newinit.append(numpy_helper.from_array(a.astype(np.float16),t.name+'_h'))
        nodes.append(helper.make_node('Cast',[t.name+'_h'],[t.name],to=TensorProto.FLOAT,name=t.name+'_c'))
    else: newinit.append(t)
del m.graph.initializer[:]; m.graph.initializer.extend(newinit)
old=list(m.graph.node); del m.graph.node[:]; m.graph.node.extend(nodes+old)
meta = {p.key:p.value for p in m.metadata_props}
names = meta['speaker_names'].split(',')
kn = [names[i] for i in KEEP]
meta['n_speakers'] = str(len(KEEP)); meta['speaker_names'] = ','.join(kn)
meta['id2speaker'] = ','.join(f'{i}->{n}' for i,n in enumerate(kn)); meta['speaker2id'] = ','.join(f'{n}->{i}' for i,n in enumerate(kn))
meta['comment'] = 'Hibiyori voix douce v2: Kokoro v1.0, convolutions int8 (poids seulement), reste en fp16, 14 voix.'
del m.metadata_props[:]
for k,v in meta.items(): m.metadata_props.add(key=k, value=v)
onnx.save(m, os.path.join(out,'model.onnx'))
v = np.fromfile(os.path.join(src,'voices.bin'), dtype=np.float32).reshape(len(names), -1)
v[KEEP].astype(np.float32).tofile(os.path.join(out,'voices.bin'))
for f in ('tokens.txt','lexicon-us-en.txt','LICENSE'): shutil.copy(os.path.join(src,f), os.path.join(out,f))
es = os.path.join(src,'espeak-ng-data')
def ign(d, files): return [f for f in files if d==es and f.endswith('_dict') and f not in DICTS]
shutil.copytree(es, os.path.join(out,'espeak-ng-data'), ignore=ign, dirs_exist_ok=True)
open(os.path.join(out,'v2'),'w').write('2\n')
print('voix gardées', kn)
