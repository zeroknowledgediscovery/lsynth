"""Generate categorical GSS replicas; blanks are modeled as response categories."""
from pathlib import Path
import hashlib, json, pickle, random
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'gss_synthetic'
SEED = 2026


def chow_liu(data, rows, output_dir=OUT, sample_seed=None):
    """Maximum-MI spanning tree with CART conditionals using additional predecessors.

    Hybrid: the Chow–Liu parent is always included, with up to seven additional
    earlier variables ranked by mutual information. CART captures interactions;
    probabilities are sampled, rather than selecting the most likely class.
    """
    rng = np.random.default_rng(SEED if sample_seed is None else sample_seed)
    vocab = [np.unique(data[c]) for c in data]
    x = np.column_stack([np.searchsorted(v, data[c]) for c,v in zip(data,vocab)])
    n,d=x.shape
    sizes=np.array([len(v) for v in vocab])
    entropy=np.array([-np.sum((p:=np.bincount(x[:,j])/n)*np.log(np.maximum(p,1e-300))) for j in range(d)])
    mi=np.zeros((d,d))
    for j in range(d):
        for k in range(j):
            counts=np.bincount(x[:,j]*sizes[k]+x[:,k],minlength=int(sizes[j]*sizes[k]))
            p=counts[counts>0]/n
            mi[j,k]=mi[k,j]=max(0,entropy[j]+entropy[k]+np.sum(p*np.log(p)))
        if j%100==0: print('MI column',j,flush=True)
    # Dense Prim maximum spanning tree, stable tie breaking.
    root=int(entropy.argmax()); visited=np.zeros(d,bool); best=np.full(d,-np.inf)
    best[root]=0; parent=np.full(d,-1); order=[]
    for _ in range(d):
        j=int(np.argmax(np.where(visited,-np.inf,best))); visited[j]=True; order.append(j)
        improve=(~visited)&(mi[j]>best); best[improve]=mi[j,improve]; parent[improve]=j
    y=np.empty((rows,d),dtype=int); models=[]
    for pos,j in enumerate(order):
        if pos==0 or sizes[j]==1:
            y[:,j]=rng.choice(x[:,j],rows); predictors=[]
        else:
            previous=np.array(order[:pos]); ranked=previous[np.argsort(-mi[j,previous],kind='stable')]
            predictors=[int(parent[j])]+[int(k) for k in ranked if k!=parent[j]][:7]
            model=DecisionTreeClassifier(max_depth=8,min_samples_leaf=10,random_state=SEED+j)
            model.fit(x[:,predictors],x[:,j]); p=model.predict_proba(y[:,predictors])
            draw=(rng.random(rows)[:,None]>p.cumsum(axis=1)).sum(axis=1)
            y[:,j]=model.classes_[np.minimum(draw,p.shape[1]-1)]
        models.append({'column':str(data.columns[j]),'parent':None if parent[j]<0 else str(data.columns[parent[j]]),'predictors':[str(data.columns[k]) for k in predictors]})
    (output_dir/'chow_liu_structure.json').write_text(json.dumps(models,indent=2)+'\n')
    return pd.DataFrame({c:v[y[:,j]] for j,(c,v) in enumerate(zip(data,vocab))})

def ctab(data,rows,epochs,checkpoint=None,resume=False):
    import torch
    from vendor.ctab_gan.ctabgan_synthesizer import CTABGANSynthesizer
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.set_num_threads(2)
    # Upstream expects label-encoded categories, as supplied by its DataPrep.
    vocab=[np.unique(data[c]) for c in data]
    encoded=pd.DataFrame({c:np.searchsorted(v,data[c]) for c,v in zip(data,vocab)})
    signature=hashlib.sha256(data.to_csv(index=False).encode()).hexdigest()
    if resume:
        if checkpoint is None: raise ValueError('--resume requires --checkpoint')
        with checkpoint.open('rb') as handle: saved=pickle.load(handle)
        if saved['signature']!=signature or saved['epochs']!=epochs:
            raise ValueError('Checkpoint does not match source and epochs')
        model=saved['model']
    else:
        model=CTABGANSynthesizer(epochs=epochs,batch_size=256,num_channels=4)
        model.fit(encoded,categorical=list(range(data.shape[1])),type={})
        if checkpoint is not None:
            checkpoint.parent.mkdir(parents=True,exist_ok=True)
            with checkpoint.open('wb') as handle:
                pickle.dump({'signature':signature,'epochs':epochs,'model':model},handle)
    with torch.no_grad(): sample=model.sample(rows).astype(int)
    return pd.DataFrame({c:v[sample[:,j]] for j,(c,v) in enumerate(zip(data,vocab))})
