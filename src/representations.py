"""Extracción de representaciones y kNN con un voto por grupo de duplicados."""
import argparse
from pathlib import Path
import numpy as np
from src.common import load_data
from src.data_split import LABELS

def normalize(x):
    x=np.asarray(x,dtype=np.float32)
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)

def grouped_index(vectors,labels,groups):
    groups,inv=np.unique(groups,return_inverse=True);vectors=normalize(vectors)
    grouped=np.zeros((len(groups),vectors.shape[1]),np.float32);np.add.at(grouped,inv,vectors)
    grouped/=np.bincount(inv)[:,None];target=np.zeros((len(groups),labels.shape[1]),bool)
    np.logical_or.at(target,inv,np.asarray(labels,bool))
    return normalize(grouped),target,groups

def neighbor_probabilities(train_vectors,train_labels,train_groups,query,k=3,temperature=.1):
    index,target,_=grouped_index(train_vectors,train_labels,train_groups)
    if not 0<k<=len(index) or temperature<=0:raise ValueError('k/temperatura inválidos')
    result=[]
    for off in range(0,len(query),128):
        sim=normalize(query[off:off+128])@index.T
        neighbors=np.argsort(-sim,axis=1,kind='stable')[:,:k]
        values=np.take_along_axis(sim,neighbors,axis=1);weights=np.exp((values-values.max(1,keepdims=True))/temperature);weights/=weights.sum(1,keepdims=True)
        result.append((target[neighbors]*weights[:,:,None]).sum(1))
    return np.concatenate(result)

def extract(args):
    import torch
    from transformers import AutoModel,AutoTokenizer
    data=load_data();part=data[args.partition]
    if args.adapter:
        from adapters import AutoAdapterModel
        model=AutoAdapterModel.from_pretrained(args.model);model.load_adapter(args.adapter,load_as='classification',set_active=True)
    else:model=AutoModel.from_pretrained(args.model)
    tok=AutoTokenizer.from_pretrained(args.model);device='cuda' if torch.cuda.is_available() else 'cpu';model.to(device).eval();vectors=[]
    texts=(part['frame'].titles+'\n\n'+part['frame'].summaries).tolist()
    with torch.inference_mode():
        for off in range(0,len(texts),args.batch_size):
            batch=tok(texts[off:off+args.batch_size],padding=True,truncation=True,max_length=512,return_tensors='pt');batch={k:v.to(device) for k,v in batch.items()};out=model(**batch)
            if args.pooling=='pooler':v=out.pooler_output
            elif args.pooling=='cls':v=out.last_hidden_state[:,0]
            else:m=batch['attention_mask'].unsqueeze(-1).float();v=(out.last_hidden_state.float()*m).sum(1)/m.sum(1)
            vectors.append(v.float().cpu().numpy())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output,embeddings=normalize(np.concatenate(vectors)),labels=part['labels'],row_ids=part['row_ids'],groups=part['groups'],label_order=LABELS)

def knn(args):
    train=np.load(args.train);query=np.load(args.query)
    if 'groups' in query:assert not set(train['groups'])&set(query['groups'])
    scores=neighbor_probabilities(train['embeddings'],train['labels'],train['groups'],query['embeddings'],args.k,args.temperature)
    if args.classifier:
        c=np.load(args.classifier);np.testing.assert_array_equal(c['row_ids'],query['row_ids']);assert 0<=args.alpha<=1
        scores=(1-args.alpha)*c['probabilities']+args.alpha*scores
    out={'probabilities':scores,'row_ids':query['row_ids'],'label_order':np.array(LABELS)}
    if 'labels' in query:out['labels']=query['labels']
    args.output.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(args.output,**out)

def linear(args):
    from sklearn.linear_model import LogisticRegression
    train=np.load(args.train);query=np.load(args.query);y=train['labels'];support=y.sum(0);weight=np.sqrt((len(y)-support)/support).clip(1,10);scores=[];coef=[];bias=[]
    for j in range(28):
        m=LogisticRegression(C=args.C,solver='liblinear',max_iter=2000,class_weight={0:1.,1:float(weight[j])},random_state=42).fit(train['embeddings'],y[:,j]);scores.append(m.predict_proba(query['embeddings'])[:,1]);coef.append(m.coef_[0]);bias.append(m.intercept_[0])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    d={'probabilities':np.stack(scores,1),'row_ids':query['row_ids'],'label_order':np.array(LABELS)}
    if 'labels' in query:d['labels']=query['labels']
    np.savez_compressed(args.output,**d);np.savez_compressed(args.output.with_name(args.output.stem+'_linear_heads.npz'),coefficients=np.stack(coef),intercepts=np.array(bias),positive_weights=weight)

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='command',required=True)
    q=s.add_parser('extract');q.add_argument('--model',required=True);q.add_argument('--adapter');q.add_argument('--partition',choices=['train','validation','holdout'],required=True);q.add_argument('--pooling',choices=['pooler','cls','mean'],default='pooler');q.add_argument('--batch-size',type=int,default=16);q.set_defaults(fn=extract)
    for name,fn in [('knn',knn),('linear',linear)]:
        q=s.add_parser(name);q.add_argument('--train',type=Path,required=True);q.add_argument('--query',type=Path,required=True);q.set_defaults(fn=fn)
    q=s.choices['knn'];q.add_argument('--k',type=int,default=3);q.add_argument('--temperature',type=float,default=.1);q.add_argument('--alpha',type=float,default=.4);q.add_argument('--classifier',type=Path)
    s.choices['linear'].add_argument('--C',type=float,default=1.)
    for q in s.choices.values():q.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.fn(a)
if __name__=='__main__':main()
