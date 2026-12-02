"""Calibración, ensembles, evaluación e importación/exportación de predicciones."""
import argparse,ast,json,zipfile,io
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold
from src.common import ROOT,write_json,load_data,sha
from src.data_split import LABELS,read_training_data
from src.thresholds import fit_fixed
from src.metrics import metrics

def read_scores(path):
    with np.load(path,allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
    assert d['probabilities'].shape==(len(d['row_ids']),28)
    assert len(np.unique(d['row_ids']))==len(d['row_ids'])
    assert np.isfinite(d['probabilities']).all() and ((d['probabilities']>=0)&(d['probabilities']<=1)).all()
    if 'label_order' in d:assert d['label_order'].tolist()==LABELS
    else:d['label_order']=np.array(LABELS)
    return d

def save_scores(path,d):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,**d)

def exact_mask(ids):
    frame=read_training_data(ROOT/'data/raw/dataset_train.csv').iloc[ids]
    return ~frame.duplicated(['titles','summaries','label_key']).to_numpy()

def calibrate(args):
    d=read_scores(args.predictions);data=load_data();v=data['validation'];assert np.array_equal(d['row_ids'],v['row_ids'])
    y=v['labels'];assert 'labels' not in d or np.array_equal(d['labels'],y)
    mask=exact_mask(d['row_ids']) if args.deduplicate else np.ones(len(y),bool)
    y=y[mask];p=d['probabilities'][mask];groups=v['groups'][mask]
    policy=json.loads((ROOT/'configs/threshold_policy.json').read_text());gt,lt,t=fit_fixed(y,p,policy);cf=np.zeros_like(y,bool)
    for cal,ev in GroupKFold(3).split(p,y,groups):
        assert not set(groups[cal])&set(groups[ev]);_,_,ft=fit_fixed(y[cal],p[cal],policy);cf[ev]=p[ev]>=ft
    write_json(args.output,{'label_order':LABELS,'thresholds':t.tolist(),'global_threshold':gt,'local_thresholds':lt.tolist(),
        'policy':policy['id'],'validation':metrics(y,p>=t),'crossfit':metrics(y,cf),'rows':len(y),
        'scope':'deduplicated' if args.deduplicate else 'original','source_sha256':sha(args.predictions),
        'note':'Calibración cruzada de umbrales, no validación cruzada independiente del entrenamiento.','holdout_used':False})

def blend(args):
    ds=[read_scores(p) for p in args.inputs];weights=np.asarray(args.weights,float)
    assert len(weights)==len(ds) and np.isfinite(weights).all() and (weights>=0).all() and abs(weights.sum()-1)<1e-8
    for d in ds[1:]:
        np.testing.assert_array_equal(d['row_ids'],ds[0]['row_ids']);np.testing.assert_array_equal(d['label_order'],ds[0]['label_order'])
        if 'labels' in ds[0]:np.testing.assert_array_equal(d['labels'],ds[0]['labels'])
    dtype=np.float64 if args.dtype=='float64' else np.float32
    scores=sum(w*d['probabilities'].astype(dtype) for w,d in zip(weights,ds))
    out={k:v for k,v in ds[0].items() if k in ['row_ids','label_order','labels']};out['probabilities']=scores;save_scores(args.output,out)
    write_json(args.output.with_suffix('.json'),{'weights':weights.tolist(),'sources':[{'path':str(p),'sha256':sha(p)} for p in args.inputs]})

def evaluate(args):
    d=read_scores(args.predictions);part=load_data()[args.partition];np.testing.assert_array_equal(d['row_ids'],part['row_ids'])
    r=json.loads(args.thresholds.read_text());assert r['label_order']==LABELS
    if 'labels' in d:np.testing.assert_array_equal(d['labels'],part['labels'])
    mask=exact_mask(d['row_ids']) if args.deduplicate else np.ones(len(d['row_ids']),bool)
    t=np.asarray(r['thresholds']);assert t.shape==(28,)
    write_json(args.output,{'partition':args.partition,'rows':int(mask.sum()),'deduplicated':args.deduplicate,
        'metrics':metrics(part['labels'][mask],d['probabilities'][mask]>=t),'thresholds_frozen':True,
        'thresholds_sha256':sha(args.thresholds),'predictions_sha256':sha(args.predictions)})

def import_classical(args):
    frame=pd.read_csv(args.csv,dtype={'titles':str,'summaries':str},keep_default_na=False)
    if args.partition=='test':source=pd.read_csv(ROOT/'data/raw/dataset_test.csv',dtype=str,keep_default_na=False);ids=np.arange(len(source));y=None
    else:
        part=load_data()[args.partition];source=part['frame'];ids=part['row_ids'];y=part['labels']
    assert len(frame)==len(source)
    normalize=lambda s:s.fillna('').str.replace(r'\s+',' ',regex=True).str.strip().tolist()
    for col in ['titles','summaries']:assert normalize(frame[col])==normalize(source[col]),col
    out={'probabilities':frame[LABELS].to_numpy(float),'row_ids':ids,'label_order':np.array(LABELS)}
    if y is not None:out['labels']=y
    save_scores(args.output,out);read_scores(args.output)

def export(args):
    d=read_scores(args.predictions);r=json.loads(args.thresholds.read_text());assert r['label_order']==LABELS
    test=pd.read_csv(args.test,dtype=str,keep_default_na=False);np.testing.assert_array_equal(d['row_ids'],np.arange(len(test)))
    t=np.asarray(r['thresholds']);assert t.shape==(28,)
    pred=d['probabilities']>=t;frame=test[['titles','summaries']].copy();terms=[[c for c,b in zip(LABELS,row) if b] for row in pred];frame['terms']=[repr(v) for v in terms]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    content=frame.to_csv(index=False,lineterminator='\n').encode('utf-8')
    with zipfile.ZipFile(args.output,'w',zipfile.ZIP_DEFLATED) as z:z.writestr('dataset_test_preds.csv',content)
    with zipfile.ZipFile(args.output) as z:
        assert z.testzip() is None and z.namelist()==['dataset_test_preds.csv'];check=pd.read_csv(io.BytesIO(z.read('dataset_test_preds.csv')),dtype=str,keep_default_na=False)
    pd.testing.assert_frame_equal(frame,check);assert [ast.literal_eval(v) for v in check.terms]==terms
    write_json(args.output.with_suffix('.json'),{'rows':len(test),'columns':list(frame),'mean_labels':float(pred.sum(1).mean()),
        'empty_predictions':int((pred.sum(1)==0).sum()),'zip_sha256':sha(args.output),'test_sha256':sha(args.test),
        'thresholds_sha256':sha(args.thresholds),'uploaded':False,'forced_label_fallback':False})

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='command',required=True)
    q=s.add_parser('calibrate');q.add_argument('--predictions',type=Path,required=True);q.add_argument('--deduplicate',action='store_true');q.set_defaults(fn=calibrate)
    q=s.add_parser('blend');q.add_argument('--inputs',type=Path,nargs='+',required=True);q.add_argument('--weights',type=float,nargs='+',required=True);q.add_argument('--dtype',choices=['float32','float64'],default='float64');q.set_defaults(fn=blend)
    q=s.add_parser('evaluate');q.add_argument('--predictions',type=Path,required=True);q.add_argument('--thresholds',type=Path,required=True);q.add_argument('--partition',choices=['validation','holdout'],default='holdout');q.add_argument('--deduplicate',action='store_true');q.set_defaults(fn=evaluate)
    q=s.add_parser('import-classical');q.add_argument('--csv',type=Path,required=True);q.add_argument('--partition',choices=['validation','holdout','test'],required=True);q.set_defaults(fn=import_classical)
    q=s.add_parser('export');q.add_argument('--predictions',type=Path,required=True);q.add_argument('--thresholds',type=Path,required=True);q.add_argument('--test',type=Path,default=ROOT/'data/raw/dataset_test.csv');q.set_defaults(fn=export)
    for q in s.choices.values():q.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.fn(args)
if __name__=='__main__':main()
