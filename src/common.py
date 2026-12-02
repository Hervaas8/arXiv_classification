"""Rutas, lectura validada de datos y selección explícita del ámbito de entrenamiento."""
from pathlib import Path
import hashlib,json
import numpy as np
from src.data_split import LABELS,load_shared_partitions,read_training_data
ROOT=Path(__file__).resolve().parents[1]

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def write_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def load_data():
    raw=ROOT/'data/raw/dataset_train.csv'
    expected=(ROOT/'configs/particion/dataset.sha256').read_text().strip()
    if sha(raw)!=expected:raise ValueError('CSV distinto del utilizado en la partición compartida.')
    parts,labels=load_shared_partitions(raw,ROOT/'configs/particion/shared.json')
    manifest=json.loads((ROOT/'configs/particion/shared.json').read_text())
    result={'manifest':manifest,'label_order':labels,'raw_sha256':expected}
    for name,part in parts.items():
        frame=part.copy()
        for col in ['titles','summaries']:frame[col]=frame[col].fillna('').str.replace(r'\s+',' ',regex=True).str.strip()
        result[name]={'frame':frame,'row_ids':part.row_id.to_numpy(),'groups':part.group_id.to_numpy(),
                      'labels':np.array([[c in t for c in labels] for t in part.label_list],dtype=np.int64)}
    return result

def set_training_scope(data,scope):
    if scope=='train':return data
    if scope not in ['train_validation','all']:raise ValueError(scope)
    manifest=dict(data['manifest']);parts=['train','validation']+(['holdout'] if scope=='all' else [])
    ids=sorted(i for part in parts for i in manifest['partitions'][part])
    frame=read_training_data(ROOT/'data/raw/dataset_train.csv').iloc[ids]
    frame=frame.drop_duplicates(['titles','summaries','label_key']).copy()
    ids=frame.row_id.tolist()
    for col in ['titles','summaries']:frame[col]=frame[col].fillna('').str.replace(r'\s+',' ',regex=True).str.strip()
    data={**data,'manifest':{**manifest,'training_row_ids':ids},'train':{
        'frame':frame,'row_ids':np.array(ids),'groups':frame.group_id.to_numpy(),
        'labels':np.array([[c in t for c in LABELS] for t in frame.label_list],dtype=np.int64)}}
    return data
