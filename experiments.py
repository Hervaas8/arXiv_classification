"""Punto de entrada del catálogo: listar, resolver o ejecutar una configuración."""
import argparse,os,json,subprocess,sys
from pathlib import Path
from src.catalog import ROOT,load_catalog,resolve

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='command',required=True)
    s.add_parser('list')
    q=s.add_parser('show');q.add_argument('experiment')
    q=s.add_parser('run');q.add_argument('experiment');q.add_argument('--dry-run',action='store_true');q.add_argument('--train-scope',choices=['train','train_validation','all'],default='train');q.add_argument('--epochs',type=int);q.add_argument('--mlm-protocol',type=Path);q.add_argument('--scheduler-epochs',type=int);q.add_argument('--mode',choices=['train','smoke'],default='train')
    a=p.parse_args()
    if a.command=='list':
        d=load_catalog()
        for name,e in d['experiments'].items():print(e['family'],name)
        print('\nAlias:')
        for k,v in d['aliases'].items():print(k,'->',v)
        return
    name,family,c=resolve(a.experiment)
    if a.command=='show':print(json.dumps({'id':name,'family':family,'config':c},indent=2,ensure_ascii=False));return
    if c.get('mlm_epoch'):
        if a.mlm_protocol is None: raise ValueError('Este experimento requiere --mlm-protocol <salida_MLM>/protocol.json')
        mlm=json.loads(a.mlm_protocol.read_text());c['initial_model_path']=mlm['epoch_models'][str(c['mlm_epoch'])]
    out=ROOT/'outputs/configs';out.mkdir(parents=True,exist_ok=True);path=out/(name+'.json');path.write_text(json.dumps(c,indent=2)+'\n')
    if family not in ['encoders','qwen']:raise ValueError(family)
    module='src.train_encoders' if family=='encoders' else 'src.train_qwen'
    cmd=[sys.executable,'-m',module,'--config',str(path),'--train-scope',a.train_scope]
    if family=='encoders':cmd+=['--mode',a.mode]
    elif a.mode=='smoke':raise ValueError('Para Qwen use el test CPU de recarga; smoke de entrenamiento no expuesto por este lanzador.')
    if a.dry_run:cmd+=['--dry-run']
    if a.epochs is not None:cmd+=['--epochs',str(a.epochs)]
    if a.scheduler_epochs is not None:
        if family!='qwen':raise ValueError('--scheduler-epochs se utiliza en Qwen.')
        cmd+=['--scheduler-epochs',str(a.scheduler_epochs)]
    env=os.environ.copy();env.setdefault('ARXIV_LOCAL_ROOT',str(ROOT/'outputs/artifacts'))
    Path(env['ARXIV_LOCAL_ROOT']).mkdir(parents=True,exist_ok=True)
    subprocess.run(cmd,cwd=ROOT,env=env,check=True)
if __name__=='__main__':main()
