"""Inferencia común de encoders y Qwen+LoRA; conserva IDs y orden de etiquetas."""
import argparse,json,os
from pathlib import Path
import numpy as np,pandas as pd
from src.common import ROOT,load_data
from src.catalog import resolve
from src.model_resources import load_resource
from src.data_split import LABELS

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--experiment',required=True)
    ap.add_argument('--checkpoint',type=Path,required=True);ap.add_argument('--partition',choices=['train','validation','holdout','test'],required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--batch-size',type=int,default=16);args=ap.parse_args()
    import torch
    from transformers import AutoTokenizer,AutoConfig
    _,family,c=resolve(args.experiment);device='cuda' if torch.cuda.is_available() else 'cpu'
    if family=='qwen' and device!='cuda':raise RuntimeError('Qwen requiere una GPU CUDA en este proyecto.')
    if args.partition=='test':frame=pd.read_csv(ROOT/'data/raw/dataset_test.csv',dtype=str,keep_default_na=False);ids=np.arange(len(frame));y=None
    else:part=load_data()[args.partition];frame=part['frame'];ids=part['row_ids'];y=part['labels']
    norm=lambda s:s.fillna('').str.replace(r'\s+',' ',regex=True).str.strip()
    titles,abstracts=norm(frame.titles),norm(frame.summaries)
    if c.get('text_mode')=='abstract':texts=abstracts.tolist()
    else:texts=(titles+'\n\n'+abstracts).tolist()
    tok=AutoTokenizer.from_pretrained(args.checkpoint,local_files_only=True)
    if family=='qwen':
        from peft import PeftModel
        from src.qwen_classifier import ArxivQwenForSequenceClassification
        from src.qwen_mean_pooling import ArxivQwenMeanForSequenceClassification
        from src.qwen_label_attention import ArxivQwenLabelAttentionForSequenceClassification
        cls={'last_valid_attention_mask':ArxivQwenForSequenceClassification,'masked_mean_last_hidden':ArxivQwenMeanForSequenceClassification,'label_wise_attention':ArxivQwenLabelAttentionForSequenceClassification}[c['pooling']]
        resource=load_resource(c,Path(os.environ.get('ARXIV_LOCAL_ROOT',str(ROOT/'outputs'))))
        cfg=AutoConfig.from_pretrained(resource['path']);cfg.num_labels=28;cfg.id2label=dict(enumerate(LABELS));cfg.label2id={v:i for i,v in enumerate(LABELS)};cfg.pad_token_id=tok.pad_token_id;cfg.use_cache=False;cfg.arxiv_pooling=c['pooling']
        base=cls.from_pretrained(resource['path'],config=cfg,dtype=torch.bfloat16,attn_implementation='sdpa').to(device);base.score.float()
        model=PeftModel.from_pretrained(base,args.checkpoint,is_trainable=False).eval();tok.padding_side='right'
    else:
        from src.encoder_models import make_classifier
        model=make_classifier(c,LABELS,source=args.checkpoint).to(device).eval()
    if 'input_format' in c:
        from src.qwen_inputs import encode_texts
        encoding=encode_texts(tok,texts,c)
    else:encoding=tok(texts,truncation=True,max_length=c['max_length'],padding=False,return_attention_mask=True)
    results=[]
    with torch.inference_mode():
        for off in range(0,len(texts),args.batch_size):
            rows=[{k:v[i] for k,v in encoding.items()} for i in range(off,min(off+args.batch_size,len(texts)))];batch=tok.pad(rows,padding=True,pad_to_multiple_of=8,return_tensors='pt');batch={k:v.to(device) for k,v in batch.items()}
            if device=='cuda':
                with torch.autocast('cuda',dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):logits=model(**batch).logits
            else:logits=model(**batch).logits
            results.append(logits.float().sigmoid().cpu().numpy())
            if off%(args.batch_size*20)==0:print(off,'/',len(texts),flush=True)
    probs=np.concatenate(results);assert probs.shape==(len(texts),28) and np.isfinite(probs).all()
    d={'probabilities':probs,'row_ids':ids,'label_order':np.array(LABELS)}
    if y is not None:d['labels']=y
    args.output.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(args.output,**d)
if __name__=='__main__':main()
