import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from datasets import load_dataset
from backend.config import ROOT, Settings
from backend.models import E5,Qwen
from backend.service import RAGService


def main():
    p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=20);args=p.parse_args()
    if args.limit<1: p.error('limit must be positive')
    settings=Settings();embed=E5();gen=Qwen(settings)
    out=ROOT/'results';out.mkdir(exist_ok=True)
    records=[]
    for dataset in ('kuznetsoffandrey/sberquad','rajpurkar/squad_v2'):
        data=load_dataset(dataset,split='validation',streaming=True)
        selected=0
        for row in data:
            answers=row['answers']['text']
            if dataset.endswith('squad_v2') and answers: continue
            if dataset.endswith('sberquad') and not answers: continue
            with TemporaryDirectory() as root:
                rag=RAGService(Settings(data_dir=Path(root)),embedder=embed,generator=gen)
                rag.add_document('context.txt',row['context'].encode('utf-8'))
                result=rag.ask(row['question'])
            records.append({'dataset':dataset,'id':row['id'],'question':row['question'],'gold':answers,'answer':result['answer'],'refused':result['refused'],'retrieval_hit':any(a.casefold() in h['text'].casefold() for a in answers for h in result['retrieved']) if answers else None})
            selected+=1
            print(dataset,selected)
            if selected>=args.limit: break
    metrics={}
    for dataset in {r['dataset'] for r in records}:
        subset=[r for r in records if r['dataset']==dataset]
        metrics[dataset]={'n':len(subset),'refusal_rate':sum(r['refused'] for r in subset)/len(subset),'recall_at_5':sum(bool(r['retrieval_hit']) for r in subset)/len(subset) if dataset.endswith('sberquad') else None}
    (out/'hf_results.json').write_text(json.dumps({'metrics':metrics,'records':records},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(metrics,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
