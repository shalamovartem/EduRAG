import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from backend.config import ROOT, Settings
from backend.service import RAGService


def main():
    questions = json.loads((ROOT/'materials/control_questions.json').read_text(encoding='utf-8'))
    out = ROOT/'results'
    out.mkdir(exist_ok=True)
    with TemporaryDirectory() as root:
        rag = RAGService(Settings(data_dir=Path(root)))
        for path in sorted((ROOT/'materials').glob('*.txt')):
            rag.add_document(path.name,path.read_bytes())
        rag.rebuild()
        rag.generator.load()
        rows = []
        for i,q in enumerate(questions,1):
            result = rag.ask(q['question'])
            found = any(h['name']==q.get('document') and q.get('anchor','').casefold() in h['text'].casefold() for h in result['retrieved']) if q['answerable'] else None
            row = dict(question=q['question'],answerable=q['answerable'],recall_at_5=found,refused=result['refused'],elapsed_seconds=result['elapsed_seconds'],answer=result['answer'],expected=q.get('expected',''),sources=json.dumps(result['sources'],ensure_ascii=False))
            rows.append(row)
            print(f'{i}/{len(questions)}: {result["elapsed_seconds"]:.2f}s')
    with (out/'control_results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    yes=[r for r in rows if r['answerable']]; no=[r for r in rows if not r['answerable']]
    times=sorted(r['elapsed_seconds'] for r in rows)
    metrics={'questions':len(rows),'recall_at_5':sum(r['recall_at_5'] for r in yes)/len(yes),'refusal_rate_unanswerable':sum(r['refused'] for r in no)/len(no),'false_refusal_rate':sum(r['refused'] for r in yes)/len(yes),'p95_seconds':times[math.ceil(.95*len(times))-1],'fraction_within_30s':sum(t<=30 for t in times)/len(times),'note':'Warm model; answer correctness requires human review of CSV.'}
    (out/'metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(metrics,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
