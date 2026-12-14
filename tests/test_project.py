from pathlib import Path
from uuid import uuid4
from io import BytesIO
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from backend.api import create_app
from backend.config import Settings, REFUSAL, MAX_FILE
from backend.documents import extract, split_text, DocumentError
from backend.models import parse_answer, build_messages
from backend.service import RAGService
from backend.store import FaissIndex

class FakeEmbed:
    identity='test-double'
    def encode(self,texts,query=False):
        arr=np.zeros((len(texts),384),dtype='float32')
        for i,t in enumerate(texts):
            arr[i,0 if 'указател' in t.lower() or 'адрес' in t.lower() else 1 if 'массив' in t.lower() else 2]=1
        return arr

class FakeGenerator:
    def generate(self,question,hits):
        return 'Указатель хранит адрес.',[1]

class FakeIndex:
    def ensure(self,chunks,embedder,force=False): pass
    def search(self,query,chunks,embedder,k):
        if not chunks: return []
        vec=embedder.encode([query],query=True)[0]
        scores=embedder.encode([c['text'] for c in chunks])@vec
        return [dict(chunks[i],score=float(scores[i])) for i in np.argsort(-scores)[:k]]

@pytest.fixture
def rag(tmp_path):
    return RAGService(Settings(data_dir=tmp_path,threshold=.78),FakeEmbed(),FakeGenerator(),FakeIndex())

@pytest.fixture
def client(rag):
    return TestClient(create_app(rag))

@pytest.mark.parametrize('encoding',['utf-8','utf-8-sig','cp1251'])
def test_txt(encoding):
    assert extract('text.txt','Привет'.encode(encoding))==[(None,'Привет')]

@pytest.mark.parametrize('name,data',[('x.exe',b'x'),('x.txt',b''),('x.txt',b'  '),('x.pdf',b'invalid'),('x.txt',b'\x00')])
def test_invalid(name,data):
    with pytest.raises(DocumentError): extract(name,data)

def test_blank_pdf():
    buf=BytesIO();writer=PdfWriter();writer.add_blank_page(100,100);writer.write(buf)
    with pytest.raises(DocumentError,match='текстового слоя'): extract('x.pdf',buf.getvalue())

def test_pdf_pages():
    from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject
    buf=BytesIO();writer=PdfWriter()
    writer.add_blank_page(200,200)
    page=writer.add_blank_page(200,200)
    font=DictionaryObject({NameObject('/Type'):NameObject('/Font'),NameObject('/Subtype'):NameObject('/Type1'),NameObject('/BaseFont'):NameObject('/Helvetica')})
    page[NameObject('/Resources')]=DictionaryObject({NameObject('/Font'):DictionaryObject({NameObject('/F1'):font})})
    stream=DecodedStreamObject();stream.set_data(b'BT /F1 12 Tf 10 100 Td (Pointer) Tj ET')
    page[NameObject('/Contents')]=writer._add_object(stream)
    writer.write(buf)
    assert extract('x.pdf',buf.getvalue())==[(2,'Pointer')]

def test_split():
    chunks=split_text('abc '*500,size=100,overlap=20)
    assert len(chunks)>1 and all(0<len(t)<=100 for t in chunks)
    assert split_text('a\n\nb')==['a','b']

def test_parse():
    assert parse_answer('{"answer":"Ответ","sources":[2,1,2]}',2)==('Ответ',[1,2])

@pytest.mark.parametrize('raw',['oops','{"answer":"x","sources":[99]}','{"answer":"x","sources":[true]}','{"answer":"x","sources":[]}','{"answer":"x","sources":"1"}'])
def test_reject_invalid_sources(raw):
    assert parse_answer(raw,3)==(REFUSAL,[])

def test_prompt():
    msgs=build_messages('Q',[{'text':'T'}]);assert '"id": 1' in msgs[1]['content']

def test_api_flow(client):
    session=str(uuid4());other=str(uuid4())
    assert client.get('/api/v1/health').json()['documents']==0
    payload={'file':('course.txt','Указатель хранит адрес.\n\nМассив — последовательность.\n\nЦикл for.'.encode(),'text/plain')}
    assert client.post('/api/v1/documents',files=payload).json()['added']
    assert not client.post('/api/v1/documents',files=payload).json()['added']
    assert client.get('/api/v1/documents').json()[0]['chunks']==3
    assert client.post('/api/v1/index/rebuild').json()['chunks']==3
    for _ in range(3):
        res=client.post('/api/v1/ask',json={'question':'Что такое указатель?','session_id':session}).json()
        assert not res['refused'] and len(res['retrieved'])==3
        assert res['sources'][0]['name']=='course.txt' and res['sources'][0]['text']=='Указатель хранит адрес.'
    assert len(client.get('/api/v1/history/'+session).json())==3
    assert client.get('/api/v1/history/'+other).json()==[]
    assert client.delete('/api/v1/history/'+session).status_code==200
    assert client.get('/api/v1/history/'+session).json()==[]
    assert client.get('/openapi.json').status_code==200

def test_refusal_empty(client):
    assert client.post('/api/v1/ask',json={'question':'Где находится Марс?'}).json()['refused']

def test_refusal_low_score(rag):
    rag.add_document('course.txt','Указатель хранит адрес.'.encode())
    assert rag.ask('Где находится Марс?')['answer']==REFUSAL

def test_error_paths(client):
    assert client.post('/api/v1/ask',json={'question':' '}).status_code==400
    assert client.post('/api/v1/ask',json={'question':''}).status_code==422
    assert client.post('/api/v1/documents',files={'file':('x.exe',b'abc')}).status_code==400
    assert client.post('/api/v1/documents',files={'file':('x.txt',b'x'*(MAX_FILE+1))}).status_code==413

def test_persistence(rag):
    rag.add_document('course.txt','Указатель хранит адрес.'.encode())
    other=RAGService(rag.settings,FakeEmbed(),FakeGenerator(),FakeIndex())
    assert other.ask('указатель')['sources'][0]['name']=='course.txt'

def test_real_faiss(tmp_path):
    pytest.importorskip('faiss')
    settings=Settings(data_dir=tmp_path)
    rag=RAGService(settings,FakeEmbed(),FakeGenerator())
    rag.add_document('course.txt','Указатель хранит адрес.\n\nМассив.\n\nЦикл.'.encode())
    rag.rebuild()
    assert (tmp_path/'knowledge.faiss').exists()
    other=RAGService(settings,FakeEmbed(),FakeGenerator())
    assert other.ask('указатель')['sources'][0]['text']=='Указатель хранит адрес.'
    (tmp_path/'knowledge.faiss').write_bytes(b'broken')
    another=RAGService(settings,FakeEmbed(),FakeGenerator())
    assert another.ask('указатель')['sources'][0]['text']=='Указатель хранит адрес.'
