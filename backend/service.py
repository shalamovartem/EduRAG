from threading import RLock
from time import perf_counter
from .config import REFUSAL, Settings
from .documents import extract, split_text, DocumentError
from .models import E5, Qwen
from .store import Store, FaissIndex

class RAGService:
    def __init__(self, settings=None, embedder=None, generator=None, index=None):
        self.settings = settings or Settings()
        self.store = Store(self.settings.data_dir)
        self.embedder = embedder or E5()
        self.generator = generator or Qwen(self.settings)
        self.index = index or FaissIndex(self.settings.data_dir)
        self.lock = RLock()

    def add_document(self, name, data):
        name = name.replace('\\','/').rsplit('/',1)[-1]
        pages = extract(name,data)
        fragments = [(page,chunk) for page,text in pages for chunk in split_text(text)]
        if not fragments:
            raise DocumentError('Нет фрагментов для индексации.')
        with self.lock:
            doc_id, added = self.store.add(name,data,fragments)
        return {'id':doc_id,'added':added,'chunks':len(fragments),'message':'Документ сохранён. Обновите базу знаний.'}

    def rebuild(self):
        with self.lock:
            chunks = self.store.chunks()
            self.index.ensure(chunks,self.embedder,force=True)
            return {'chunks':len(chunks),'message':'База знаний обновлена.'}

    def retrieve(self, question):
        with self.lock:
            return self.index.search(question,self.store.chunks(),self.embedder,self.settings.top_k)

    def ask(self, question, session=None):
        question = question.strip()
        if not question or len(question) > 2000:
            raise ValueError('Введите вопрос длиной от 1 до 2000 символов.')
        start = perf_counter()
        with self.lock:
            hits = self.retrieve(question)
            answer, ids = REFUSAL, []
            if hits and hits[0]['score'] >= self.settings.threshold:
                answer, ids = self.generator.generate(question,hits)
            sources = [hits[i-1] for i in sorted(set(ids)) if type(i) is int and 1 <= i <= len(hits)]
            if not sources or len(sources) != len(set(ids)):
                answer, sources = REFUSAL, []
            result = {'answer':answer,'sources':sources,'refused':not bool(sources),
                      'retrieved':hits,'elapsed_seconds':round(perf_counter()-start,3)}
            if session:
                self.store.remember(session,question,result)
            return result
