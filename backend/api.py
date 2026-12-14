import logging
from uuid import UUID, uuid4
from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel, Field
from .config import MAX_FILE
from .documents import DocumentError
from .service import RAGService

log = logging.getLogger(__name__)

class AskRequest(BaseModel):
    question: str = Field(min_length=1,max_length=2000)
    session_id: UUID = Field(default_factory=uuid4)


def create_app(service=None):
    app = FastAPI(title='EduRAG',version='1.0.0',description='Образовательный ассистент по загруженным материалам')
    service = service or RAGService()

    def failure(exc):
        log.warning('Ошибка операции: %s',type(exc).__name__)
        return HTTPException(503,'Операция не выполнена. Проверьте доступность моделей, индекс и ресурсы компьютера.')

    @app.get('/api/v1/health')
    def health():
        return {'status':'ok','documents':len(service.store.documents()),'model_loaded':getattr(service.generator,'model',None) is not None}

    @app.get('/api/v1/documents')
    def documents():
        return service.store.documents()

    @app.post('/api/v1/documents',status_code=201)
    def upload(file: UploadFile = File(...)):
        try:
            data = file.file.read(MAX_FILE+1)
            if len(data)>MAX_FILE:
                raise HTTPException(413,'Максимальный размер файла — 20 МБ.')
            return service.add_document(file.filename or '',data)
        except DocumentError as exc:
            raise HTTPException(400,str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            raise failure(exc) from exc
        finally:
            file.file.close()

    @app.post('/api/v1/index/rebuild')
    def rebuild():
        try:
            return service.rebuild()
        except Exception as exc:
            raise failure(exc) from exc

    @app.post('/api/v1/ask')
    def ask(request: AskRequest):
        if not request.question.strip():
            raise HTTPException(400,'Введите непустой вопрос.')
        try:
            return dict(service.ask(request.question,str(request.session_id)),session_id=str(request.session_id))
        except Exception as exc:
            raise failure(exc) from exc

    @app.get('/api/v1/history/{session_id}')
    def history(session_id: UUID):
        return service.store.history(str(session_id))

    @app.delete('/api/v1/history/{session_id}')
    def clear(session_id: UUID):
        service.store.clear(str(session_id))
        return {'status':'ok'}

    return app
