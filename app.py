import os
from uuid import uuid4
import httpx
import streamlit as st

API = os.getenv('RAG_API_URL','http://127.0.0.1:8000/api/v1').rstrip('/')
st.set_page_config(page_title='EduRAG — образовательный ассистент',page_icon='📚',layout='wide')


def request(method,path,**kwargs):
    try:
        response = httpx.request(method,API+path,timeout=httpx.Timeout(900,connect=5),**kwargs)
        if response.is_success:
            return response.json()
        detail = response.json().get('detail','Ошибка сервиса.')
        st.error(detail if isinstance(detail,str) else 'Проверьте введённые данные.')
    except (httpx.HTTPError,ValueError):
        st.error('Сервер недоступен или не успел ответить. Проверьте окно FastAPI и повторите запрос.')
    return None

if 'session_id' not in st.session_state:
    st.session_state.session_id = str(uuid4())
if 'messages' not in st.session_state:
    st.session_state.messages = []

st.title('EduRAG')
with st.sidebar:
    st.header('База знаний')
    health = request('GET','/health')
    if health:
        st.success('Сервер подключён')
        st.metric('Документов',health['documents'])
        st.caption('Qwen загружена' if health['model_loaded'] else 'Qwen загрузится при первом подходящем вопросе')
    files = st.file_uploader('Добавить материалы PDF или TXT',type=['pdf','txt'],accept_multiple_files=True)
    if st.button('Загрузить документы',disabled=not files,use_container_width=True):
        with st.spinner('Извлечение текста…'):
            for file in files:
                result = request('POST','/documents',files={'file':(file.name,file.getvalue(),file.type or 'application/octet-stream')})
                if result:
                    st.success(f'{file.name}: ' + ('добавлен' if result['added'] else 'уже существует'))
    if st.button('Обновить базу знаний',use_container_width=True):
        with st.spinner('Построение эмбеддингов и индекса FAISS…'):
            result = request('POST','/index/rebuild')
            if result:
                st.success(f"Индекс обновлён: {result['chunks']} фрагментов")
    with st.expander('Документы'):
        docs = request('GET','/documents')
        if docs is not None:
            if not docs:
                st.info('Добавьте учебные материалы.')
            for doc in docs:
                st.write(f"{doc['name']} · {doc['chunks']} фр.")
    if st.button('Очистить историю',use_container_width=True):
        if request('DELETE','/history/'+st.session_state.session_id):
            st.session_state.messages = []
            st.rerun()
    st.markdown('[Документация REST API](http://127.0.0.1:8000/docs)')
    

def show(item):
    with st.chat_message('user'):
        st.write(item['question'])
    with st.chat_message('assistant'):
        if item['refused']:
            st.info(item['answer'])
        else:
            st.write(item['answer'])
        st.caption(f"Время ответа: {item['elapsed_seconds']:.2f} с")
        if item['sources']:
            st.markdown('**Источники ответа**')
            for i, source in enumerate(item['sources'],1):
                page = f"стр. {source['page']}" if source['page'] is not None else 'TXT'
                with st.expander(f"{i}. {source['name']} · {page}"):
                    st.write(source['text'])
                    st.caption(f"Косинусное сходство: {source['score']:.3f}")
        if item['retrieved']:
            with st.expander('Все найденные фрагменты'):
                for source in item['retrieved']:
                    st.caption(f"{source['name']} · страница {source['page'] or '—'} · {source['score']:.3f}")
                    st.write(source['text'])

if not st.session_state.messages:
    st.info('Задайте вопрос по загруженным учебным материалам. Ответ будет сопровождаться источниками.')
    st.markdown('**Примеры:** Что такое указатель? Чем цикл `while` отличается от `do-while`? Что такое стек?')
for message in st.session_state.messages:
    show(message)
with st.form('ask',clear_on_submit=True):
    question = st.text_area('Ваш вопрос',max_chars=2000,placeholder='Например, как работает scanf в языке C?',height=85)
    submitted = st.form_submit_button('Спросить',type='primary',use_container_width=True)
if submitted:
    if not question.strip():
        st.warning('Введите вопрос.')
    else:
        with st.spinner('Поиск фрагментов и генерация ответа… Первый запуск может занять несколько минут.'):
            result = request('POST','/ask',json={'question':question,'session_id':st.session_state.session_id})
        if result:
            st.session_state.messages.append(dict(question=question,**result))
            st.rerun()
