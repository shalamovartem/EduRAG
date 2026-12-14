from io import BytesIO
from pathlib import Path
import re
from .config import MAX_FILE

class DocumentError(ValueError):
    pass


def extract(name: str, data: bytes) -> list[tuple[int | None, str]]:
    if not data or len(data) > MAX_FILE:
        raise DocumentError('Файл пуст или превышает 20 МБ.')
    suffix = Path(name).suffix.lower()
    if suffix == '.txt':
        for encoding in ('utf-8-sig', 'cp1251'):
            try:
                text = data.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise DocumentError('Не удалось определить кодировку TXT.')
        if '\x00' in text:
            raise DocumentError('TXT должен содержать обычный текст UTF-8 или Windows-1251.')
        pages = [(None, text)]
    elif suffix == '.pdf':
        from pypdf import PdfReader
        try:
            reader = PdfReader(BytesIO(data))
            if reader.is_encrypted:
                raise DocumentError('PDF защищён паролем.')
            pages = [(i, page.extract_text() or '') for i, page in enumerate(reader.pages, 1)]
        except DocumentError:
            raise
        except Exception as exc:
            raise DocumentError('Не удалось прочитать PDF.') from exc
    else:
        raise DocumentError('Поддерживаются только PDF и TXT.')
    pages = [(p, t.strip()) for p, t in pages if t.strip()]
    if not pages:
        raise DocumentError('Документ не содержит текстового слоя. Для скана сначала выполните распознавание текста.')
    return pages


def split_text(text: str, size: int = 850, overlap: int = 120) -> list[str]:
    if not 0 <= overlap < size:
        raise ValueError('Некорректные параметры разбиения.')
    result = []
    for paragraph in re.split(r'\n\s*\n', text):
        clean = re.sub(r'\s+', ' ', paragraph).strip()
        start = 0
        while start < len(clean):
            end = min(start + size, len(clean))
            if end < len(clean):
                space = clean.rfind(' ', start + size // 2, end)
                if space > start:
                    end = space
            fragment = clean[start:end].strip()
            if fragment:
                result.append(fragment)
            if end == len(clean):
                break
            start = max(start + 1, end - overlap)
    return result
