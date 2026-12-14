from backend.config import ROOT
from backend.service import RAGService


def main():
    rag = RAGService()
    for path in sorted((ROOT/'materials').glob('*.txt')):
        result = rag.add_document(path.name,path.read_bytes())
        print(path.name, 'added' if result['added'] else 'already exists')
    print(rag.rebuild())

if __name__ == '__main__':
    main()
