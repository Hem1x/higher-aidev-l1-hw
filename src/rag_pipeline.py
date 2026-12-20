from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from openai import OpenAI
from rank_bm25 import BM25Okapi

# Цена в курсе: 0,1 ₽ за 1000 токенов (вход + выход).
PRICE_PER_1K_RUB = 0.1

# Путь до выгрузки документации Яндекс Метрики
DEFAULT_DOCS_DIR = Path(os.getenv('METRIKA_DOCS_PATH', 'data/docs'))

# Тестовые вопросы для smoke test
GOLDEN_QA = [
    {
        'id': 'q1',
        'question': 'Куда поставить код счётчика Яндекс Метрики?',
        'relevant_paths': [
            'ru/troubleshooting/install-tag.md',
            'ru/general/creating-counter.md',
            'ru/quick-start.md',
            'ru/code/install',
        ],
    },
    {
        'id': 'q2',
        'question': 'Как проверить, что счётчик установлен корректно?',
        'relevant_paths': [
            'ru/general/check-counter.md',
            'ru/troubleshooting/install-tag.md',
            'ru/quick-start.md',
        ],
    },
    {
        'id': 'q3',
        'question': 'Что такое Вебвизор?',
        'relevant_paths': ['ru/webvisor', 'ru/general/counter-webvisor.md'],
    },
    {
        'id': 'q4',
        'question': 'Как создать цель в Метрике?',
        'relevant_paths': [
            'ru/general/goal',
            'ru/general/choose-goal.md',
            'ru/simple-goal',
            'ru/integrated-goal',
            'ru/general/goals.md',
        ],
    },
    {
        'id': 'q5',
        'question': 'Почему в отчётах нет данных после установки счётчика?',
        'relevant_paths': [
            'ru/troubleshooting',
            'ru/general/check-counter.md',
            'ru/general/sources-qanda.md',
        ],
    },
]


def precision_at_k(retrieved_paths: list[str], relevant_paths: set[str], k: int) -> float:
    """
    Precision@k для оценки качества retrieval.
    
    Найденный путь засчитывается, если он:
    - точно совпадает с relevant_path, ИЛИ
    - является его префиксом (ru/webvisor → ru/webvisor/info.md)
    
    Args:
        retrieved_paths: Список путей из sources (например, ['ru/webvisor/info.md', 'ru/quick-start.md'])
        relevant_paths: Множество релевантных путей (например, {'ru/webvisor', 'ru/general/counter-webvisor.md'})
        k: Количество top результатов для оценки
    
    Returns:
        float в [0, 1] — доля релевантных среди top-k
    """
    top_k = retrieved_paths[:k]
    if not top_k:
        return 0.0
    
    def is_hit(path: str) -> bool:
        """Проверяет, что path релевантен (точное совпадение или префикс)."""
        return any(
            path == r or path.startswith(r.rstrip('/') + '/')
            for r in relevant_paths
        )
    
    hits = sum(1 for p in top_k if is_hit(p))
    return hits / min(k, len(top_k))


@dataclass
class RagConfig:
    """Конфигурация RAG pipeline."""
    chunk_size: int = 4000
    top_k: int = 3


QUERY_STOPWORDS = frozenset(
    {
        'и',
        'в',
        'на',
        'по',
        'для',
        'а',
        'с',
        'к',
        'из',
        'не',
        'у',
        'или',
        'это',
        'что',
        'как',
        'где',
        'такое',
    }
)


def _tokens(text: str) -> list[str]:
    text = text.lower().replace("ё", "е")
    return re.findall(r"[A-Za-zА-Яа-я0-9_]+", text)


def _split_text(text: str, limit: int = 4000) -> list[str]:
    parts = []
    current = ""

    for paragraph in re.split(r"\n(?:[ \t]*\n)+", text.strip()):
        if current and len(current) + 2 + len(paragraph) > limit:
            parts.append(current)
            current = ""

        while len(paragraph) > limit:
            parts.append(paragraph[:limit])
            paragraph = paragraph[limit:]

        if current:
            current += "\n\n"
        current += paragraph

    if current:
        parts.append(current)
    return parts


class MetrikaRAG:
    """RAG для справки Яндекс Метрики (BM25 + metadata boost)."""

    def __init__(self, docs_dir: Path = DEFAULT_DOCS_DIR, config: RagConfig | None = None):
        """
        Args:
            docs_dir: Путь до документации (data/docs)
            config: Конфигурация (chunk_size, top_k)
        """
        self.docs_dir = Path(docs_dir)
        self.config = config or RagConfig()
        if self.config.chunk_size <= 0:
            raise ValueError('Размер фрагмента должен быть положительным')
        self.chunks = []
        self.index = None

    @classmethod
    def index_docs(cls, docs_dir: Path = DEFAULT_DOCS_DIR, config: RagConfig | None = None) -> 'MetrikaRAG':
        """
        Офлайн-индексация документации.

        1. Рекурсивно читает все *.md файлы из docs_dir
        2. Разбивает на чанки (по абзацам, max chunk_size символов)
        3. Строит BM25 индекс

        Args:
            docs_dir: Путь до документации
            config: Конфигурация

        Returns:
            Проиндексированный MetrikaRAG
        """
        rag = cls(docs_dir, config)
        root = rag.docs_dir
        if (root / 'docs' / 'ru').is_dir():
            root = root / 'docs'
        corpus = []
        for file in sorted(root.rglob('*.md')):
            text = file.read_text(encoding='utf-8-sig')
            path = file.relative_to(root).as_posix()
            header = re.search(r'^#[ \t]+(.+)$', text, re.MULTILINE)
            title = header.group(1).strip() if header else file.stem
            metadata = _tokens(path + ' ' + title)
            for part in _split_text(text, rag.config.chunk_size):
                rag.chunks.append((path, title, part, set(metadata)))
                corpus.append(metadata + _tokens(part))
        if not corpus:
            raise ValueError(f'Нет документов в {root}')
        rag.index = BM25Okapi(corpus)
        return rag

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict]:
        """
        Поиск top-k релевантных чанков.

        1. BM25 ранжирование по тексту чанка
        2. Бонус за совпадение токенов query с path и title
        3. Дедупликация по path (берем лучший чанк на документ)

        Args:
            query: Вопрос пользователя
            top_k: Количество результатов (default: self.config.top_k)

        Returns:
            list[dict] с полями: path, title, text, score
        """
        limit = self.config.top_k if top_k is None else top_k
        words = _tokens(query)
        if limit <= 0 or not words:
            return []
        terms = [w for w in words if w not in QUERY_STOPWORDS] or words
        scores = self.index.get_scores(terms)
        unique = set(terms)
        best = {}
        for score, (path, title, text, metadata) in zip(scores, self.chunks):
            score = float(score) + 2 * len(unique & metadata)
            if path not in best or score > best[path]['score']:
                best[path] = dict(path=path, title=title, text=text, score=score)
        return sorted(best.values(), key=lambda hit: hit['score'], reverse=True)[:limit]

    def generate(self, query: str, top_k: int | None = None) -> dict:
        """
        Полный RAG: Retrieval + Augmentation + Generation.

        1. retrieve(query, top_k) → chunks
        2. Собрать промпт: system + CONTEXT (chunks) + QUESTION
        3. Вызвать LLM (OpenAI-совместимый клиент)
        4. Вернуть answer, sources (пути), cost_rub

        Args:
            query: Вопрос пользователя
            top_k: Количество источников

        Returns:
            {
                'answer': str,           # Ответ модели
                'sources': list[str],    # Пути файлов (top-k)
                'cost_rub': float        # Стоимость запроса
            }
        """
        hits = self.retrieve(query, top_k)
        context = '\n\n'.join(
            f"[{i}] path={hit['path']}\n{hit['text']}" for i, hit in enumerate(hits, 1)
        )
        client = OpenAI(
            api_key=os.getenv('LLM_API_KEY', ''),
            base_url=os.getenv('LLM_BASE_URL', 'https://api.eliza.yandex.net/raw/openrouter/v1'),
        )
        response = client.chat.completions.create(
            model=os.getenv('LLM_MODEL', 'openai/gpt-oss-20b'),
            messages=[
                {'role': 'system', 'content': 'Ответь только по CONTEXT. Укажи пути источников. Если данных мало, скажи об этом.'},
                {'role': 'user', 'content': f'CONTEXT\n{context}\n\nQUESTION\n{query}'},
            ],
            temperature=0,
            max_tokens=1500,
        )
        usage = response.usage
        tokens = usage.prompt_tokens + usage.completion_tokens if usage else 0
        return {
            'answer': response.choices[0].message.content or '',
            'sources': [hit['path'] for hit in hits],
            'cost_rub': round(tokens / 1000 * PRICE_PER_1K_RUB, 4),
        }
