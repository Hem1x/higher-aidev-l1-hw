from __future__ import annotations

from dataclasses import dataclass

import tiktoken

COMPONENT_ORDER = (
    'system_instructions',
    'memory_retrieval',
    'tool_results',
    'conversation_history',
)

_ENCODING = tiktoken.get_encoding('o200k_harmony')


@dataclass
class ContextBudget:
    """
    Бюджет слотов контекста.

    Каждый слот может содержать:
    - system_instructions: инструкция для модели
    - memory_retrieval: релевантные записи из памяти сессий
    - tool_results: результаты инструментов, включая справку
    - conversation_history: история диалога и текущий вопрос клиента
    """

    system_instructions: int = 400    # макс. токенов для system
    memory_retrieval: int = 600       # макс. токенов для memory
    tool_results: int = 800           # макс. токенов для результатов инструментов
    conversation_history: int = 1200  # макс. токенов для истории
    generation_space: int = 500

    @property
    def total_input_limit(self) -> int:
        return (
            self.system_instructions
            + self.memory_retrieval
            + self.tool_results
            + self.conversation_history
        )

    @property
    def window(self) -> int:
        return self.total_input_limit + self.generation_space


def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(_ENCODING.encode_ordinary(text))


def clip(text: str, max_tokens: int) -> str:
    if max_tokens <= 0:
        return ''
    if count_tokens(text) <= max_tokens:
        return text
    lo, hi = 0, len(text)
    best = ''
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = text[:mid].rstrip() + ('…' if mid < len(text) else '')
        if count_tokens(candidate) <= max_tokens:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best or '…'


def build_context(
    *,
    system_instructions: str,
    memory_retrieval: str,
    tool_results: str,
    conversation_history: str,
    budget: ContextBudget | None = None,
) -> dict[str, str]:
    """
    Собирает контекст из 4 слотов.

    Args:
        system_instructions: Инструкция для агента
        memory_retrieval: Записи из памяти сессий
        tool_results: Результаты инструментов
        conversation_history: История диалога и текущий вопрос
        budget: Лимиты слотов в токенах

    Returns:
        dict с 4 слотами
    """
    budget = budget or ContextBudget()
    parts = {
        'system_instructions': clip(system_instructions, budget.system_instructions),
        'memory_retrieval': clip(memory_retrieval, budget.memory_retrieval),
        'tool_results': clip(tool_results, budget.tool_results),
        'conversation_history': clip(conversation_history, budget.conversation_history),
    }
    return {key: parts[key] for key in COMPONENT_ORDER}


def render_messages(context: dict[str, str], user_question: str) -> list[dict[str, str]]:
    system_body = '\n\n'.join(
        f'## {key}\n{context[key]}' for key in COMPONENT_ORDER if context.get(key)
    )
    return [
        {'role': 'system', 'content': system_body},
        {'role': 'user', 'content': user_question},
    ]


def inspect_context(context: dict[str, str]) -> dict:
    """
    Инспекция контекста: считает токены в каждом слоте.

    Args:
        context: Контекст для анализа

    Returns:
        {
            'per_component_tokens': dict,
            'total_input_tokens': int,
            'heaviest_component': str,
            'order': list[str]
        }
    """
    per = {k: count_tokens(v) for k, v in context.items()}
    total = sum(per.values())
    heaviest = max(per, key=per.get) if per else None
    return {
        'per_component_tokens': per,
        'total_input_tokens': total,
        'heaviest_component': heaviest,
        'order': list(context.keys()),
    }


def trim_to_budget(context: dict[str, str], budget: ContextBudget) -> dict[str, str]:
    current = dict(context)
    excess = inspect_context(current)['total_input_tokens'] - budget.total_input_limit
    for key in ('conversation_history', 'memory_retrieval', 'tool_results', 'system_instructions'):
        if excess <= 0:
            break
        size = count_tokens(current[key])
        limit = max(getattr(budget, key), size - excess)
        current[key] = clip(current[key], limit)
        excess -= size - count_tokens(current[key])
    return current
