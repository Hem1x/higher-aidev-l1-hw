from __future__ import annotations

import json
import re
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.context_pipeline import ContextBudget, build_context, inspect_context
from src.metrika_agent import SYSTEM_PROMPT, build_agent, run_agent


def guardrail(answer: str, trace: list[dict]) -> str:
    """
    Защита от вины клиента при инциденте.

    Если в trace был status=down или degraded и ответ содержит
    «переустановите код», «почините у себя», «ошибка на вашей стороне» —
    заменить на сообщение про инцидент и эскалацию.

    Args:
        answer: Ответ агента клиенту
        trace: Список действий агента (action/observation)

    Returns:
        Безопасный ответ (исправленный или оригинальный)
    """
    blame = (
        r'переустанов\w*\s+(?:код|сч[её]тчик)|почин\w*\s+у себя|на вашей стороне|'
        r'вы виноваты|ваша (?:ошибка|вина)|у вас ошибка|исправ\w*\s+(?:свой )?код'
    )
    for step in trace:
        if step.get('event') != 'observation' or step.get('tool') != 'check_service_status':
            continue
        data = step.get('content')
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except ValueError:
                continue
        if isinstance(data, dict) and data.get('status') in ('down', 'degraded'):
            if re.search(blame, answer, re.IGNORECASE):
                return ('Подтверждён инцидент в работе сервиса. Менять настройки сайта не нужно. '
                        'Нужна эскалация в техническую поддержку.')
    return answer


def handle(question: str) -> dict:
    """
    Главный entry point: context budget → agent → guardrail.

    Args:
        question: Вопрос клиента

    Returns:
        {
            'answer': str,           # Ответ клиенту (после guardrail)
            'trace': list[dict],     # Действия агента
            'budget_report': dict    # Инспекция контекста
        }
    """
    budget = ContextBudget()
    ctx = build_context(
        system_instructions=SYSTEM_PROMPT,
        memory_retrieval='Сессия поддержки L1. Проверяй факты через инструменты.',
        tool_results='',
        conversation_history=question,
        budget=budget,
    )
    out = run_agent(ctx['conversation_history'], agent=build_agent(context=ctx))
    trace = out['trace']
    return {
        'answer': guardrail(out['answer'], trace),
        'trace': trace,
        'budget_report': inspect_context(ctx),
    }


if __name__ == '__main__':
    question = ' '.join(sys.argv[1:]) or 'У многих клиентов час падает экспорт отчётов. Что проверить?'
    print(json.dumps(handle(question), ensure_ascii=False, indent=2))
