"""claude_gpt_gateway — локальный шлюз Claude Code ↔ ChatGPT (OAuth / SIWC).

Реализует OAuth PKCE авторизацию в ChatGPT (SIWC и Codex flow), безопасное
хранение и обновление токенов, трансляцию Anthropic Messages API ⇄ OpenAI
Responses API и SSE-стриминг на чистом stdlib Python 3.10+.
"""

__version__ = "0.1.0"
