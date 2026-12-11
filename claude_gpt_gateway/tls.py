"""Общий TLS-контекст для всех HTTPS-запросов шлюза.

Проблема: Python с python.org на macOS (установка в /Library/Frameworks)
не использует системное хранилище сертификатов — ssl.create_default_context()
находит пустой набор CA, и любой HTTPS-запрос падает с
    ssl.SSLCertVerificationError: CERTIFICATE_VERIFY_FAILED

Решение по приоритетам:
  1. certifi (если установлен — pip install certifi / requirements.txt);
  2. переменная окружения SSL_CERT_FILE (пользовательский bundle);
  3. системный дефолт (на Linux/ brewed python обычно работает);
  4. понятная ошибка-подсказка вместо SSLCertVerificationError.

ВАЖНО: проверка сертификатов НЕ отключается — только подменяется источник
корневых CA.
"""

from __future__ import annotations

import os
import ssl

SSL_HINT = (
    "Не удалось проверить TLS-сертификат OpenAI (нет корневых CA у этого Python). "
    "Установи сертификаты одним из способов:\n"
    "  1) python3 -m pip install -r requirements.txt   (certifi)\n"
    '  2) "/Applications/Python 3.x/Install Certificates.command"   (macOS python.org)\n'
    "  3) export SSL_CERT_FILE=/path/to/ca-bundle.crt"
)

_context: ssl.SSLContext | None = None


def _cafile() -> str | None:
    env = os.environ.get("SSL_CERT_FILE")
    if env and os.path.isfile(env):
        return env
    try:
        import certifi  # type: ignore

        return certifi.where()
    except ImportError:
        return None


def get_context() -> ssl.SSLContext:
    """Кэшированный SSLContext с корневыми CA (certifi/SSL_CERT_FILE/система)."""
    global _context
    if _context is None:
        _context = ssl.create_default_context(cafile=_cafile())
    return _context


def describe_ssl_error(exc: Exception) -> str | None:
    """Если исключение — SSL CERTIFICATE_VERIFY_FAILED, вернуть подсказку."""
    text = str(exc)
    if "CERTIFICATE_VERIFY_FAILED" in text or "certificate verify failed" in text:
        return f"{text}\n{SSL_HINT}"
    return None
