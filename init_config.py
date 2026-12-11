#!/usr/bin/env python3
"""Создаёт config.json рядом со скриптом из config.example.json
со случайным локальным API-ключом. Ключ НИКУДА не печатается —
он хранится только в config.json (права 600). Чтобы скопировать ключ
в настройки VS Code или Claude Code, прочитай api_keys[0] из config.json:

    python3 -c "import json; print(json.load(open('config.json'))['api_keys'][0])"
"""
import json
import os
import secrets
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = os.path.join(HERE, "config.json")
EXAMPLE = os.path.join(HERE, "config.example.json")

def main() -> None:
    if os.path.exists(CFG):
        print(f"{CFG} уже существует — не перезаписываю.")
        return

    with open(EXAMPLE, encoding="utf-8") as fh:
        cfg = json.load(fh)

    cfg["api_keys"] = [secrets.token_urlsafe(32)]

    # mkstemp creates the file with mode 600 before any API key is written.
    # Publish without replacing: another initializer may have won the race.
    fd, tmp = tempfile.mkstemp(prefix=".config-", suffix=".tmp", dir=HERE)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            os.fchmod(fh.fileno(), 0o600)
            json.dump(cfg, fh, indent=2, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.link(tmp, CFG)
        except FileExistsError:
            print(f"{CFG} уже существует — не перезаписываю.")
            return
    finally:
        os.unlink(tmp)

    print(f"Создан {CFG} (права 600) со случайным локальным ключом.")
    print("Ключ не печатался. Как получить его для VS Code — см. docstring этого файла.")


if __name__ == "__main__":
    main()
