#!/usr/bin/env python3
"""Точка входа: python3 gateway.py serve|login|status|models|keygen [--config ...]"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from claude_gpt_gateway.__main__ import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
