from __future__ import annotations

import json
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
KNOWLEDGE_BASE_DIR = BASE_DIR / "knowledge_base"
CONFIG_PATH = DATA_DIR / "config.json"
DB_PATH = DATA_DIR / "knowledge.sqlite3"
DEFAULT_ONTOLOGY = BASE_DIR / "ontology" / "insurance_pyramid.owl"

DEFAULT_CONFIG: dict[str, Any] = {
    "ollama_url": "",
    "chat_model": "",
    "embedding_model": "",
    "ontology_path": str(DEFAULT_ONTOLOGY),
    "top_k": 8,
    "chunk_size": 1100,
    "chunk_overlap": 160,
    "starter_pack_registered": False,
}


def load_config() -> dict[str, Any]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not CONFIG_PATH.exists():
        save_config(DEFAULT_CONFIG)
        return DEFAULT_CONFIG.copy()
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        return {**DEFAULT_CONFIG, **data}
    except (OSError, json.JSONDecodeError):
        return DEFAULT_CONFIG.copy()


def save_config(config: dict[str, Any]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(
        json.dumps({**DEFAULT_CONFIG, **config}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
