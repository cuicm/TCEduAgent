from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import requests


@dataclass(frozen=True)
class LLMConfig:
    provider: str
    model: str
    embedding_model: str
    base_url: str
    api_key_env: str
    timeout_s: int = 600

    def resolve_api_key(self) -> str:
        raw = (self.api_key_env or "").strip()
        if not raw:
            raise RuntimeError(f"未设置 API Key {self.api_key_env}，无法调用大模型")
        if raw.startswith("sk-"):
            return raw
        env_v = os.getenv(raw, "").strip()
        if env_v:
            return env_v
        return raw


def default_base_url(provider: str) -> str:
    p = (provider or "").lower().strip()
    if p in ("dashscope", "qwen", "aliyun"):
        return "https://dashscope.aliyuncs.com/compatible-mode/v1"
    if p in ("openai",):
        return "https://api.openai.com/v1"
    return "https://api.openai.com/v1"


def default_embedding_model(provider: str) -> str:
    p = (provider or "").lower().strip()
    if p in ("dashscope", "qwen", "aliyun"):
        return "text-embedding-v4"
    if p in ("openai",):
        return "text-embedding-3-large"
    return "text-embedding-3-large"


def chat_completions_create(
    config: LLMConfig,
    messages: list[dict[str, str]],
    temperature: float = 0.2,
    max_tokens: int = 3000,
) -> str:
    api_key = config.resolve_api_key()
    url = config.base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload: dict[str, Any] = {
        "model": config.model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    r = requests.post(url, headers=headers, data=json.dumps(payload), timeout=config.timeout_s)
    if r.status_code >= 400:
        raise RuntimeError(f"LLM请求失败 {r.status_code}: {r.text[:500]}")
    data = r.json()
    return (data["choices"][0]["message"]["content"] or "").strip()


def embeddings_create(config: LLMConfig, input_texts: list[str]) -> list[list[float]]:
    texts = [x for x in (input_texts or []) if (x or "").strip()]
    if not texts:
        return []
    api_key = config.resolve_api_key()
    url = config.base_url.rstrip("/") + "/embeddings"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload: dict[str, Any] = {
        "model": config.embedding_model,
        "input": texts,
    }
    r = requests.post(url, headers=headers, data=json.dumps(payload), timeout=config.timeout_s)
    if r.status_code >= 400:
        raise RuntimeError(f"Embedding请求失败 {r.status_code}: {r.text[:500]}")
    data = r.json()
    rows = data.get("data")
    if not isinstance(rows, list):
        raise RuntimeError("Embedding响应缺少data字段")
    out: list[list[float]] = []
    for row in rows:
        emb = row.get("embedding") if isinstance(row, dict) else None
        if not isinstance(emb, list):
            raise RuntimeError("Embedding响应格式异常：embedding缺失")
        out.append([float(v) for v in emb])
    return out
