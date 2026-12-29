"""Groq LLM client configuration for primary reasoning and fast auxiliary tasks."""

from __future__ import annotations

import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

from src.config.settings import DEFAULT_LLM_MODEL, ENV_FILE, FAST_LLM_MODEL

load_dotenv(ENV_FILE)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

llm = init_chat_model(
    DEFAULT_LLM_MODEL,
    api_key=GROQ_API_KEY,
    temperature=0.1,
    max_retries=2,
    timeout=60,
)

fast_llm = init_chat_model(
    FAST_LLM_MODEL,
    api_key=GROQ_API_KEY,
    temperature=0.1,
    max_retries=2,
    timeout=60,
)
