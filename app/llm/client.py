import asyncio
import os
from typing import Any, Dict, List, Optional

import httpx
import ollama

from app.core.config import PromptConfig
from app.llm.base import LLMClient

DEFAULT_OLLAMA_TIMEOUT = 120.0


class OllamaClientError(RuntimeError):
    """Base error for Ollama client connectivity, configuration, and execution issues."""


class OllamaUnavailableError(OllamaClientError):
    """Raised when the Ollama daemon cannot be reached."""


class ModelNotInstalledError(OllamaClientError):
    """Raised when the requested model is not installed in Ollama."""


class OllamaTimeoutError(OllamaClientError):
    """Raised when an Ollama request exceeds the configured timeout."""


def _get_default_timeout() -> float:
    raw = os.getenv("PROMPTOPS_OLLAMA_TIMEOUT")
    if raw and raw.strip():
        try:
            val = float(raw.strip())
            if val > 0:
                return val
        except ValueError:
            pass
    return DEFAULT_OLLAMA_TIMEOUT


class OllamaClient(LLMClient):
    def __init__(
        self,
        timeout: Optional[float] = None,
        host: Optional[str] = None,
    ):
        self.timeout = float(timeout) if timeout is not None else _get_default_timeout()
        self.host = host
        client_kwargs: Dict[str, Any] = {"timeout": self.timeout}
        if host:
            client_kwargs["host"] = host
        self.client = ollama.AsyncClient(**client_kwargs)

    async def check_health(self, model: Optional[str] = None) -> Dict[str, Any]:
        """
        Verify Ollama server availability and optionally confirm that `model`
        is installed. Returns installed model list and matching digest metadata.
        """
        try:
            resp = await asyncio.wait_for(self.client.list(), timeout=min(self.timeout, 30.0))
        except (asyncio.TimeoutError, httpx.TimeoutException) as exc:
            raise OllamaTimeoutError(
                f"Timed out checking Ollama availability after {min(self.timeout, 30.0)}s."
            ) from exc
        except Exception as exc:
            raise OllamaUnavailableError(
                f"Ollama server is unreachable or failed health check: {exc}"
            ) from exc

        raw_models = getattr(resp, "models", None)
        if raw_models is None and isinstance(resp, dict):
            raw_models = resp.get("models", [])

        installed: List[Dict[str, Optional[str]]] = []
        for item in raw_models or []:
            if isinstance(item, dict):
                name = item.get("model") or item.get("name")
                digest = item.get("digest")
            else:
                name = getattr(item, "model", None) or getattr(item, "name", None)
                digest = getattr(item, "digest", None)
            if name:
                installed.append({"model": str(name), "digest": str(digest) if digest else None})

        installed_names = [m["model"] for m in installed]
        result: Dict[str, Any] = {
            "available": True,
            "installed_models": installed_names,
            "requested_model": model,
            "model_installed": None,
            "model_digest": None,
        }

        if model is not None:
            matched = next((m for m in installed if m["model"] == model), None)
            if matched is None:
                raise ModelNotInstalledError(
                    f"Requested model '{model}' is not installed in Ollama. "
                    f"Installed models: {installed_names}"
                )
            result["model_installed"] = True
            result["model_digest"] = matched["digest"]

        return result

    async def generate(
        self,
        prompt_config: PromptConfig,
        user_input: str,
    ) -> str:
        try:
            response = await asyncio.wait_for(
                self.client.chat(
                    model=prompt_config.model,
                    messages=[
                        {
                            "role": "system",
                            "content": prompt_config.system_prompt,
                        },
                        {
                            "role": "user",
                            "content": user_input,
                        },
                    ],
                    options={
                        "temperature": prompt_config.temperature,
                        "num_predict": prompt_config.max_tokens,
                    },
                ),
                timeout=self.timeout,
            )
        except (asyncio.TimeoutError, httpx.TimeoutException) as exc:
            raise OllamaTimeoutError(
                f"Ollama inference timed out after {self.timeout}s for model '{prompt_config.model}'."
            ) from exc
        except (httpx.ConnectError, ConnectionError) as exc:
            raise OllamaUnavailableError(
                f"Failed to connect to Ollama during inference for model '{prompt_config.model}': {exc}"
            ) from exc

        return response["message"]["content"]
