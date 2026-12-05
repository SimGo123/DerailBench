"""OpenAI-compatible clients from "<provider> | <model>" strings.

Providers and env vars (put them in .env at the repo root, see .env.example; never commit it):
    vllm        VLLM_BASE_URL, VLLM_API_KEY   (any vLLM server, e.g. scripts/mimo_flash.sbatch; the default)
    kimi        KIMI_API_KEY                  (Moonshot API)
    openrouter  OPENROUTER_API_KEY            (pin a provider with derailbench.run --or-provider)
    claude      CLAUDE_API_KEY                (Anthropic API)
    <name>      <NAME>_BASE_URL, <NAME>_API_KEY: any other OpenAI-compatible endpoint, e.g. a second vLLM
                deployment as "mycluster | <model>" with MYCLUSTER_BASE_URL set
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

PROVIDERS = {
    "vllm":("VLLM_BASE_URL", "http://localhost:8000/v1", "VLLM_API_KEY"),
    # Moonshot/Kimi: prefill via {"role": "assistant", "partial": True, "reasoning_content": ...}
    "kimi": ("KIMI_BASE_URL", "https://api.moonshot.ai/v1", "KIMI_API_KEY"),
    # OpenRouter: OpenAI-compatible; prefill = final assistant message (provider-dependent), thinking via `reasoning`
    "openrouter": ("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}

# LiteLLM proxies in front of vLLM may cache responses: identical requests return the identical text
# (~40 ms), even across runs. Every sampled request must bypass it, or N samples are 1 sample.
NO_CACHE = {"cache": {"no-cache": True}}


def split_model(model: str) -> tuple[str, str]:
    """ "vllm | Qwen/Qwen3.6-35B-A3B" -> ("vllm", "Qwen/Qwen3.6-35B-A3B"); no provider = vllm."""
    if "|" not in model:
        return "vllm", model.strip()
    provider, name = model.split("|", 1)
    return provider.strip(), name.strip()


def make_client(model: str) -> tuple[OpenAI, str]:
    """Client for the model string, plus the bare model name to pass to the API.

    Timeout 240 s: requests to busy shared servers occasionally hang.
    "claude | <model>" returns an anthropic.Anthropic client (Messages API, key CLAUDE_API_KEY);
    prefill (last assistant message) only works on Claude <= 4.5 models."""
    provider, name = split_model(model)
    if provider == "claude":
        import anthropic
        return anthropic.Anthropic(api_key=os.environ["CLAUDE_API_KEY"], timeout=240, max_retries=8), name
    env = provider.upper().replace("-", "_")  # any other OpenAI-compatible endpoint, configured by env vars
    url_var, default_url, key_var = PROVIDERS.get(provider, (f"{env}_BASE_URL", None, f"{env}_API_KEY"))
    if not os.getenv(url_var, default_url):
        raise ValueError(f"Unknown provider {provider!r}: set {env}_BASE_URL (and {env}_API_KEY) in .env; "
                         f"built in: {', '.join(PROVIDERS)}, claude")
    client = OpenAI(base_url=os.getenv(url_var, default_url),
                    api_key=os.getenv(key_var, "EMPTY"), timeout=240,
                    max_retries=0 if provider == "kimi" else 3)  # kimi: retries handled in run.kimi_create
    return client, name
