import logging
from app.providers.base import LLMProvider
from app.providers.huggingface import HuggingFaceProvider
from app.providers.litellm_provider import LiteLLMProvider

logger = logging.getLogger("sugar-ai")

def get_provider(model_name: str, quantize: bool = True, dev_mode: bool = False, **kwargs) -> LLMProvider:
    """
    Factory function to instantiate the correct provider based on model_name prefix.
    If the model name contains 'ollama/', 'gpt-', 'claude-', 'gemini-', or we want
    to force API mode, we route to LiteLLMProvider.
    Otherwise, we route to HuggingFaceProvider for local GPU execution.
    """
    
    # Simple heuristic to distinguish API/LiteLLM models from HuggingFace paths
    litellm_prefixes = ["ollama/", "gpt-", "claude-", "gemini-", "vertex_ai/", "groq/", "bedrock/"]
    
    use_litellm = any(model_name.lower().startswith(prefix) for prefix in litellm_prefixes)
    
    if use_litellm:
        logger.info(f"Routing model {model_name} to LiteLLMProvider")
        return LiteLLMProvider(model_name=model_name, **kwargs)
    else:
        logger.info(f"Routing model {model_name} to HuggingFaceProvider")
        return HuggingFaceProvider(model_name=model_name, quantize=quantize, dev_mode=dev_mode, **kwargs)
