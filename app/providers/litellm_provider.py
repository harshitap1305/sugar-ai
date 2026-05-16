import litellm
import logging
from app.providers.base import LLMProvider

logger = logging.getLogger("sugar-ai")

class LiteLLMProvider(LLMProvider):
    def __init__(self, model_name: str, **kwargs):
        # LiteLLM automatically maps model prefixes like 'ollama/llama3' or 'gpt-4o'
        super().__init__(model_name)

    def generate(self, prompt: str, **kwargs) -> str:
        messages = [{"role": "user", "content": prompt}]
        return self.chat_completion(messages, **kwargs)
        
    def chat_completion(self, messages: list[dict], **kwargs) -> str:
        try:
            # Note: We filter kwargs to what litellm generally supports to avoid exceptions
            response = litellm.completion(
                model=self.model_name,
                messages=messages,
                max_tokens=kwargs.get("max_length", kwargs.get("max_new_tokens", 1024)),
                temperature=kwargs.get("temperature", 0.7),
                top_p=kwargs.get("top_p", 0.9),
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"LiteLLM Error: {str(e)}")
            raise e
