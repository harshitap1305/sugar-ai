from abc import ABC, abstractmethod
from typing import Any, Dict, List

class LLMProvider(ABC):
    """Abstract base class for Language Model Providers"""
    def __init__(self, model_name: str, **kwargs):
        self.model_name = model_name

    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate response given a string prompt"""
        pass
        
    @abstractmethod
    def chat_completion(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """Generate response given chat messages"""
        pass

    def __call__(self, prompt: str, **kwargs) -> str:
        """Allow the provider to be called directly like a function for LangChain compatibility"""
        return self.generate(prompt, **kwargs)
