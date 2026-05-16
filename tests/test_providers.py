import pytest
from unittest.mock import patch, MagicMock

from app.providers import get_provider
from app.providers.litellm_provider import LiteLLMProvider
from app.providers.huggingface import HuggingFaceProvider
from app.providers.base import LLMProvider

def test_provider_factory_routing():
    """Test that the factory method routes to the correct provider based on prefix"""
    
    # API models should route to LiteLLM
    litellm_models = [
        "ollama/llama3.2",
        "gpt-4o-mini",
        "gemini-2.5-flash",
        "claude-3-haiku-20240307"
    ]
    
    for model in litellm_models:
        provider = get_provider(model)
        assert isinstance(provider, LiteLLMProvider), f"Model {model} should use LiteLLMProvider"

    # Local HF models should route to HuggingFace
    hf_models = [
        "Qwen/Qwen2.5-Coder-3B-Instruct",
        "microsoft/phi-4-mini"
    ]
    
    # We patch HuggingFaceProvider init to avoid loading actual weights during testing
    with patch('app.providers.huggingface.HuggingFaceProvider.__init__', return_value=None):
        for model in hf_models:
            provider = get_provider(model)
            assert isinstance(provider, HuggingFaceProvider), f"Model {model} should use HuggingFaceProvider"


@patch('app.providers.litellm_provider.litellm.completion')
def test_litellm_provider_generation(mock_completion):
    """Test that LiteLLM provider formats messages correctly for simple generation"""
    # Setup mock response
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "Test response"
    mock_completion.return_value = mock_response

    provider = LiteLLMProvider("ollama/test-model")
    result = provider.generate("Hello world")
    
    assert result == "Test response"
    mock_completion.assert_called_once()
    kwargs = mock_completion.call_args[1]
    
    assert kwargs["model"] == "ollama/test-model"
    assert kwargs["messages"] == [{"role": "user", "content": "Hello world"}]


@patch('app.providers.litellm_provider.litellm.completion')
def test_litellm_provider_chat(mock_completion):
    """Test that LiteLLM provider handles chat messages"""
    # Setup mock response
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "Chat response"
    mock_completion.return_value = mock_response

    provider = LiteLLMProvider("gpt-3.5-turbo")
    
    messages = [
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": "Help me code"}
    ]
    
    result = provider.chat_completion(messages)
    
    assert result == "Chat response"
    mock_completion.assert_called_once()
    kwargs = mock_completion.call_args[1]
    
    assert kwargs["messages"] == messages
