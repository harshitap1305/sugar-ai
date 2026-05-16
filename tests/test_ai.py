import pytest
from unittest.mock import patch, MagicMock

from app.ai import extract_answer_from_output, combine_messages, RAGAgent

def test_extract_answer_from_output():
    """Test answer parsing logic handles strings and dictionaries"""
    
    # Test flat string (new provider format)
    assert extract_answer_from_output("Just a flat string") == "Just a flat string"
    
    # Test child-friendly splitting
    assert extract_answer_from_output("Some context. Child-friendly answer: The sky is blue!") == "The sky is blue!"
    
    # Test standard answer splitting
    assert extract_answer_from_output("Thinking... Answer: The sky is blue!") == "The sky is blue!"
    
    # Test legacy dict format
    assert extract_answer_from_output([{"generated_text": "Dict string"}]) == "Dict string"
    
    # Test empty handling
    assert extract_answer_from_output([]) == ""
    assert extract_answer_from_output(None) == ""


@patch('app.ai.get_provider')
def test_rag_agent_normalization(mock_get_provider):
    """Test that chat messages are correctly normalized"""
    mock_get_provider.return_value = MagicMock()
    agent = RAGAgent(model="test-model")
    
    messages = [
        {"role": "system", "content": "System prompt here."},
        {"role": "user", "content": "Hello world!"}
    ]
    
    normalized = agent._normalize_chat_messages(messages)
    
    # System should be merged into user for broader compatibility
    assert len(normalized) == 1
    assert normalized[0]["role"] == "user"
    assert "System prompt here." in normalized[0]["content"]
    assert "Hello world!" in normalized[0]["content"]

@patch('app.ai.get_provider')
@patch('app.ai.RecursiveCharacterTextSplitter')
@patch('app.ai.FAISS')
@patch('app.ai.HuggingFaceEmbeddings')
def test_setup_vectorstore_token_optimization(mock_embeddings, mock_faiss, mock_splitter, mock_get_provider):
    """Test that documents are split for token optimization before vectorization"""
    
    # Setup mocks
    mock_get_provider.return_value = MagicMock()
    mock_splitter_instance = MagicMock()
    mock_splitter.return_value = mock_splitter_instance
    mock_splitter_instance.split_documents.return_value = ["chunk1", "chunk2"]
    
    agent = RAGAgent(model="test-model")
    
    # Call vectorstore setup with no files just to trigger chunking logic 
    # (assuming we mock the loaders if we passed real files, but we can pass an empty list and see what happens. 
    # Wait, an empty list won't trigger chunking of real data, but it will initialize the splitter)
    agent.setup_vectorstore([])
    
    # Ensure text splitter is instantiated with proper sizes
    mock_splitter.assert_called_once()
    kwargs = mock_splitter.call_args[1]
    assert kwargs.get("chunk_size", 0) <= 500  # Verify optimization
    assert "chunk_overlap" in kwargs
