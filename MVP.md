# Sugar AI Optimization MVP - Technical Documentation

This document outlines the architectural changes, technical decisions, and code implementations completed to address the DMP 2026 Sugar AI Optimization requirements.

## 1. Problem Statement & Objectives

The `sugar-ai` application was heavily reliant on hardcoded Hugging Face pipelines (`AutoModelForCausalLM` and `BitsAndBytesConfig`), meaning it only natively supported downloading and running models directly via GPU. 

The primary goals of this MVP were to:
1. Make the AI architecture **model-agnostic** (plug-and-play).
2. Enable support for users lacking GPU hardware by integrating cloud APIs or local CPU execution engines (like Ollama).
3. Recommend and support 5-7 open-source models tailored for education.
4. **Optimize token usage** in the Retrieval-Augmented Generation (RAG) pipeline to reduce context window exhaustion.
5. Provide an automated testing framework for the architecture.

---

## 2. The Abstraction Layer (Model-Agnostic Engine)

To decouple the model inference logic from the main application (`ai.py`), we implemented the **Provider Pattern**. We created a new module structure at `app/providers/`.

### 2.1 `LLMProvider` Base Class (`app/providers/base.py`)
*   **Decision:** Define a uniform interface that any LLM backend must implement.
*   **Implementation:** The base class requires `generate()` and `chat_completion()` methods. It also overrides the Python `__call__()` dunder method so that instances of the provider behave like a Hugging Face pipeline when injected into existing `langchain` LCEL chains (e.g., `chain | self.model | extract_answer`).

### 2.2 `HuggingFaceProvider` (`app/providers/huggingface.py`)
*   **Decision:** Maintain backward compatibility for users running on local GPUs who rely on 4-bit quantization and direct `transformers` loading.
*   **Implementation:** We migrated the legacy `BitsAndBytesConfig` and `pipeline` initialization from `ai.py` into this specific provider. It preserves the exact functionality of the original codebase but encapsulates it safely behind the standard `LLMProvider` interface.

### 2.3 `LiteLLMProvider` (`app/providers/litellm_provider.py`)
*   **Decision:** Integrate the `litellm` library as a universal adapter.
*   **Implementation:** LiteLLM provides a standardized OpenAI-compatible interface for over 100+ LLMs. By writing a LiteLLM provider wrapper, `sugar-ai` instantly gained the ability to route requests to:
    *   **Cloud API Models:** e.g., `gpt-4o-mini`, `gemini-2.5-flash`, Anthropic models.
    *   **Local Executables:** e.g., `ollama/qwen2.5-coder:3b`.
*   **Why LiteLLM?** The problem statement explicitly required enabling organizations to use their own credits/APIs, while also supporting open-source models. LiteLLM solves both requirements with a single, highly maintained dependency.

### 2.4 The Factory Pattern (`app/providers/__init__.py`)
*   **Decision:** Automatically determine the correct execution backend based solely on the requested model name.
*   **Implementation:** A `get_provider()` factory function inspects the `model_name` string. If it detects a prefix like `ollama/`, `gpt-`, or `gemini-`, it instantiates the `LiteLLMProvider`. If the string looks like a standard Hugging Face model repository (e.g., `Qwen/Qwen2-1.5B-Instruct`), it falls back to the `HuggingFaceProvider`.

---

## 3. RAG Token Optimization

### 3.1 Document Chunking (`ai.py`)
*   **Issue:** The original `setup_vectorstore` function parsed PDFs and Text files and injected the *entire* parsed document directly into FAISS. During RAG retrieval, massive walls of text were passed into the prompt template, blowing past the `max_tokens` limits of smaller models and causing extremely slow generation times.
*   **Implementation:** We imported `RecursiveCharacterTextSplitter` from `langchain-text-splitters`. 
*   **Decision:** We set `chunk_size=500` and `chunk_overlap=50`. Now, documents are broken into bite-sized, semantically cohesive paragraphs. When FAISS retrieves context for a question, it only retrieves the most relevant *paragraphs*, rather than the entire file. This drastically reduces the context window size, saves tokens, and speeds up inference on limited educational hardware.

### 3.2 Output Extraction Simplification
*   **Implementation:** The `extract_answer_from_output` function was refactored. Since different pipelines (Hugging Face pipelines vs. LiteLLM APIs) return data in vastly different dictionary structures, we standardized the providers to simply return plain `str` text. This allowed us to strip away complex dictionary parsing logic in `ai.py`, making it less brittle and easier to maintain.

---

## 4. Test Models and Recommendations

*   **Implementation:** Created the `MODELS_RECOMMENDATION.md` artifact to formally answer the DMP requirement. 
*   **Selection Rationale:** We selected 7 models focusing on parameters sizes under 8B (Qwen 2.5 3B, Phi-4-mini 3.8B, Gemma 3 4B, Llama 3.2 3B). These were chosen because they can realistically run on school laptops via Ollama, while models like Qwen provide best-in-class coding performance.

---

## 5. Automated Test Suite

*   **Decision:** Build a suite using `pytest` and `unittest.mock` to validate architectural routing without requiring live models or GPUs.
*   **Implementation (`tests/test_providers.py`):** Asserts that the factory routing correctly delegates `ollama/` strings to LiteLLM and repo strings to Hugging Face. Verifies that the providers format messages correctly for API dispatch.
*   **Implementation (`tests/test_ai.py`):** Verifies that the RAG pipeline correctly initializes the `RecursiveCharacterTextSplitter` with the optimized token parameters, ensuring no regressions break the new token-saving feature.

## Conclusion

The `sugar-ai` MVP successfully transitions the system from a rigid, GPU-dependent tool into a flexible, model-agnostic API. Schools can now choose whether they want to run a quantized Hugging Face model locally, run an Ollama instance on CPU, or plug in a cloud API key, all without altering a single line of backend logic.
