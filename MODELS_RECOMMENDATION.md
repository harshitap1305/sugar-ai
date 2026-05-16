# Sugar Labs: AI Model Recommendations

Based on the research and implementation of the model-agnostic `LLMProvider` abstraction, we can now natively support a vast array of models. As requested, here is a curated list of **7 high-performing, small-scale models** (under ~8 Billion parameters) perfectly suited for educational environments, coding tasks, and resource-constrained deployment.

## 1. Qwen 2.5 Coder (3B & 1.5B)
*   **Provider Route:** Local (HuggingFace) or `ollama/qwen2.5-coder:3b` via LiteLLM
*   **Parameters:** 1.5B / 3B
*   **Why it's Recommended:** Qwen 2.5 Coder is the current state-of-the-art in small models specifically optimized for programming and debugging. The 3B model is small enough to run on standard educational laptops while significantly outperforming much larger general-purpose models in coding tasks.

## 2. Microsoft Phi-4-mini 
*   **Provider Route:** Local (HuggingFace) or `ollama/phi4-mini`
*   **Parameters:** 3.8B
*   **Why it's Recommended:** Microsoft's Phi models are trained heavily on synthetic, textbook-quality data. Phi-4-mini demonstrates exceptional "reasoning density" and logical step-by-step problem solving, making it an ideal pedagogical tool for computer science students.

## 3. Google Gemma 3 (4B-IT)
*   **Provider Route:** `gemini/gemma-3-4b-it` (LiteLLM) or Local (HuggingFace)
*   **Parameters:** 4B
*   **Why it's Recommended:** Built on the same architecture as Gemini, Gemma 3 natively supports multimodal processing. This versatility is excellent for education, as it can be adapted later for image-based educational queries, alongside possessing a highly conversational tone.

## 4. Meta Llama 3.2 (3B-Instruct)
*   **Provider Route:** Local (HuggingFace) or `ollama/llama3.2:3b`
*   **Parameters:** 3B
*   **Why it's Recommended:** Llama 3.2 is one of the most reliable general-purpose instruction-tuned models. It responds predictably, handles RAG context well, and its tokenizer is highly efficient.

## 5. Mistral Nemo (12B) / Ministral (8B)
*   **Provider Route:** Local (HuggingFace) or `ollama/mistral-nemo`
*   **Parameters:** 8B - 12B
*   **Why it's Recommended:** If the deployment environment has slightly more resources (e.g., 8-12GB VRAM), Mistral Nemo offers a massive 128k context window. This is highly beneficial for the RAG pipeline when querying large codebases or entire textbooks.

## 6. OpenAI `gpt-4o-mini`
*   **Provider Route:** `gpt-4o-mini` via LiteLLM
*   **Parameters:** Cloud API
*   **Why it's Recommended:** For schools or organizations that *do* have API credits and want zero local hardware overhead, `gpt-4o-mini` is extremely cheap, blazing fast, and highly capable at complex logical reasoning and coding tasks.

## 7. Anthropic `claude-3-haiku`
*   **Provider Route:** `claude-3-haiku-20240307` via LiteLLM
*   **Parameters:** Cloud API
*   **Why it's Recommended:** Haiku is heavily favored by developers for fast, accurate code generation and explanation. It fits perfectly into the LiteLLM pipeline for enterprise or credited users who want best-in-class performance.

---

### Deployment Strategy
Thanks to the new abstraction layer, switching between these models is as simple as updating the `.env` file:
```env
# Example 1: Using local Ollama for free, private inference
DEV_MODEL_NAME="ollama/qwen2.5-coder:3b"

# Example 2: Using OpenAI API credits
PROD_MODEL_NAME="gpt-4o-mini"
OPENAI_API_KEY="sk-..."
```
