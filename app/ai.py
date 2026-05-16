"""
AI functionality for Sugar-AI, including RAG and LLM components.
"""
import os
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from typing import Optional, List
import app.prompts as prompts
from app.config import settings
from app.providers import get_provider
import logging
logger = logging.getLogger("sugar-ai")

def format_docs(docs):
    """Return document content separated by newlines"""
    return "\n\n".join(doc.page_content for doc in docs)

def combine_messages(x):
    """Combine message content with newlines"""
    if hasattr(x, "to_messages"):
        return "\n".join(msg.content for msg in x.to_messages())
    return str(x)

def extract_answer_from_output(outputs):
    """Extract the answer text from model output safely."""
    if not outputs:
        return ""

    if isinstance(outputs, str):
        generated_text = outputs
    else:
        # Fallback if outputs is still a list/dict somehow
        first = outputs[0] if isinstance(outputs, list) else outputs
        generated_text = first.get("generated_text", "") if isinstance(first, dict) else str(outputs)

    if "Child-friendly answer:" in generated_text:
        return generated_text.split("Child-friendly answer:")[-1].strip()

    if "Answer:" in generated_text:
        return generated_text.split("Answer:")[-1].strip()

    # Sometimes the model rambles after a double newline
    if "\n\n" in generated_text:
        candidate = generated_text.split("\n\n")[0].strip()
        if len(candidate) > 10:
            return candidate

    # Fallback: return the full generated text trimmed.
    return generated_text.strip()


class RAGAgent:
    """Retrieval-Augmented Generation agent for Sugar-AI"""

    def __init__(self, model: Optional[str] = None, quantize: bool = True):
        # 1) Determine model name with clear precedence:
        #    explicit argument > DEV_MODEL_NAME (if DEV_MODE) > PROD_MODEL_NAME > DEFAULT_MODEL
        if model:
            self.model_name = model
            logger.info("Using explicit model argument: %s", self.model_name)
        else:
            if getattr(settings, "DEV_MODE", False):
                self.model_name = getattr(settings, "DEV_MODEL_NAME", settings.DEFAULT_MODEL)
                logger.info("DEV_MODE active: using model %s", self.model_name)
            else:
                self.model_name = getattr(settings, "PROD_MODEL_NAME", settings.DEFAULT_MODEL)
                logger.info("Using production model %s", self.model_name)

        # 2) Initialize the model provider abstraction
        dev_mode = getattr(settings, "DEV_MODE", False)
        self.model = get_provider(self.model_name, quantize=quantize, dev_mode=dev_mode)
        self.simplify_model = self.model

        self.retriever: Optional[FAISS] = None

        self.prompt = ChatPromptTemplate.from_template(prompts.PROMPT_TEMPLATE)
        self.child_prompt = ChatPromptTemplate.from_template(prompts.CHILD_FRIENDLY_PROMPT)
        self.debug_prompt = ChatPromptTemplate.from_template(prompts.CODE_DEBUG_PROMPT)
        self.context_prompt = ChatPromptTemplate.from_template(prompts.CODE_CONTEXT_PROMPT)
        self.kids_debug_prompt = ChatPromptTemplate.from_template(prompts.KIDS_DEBUG_PROMPT)
        self.kids_context_prompt = ChatPromptTemplate.from_template(prompts.KIDS_CONTEXT_PROMPT)

    def set_model(self, model: str) -> None:
        """Update the model used by the agent"""
        self.model_name = model
        dev_mode = getattr(settings, "DEV_MODE", False)
        self.model = get_provider(self.model_name, quantize=True, dev_mode=dev_mode)
        self.simplify_model = self.model

    def setup_vectorstore(self, file_paths: List[str]) -> Optional[FAISS]:
        """Load documents and create a vector store for retrieval"""
        all_documents = []
        for file_path in file_paths:
            if os.path.exists(file_path):
                if file_path.endswith(".pdf"):
                    loader = PyMuPDFLoader(file_path)
                else:
                    loader = TextLoader(file_path)
                documents = loader.load()
                all_documents.extend(documents)

        # Optimization: Split the text into smaller chunks for token efficiency
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            length_function=len,
            is_separator_regex=False,
        )
        split_docs = text_splitter.split_documents(all_documents)

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        if not split_docs:
            logger.warning("No documents found for vectorstore!")
            return None

        vector_store = FAISS.from_documents(split_docs, embeddings)
        self.retriever = vector_store.as_retriever(search_kwargs={"k": 3})
        return self.retriever

    def get_relevant_document(self, query: str, threshold: float = 0.5):
        """Get the most relevant document for a query"""
        if not self.retriever:
            return None, 0.0
            
        results = self.retriever.invoke(query)
        if results:
            top_result = results[0]
            # Since FAISS doesn't directly return similarity scores natively through this interface,
            # we rely on the nearest neighbor. A more robust implementation would use similarity_search_with_score.
            # Assuming it's relevant if it was retrieved as top 1.
            return top_result, 1.0 
        return None, 0.0

    def debug(self, code: str, context: bool) -> str:
        """
        Debugging chain (dual-chain):
        Chain 1 - Debugging suggestion: code → debug prompt → combine → model → extract answer
        Chain 2 - Kid friendly formatting: answer → kids_debug prompt → combine → model → extract answer
        """
        debug_chain = (
            self.debug_prompt
            | combine_messages
            | self.model
            | extract_answer_from_output
            | self.kids_debug_prompt
            | combine_messages
            | self.model
            | extract_answer_from_output
        )

        """
        Contextualization chain (dual-chain):
        Chain 1 - Context generation: code → context prompt → combine → model → extract answer
        Chain 2 - Kid friendly formatting: answer → kids_context prompt → combine → model → extract answer
        """
        context_chain = (
            self.context_prompt
            | combine_messages
            | self.model
            | extract_answer_from_output
            | self.kids_context_prompt
            | combine_messages
            | self.model
            | extract_answer_from_output
        )

        if context:
            context_response = context_chain.invoke({"code": code})
            return context_response

        debug_response = debug_chain.invoke({"code": code})
        return debug_response

    def run(self, question: str) -> str:
        """Process a question through the RAG pipeline"""
        # If retriever is empty, skip context injection
        if not self.retriever:
            chain_input = question
            first_chain = (
                self.prompt
                | combine_messages
                | self.model
                | extract_answer_from_output
            )
            first_response = first_chain.invoke({"question": question, "context": ""})
        else:
            # build chain components
            chain_input = {
                "context": self.retriever | format_docs,
                "question": RunnablePassthrough()
            }

            # first chain: prompt -> combine messages -> model -> extract answer
            first_chain = (
                chain_input
                | self.prompt
                | combine_messages
                | self.model
                | extract_answer_from_output
            )

            doc_result, _ = self.get_relevant_document(question)
            if doc_result:
                first_response = first_chain.invoke({
                    "question": question,
                    "context": doc_result.page_content
                })
            else:
                first_response = first_chain.invoke(question)

        # second chain for making answer child-friendly
        second_chain = (
            {"original_answer": lambda x: x}
            | self.child_prompt
            | combine_messages
            | self.simplify_model
            | extract_answer_from_output
        )

        final_response = second_chain.invoke(first_response)
        return final_response

    def run_with_custom_prompt(self, question: str, custom_prompt: str, 
                             max_length: int = 1024, truncation: bool = True,
                             repetition_penalty: float = 1.1, temperature: float = 0.7,
                             top_p: float = 0.9, top_k: int = 50) -> str:
        """Process a question with custom prompt and generation parameters (no RAG)"""

        # Combine custom prompt with question
        full_prompt = f"{custom_prompt}\n\nQuestion: {question}\nAnswer:"

        # Generate response with custom parameters
        try:
            generated_text = self.model.generate(
                full_prompt,
                max_length=max_length,
                truncation=truncation,
                repetition_penalty=repetition_penalty,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k
            )

            return extract_answer_from_output(generated_text)
        except Exception as e:
            raise Exception(f"Error generating response with custom prompt: {str(e)}")

    def _normalize_chat_messages(self, messages: list[dict]) -> list[dict]:
        """
        Normalize messages to standard roles.
        """
        # Providers like LiteLLM already normalize roles based on the target model.
        # But for HuggingFace pipeline, we might need some tweaks if they are strict.
        # We can pass them as is, and the provider will handle it.
        
        # Filter out system messages and find first non-system message
        system_content = ""
        for msg in messages:
            if msg.get("role") == "system" and msg.get("content"):
                system_content = msg["content"]
                break

        non_system_messages = [msg for msg in messages if msg.get("role") != "system"]

        if not non_system_messages:
            return []

        normalized = []
        first_role = non_system_messages[0].get("role")

        # If first message is assistant and we have system content, add system as user message
        if first_role == "assistant" and system_content:
            normalized.append({"role": "user", "content": system_content})

        # Process all non-system messages
        for i, msg in enumerate(non_system_messages):
            role = msg.get("role")
            content = msg.get("content", "")

            # Merge system into first user message (if first message is user)
            if role == "user" and i == 0 and first_role == "user" and system_content:
                content = f"{system_content}\n\n{content}"

            normalized.append({"role": role, "content": content})

        return normalized

    def run_chat_completion(self, messages: list, 
                        max_length: int = 1024, truncation: bool = True,
                        repetition_penalty: float = 1.1, temperature: float = 0.7,
                        top_p: float = 0.9, top_k: int = 50) -> str:
        """
        Process chat messages with chat template format and generation parameters.
        """

        # Normalize messages
        chat = self._normalize_chat_messages(messages)
        
        try:
            answer = self.model.chat_completion(
                chat,
                max_length=max_length,
                truncation=truncation,
                repetition_penalty=repetition_penalty,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k
            )

            # Clean output if it echoes prompt parts
            if "\nAnswer:" in answer:
                answer = answer.split("\nAnswer:")[-1].strip()

            return answer

        except Exception as e:
            raise Exception(f"Error generating chat completion: {str(e)}")
