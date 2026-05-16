import torch
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import logging

from app.providers.base import LLMProvider

logger = logging.getLogger("sugar-ai")

class HuggingFaceProvider(LLMProvider):
    def __init__(self, model_name: str, quantize: bool = True, dev_mode: bool = False, **kwargs):
        super().__init__(model_name)
        self.use_quant = quantize and torch.cuda.is_available() and not dev_mode
        device = 0 if torch.cuda.is_available() and not dev_mode else -1
        dtype = torch.float16 if device == 0 else torch.float32

        if self.use_quant:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            model_obj = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                quantization_config=bnb_config,
                torch_dtype=torch.float16,
                device_map="auto"
            )
            self.pipeline = pipeline(
                "text-generation",
                model=model_obj,
                tokenizer=self.tokenizer,
                max_new_tokens=1024,
                truncation=True,
            )
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.pipeline = pipeline(
                "text-generation",
                model=self.model_name,
                tokenizer=self.tokenizer,
                max_new_tokens=1024,
                truncation=True,
                torch_dtype=dtype,
                device=device,
            )

    def generate(self, prompt: str, **kwargs) -> str:
        response = self.pipeline(
            prompt,
            max_new_tokens=kwargs.get("max_length", 1024),
            truncation=kwargs.get("truncation", True),
            repetition_penalty=kwargs.get("repetition_penalty", 1.1),
            temperature=kwargs.get("temperature", 0.7),
            top_p=kwargs.get("top_p", 0.9),
            top_k=kwargs.get("top_k", 50),
            do_sample=kwargs.get("temperature", 0.7) > 0,
            pad_token_id=self.tokenizer.eos_token_id
        )
        
        # The pipeline output typically includes the prompt in generated_text
        generated_text = response[0]["generated_text"]
        
        # Strip prompt if present
        if generated_text.startswith(prompt):
            generated_text = generated_text[len(prompt):].strip()
            
        return generated_text

    def chat_completion(self, messages: list[dict], **kwargs) -> str:
        # Some older models don't have chat templates, but modern ones do
        try:
            full_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            return self.generate(full_prompt, **kwargs)
        except Exception as e:
            logger.error(f"HuggingFace Template Error: {str(e)}")
            # Fallback for models without chat templates
            fallback_prompt = ""
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                fallback_prompt += f"{role.capitalize()}: {content}\n"
            fallback_prompt += "Assistant: "
            return self.generate(fallback_prompt, **kwargs)
