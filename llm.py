"""Small wrappers so that every model has the same interface:

    llm = get_llm("gemini")                      # closed-source, via the Gemini API
    llm = get_llm("hf:Qwen/Qwen3-4B-Instruct-2507")  # open-source, runs locally / in Colab
    text = llm.generate(prompt)

Both use temperature 0 (greedy decoding) so results are reproducible.
"""

import json
import os
import re
import time

from dotenv import load_dotenv

load_dotenv()  # reads GEMINI_API_KEY etc. from the .env file, if there is one


class GeminiLLM:
    def __init__(self, model=None):
        from google import genai  # imported here so the open-model path does not need it
        from google.genai import types

        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key or api_key == "paste-your-key-here":
            raise RuntimeError("No GEMINI_API_KEY found. Copy .env.example to .env and add your key (see README).")
        timeout_ms = int(float(os.environ.get("API_TIMEOUT_SEC", "90")) * 1000)
        self.client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=timeout_ms))
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-flash-latest")
        self.delay = float(os.environ.get("CALL_DELAY", "5"))
        self.name = f"gemini:{self.model}"

    def generate(self, prompt, max_retries=5):
        from google.genai import errors, types

        # Gemma models on the Gemini API do not support JSON response_mime_type; parse_json handles them.
        cfg_kwargs = {"temperature": 0}
        if not self.model.startswith("gemma"):
            cfg_kwargs["response_mime_type"] = "application/json"
        config = types.GenerateContentConfig(**cfg_kwargs)
        for attempt in range(max_retries):
            try:
                response = self.client.models.generate_content(model=self.model, contents=prompt, config=config)
                time.sleep(self.delay)  # stay under the free-tier rate limit
                return response.text
            except errors.APIError as error:
                if error.code not in (429, 500, 503):  # e.g. 400 "API key not valid": retrying will not help
                    raise
                wait = 30 * (attempt + 1)
                print(f"  Gemini error ({error}). Retrying in {wait}s ...", flush=True)
                time.sleep(wait)
            except Exception as error:
                if "timeout" not in str(error).lower() and "timed out" not in str(error).lower():
                    raise
                wait = 15 * (attempt + 1)
                print(f"  Gemini timeout ({error}). Retrying in {wait}s ...", flush=True)
                time.sleep(wait)
        raise RuntimeError("Gemini kept failing, see the errors above.")


class HuggingFaceLLM:
    """Open-source model through Hugging Face transformers. Needs a GPU (e.g. Colab T4)."""

    def __init__(self, model_id):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto")
        self.name = f"hf:{model_id}"

    def generate(self, prompt, max_new_tokens=2048):
        messages = [{"role": "user", "content": prompt}]
        # enable_thinking=False switches off Qwen3's long "thinking" output; other models ignore it
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True, enable_thinking=False
        ).to(self.model.device)
        output = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)


def get_llm(name):
    if name == "gemini" or name.startswith("gemini:"):
        return GeminiLLM(name.split(":", 1)[1] if ":" in name else None)
    if name.startswith("hf:"):
        return HuggingFaceLLM(name[3:])
    raise ValueError(f"Unknown model '{name}'. Use 'gemini', 'gemini:<model-name>' or 'hf:<huggingface-id>'.")


def parse_json(text):
    """Models sometimes wrap JSON in ```json ... ``` or add text around it. Extract the JSON part."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)  # drop reasoning blocks, if any
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        return json.loads(text[start:end + 1])
