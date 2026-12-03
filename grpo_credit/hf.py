"""Hugging Face helpers shared by the scripts (torch/transformers imported lazily)."""

from __future__ import annotations


def pick_device(name: str) -> str:
    import torch

    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class HFSampler:
    def __init__(self, model_name: str, device: str, dtype: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        torch_dtype = {"auto": "auto", "bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch_dtype).to(device).eval()

    def chat_prompt(self, text: str) -> str:
        msgs = [{"role": "user", "content": text}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def sample(self, prompts: list[str], n: int, temperature: float, max_new_tokens: int, seed: int,
               top_p: float | None = None, top_k: int | None = None,
               repetition_penalty: float | None = None) -> list[list[str]]:
        self.torch.manual_seed(seed)
        enc = self.tok([self.chat_prompt(p) for p in prompts], return_tensors="pt", padding=True).to(self.device)
        # unless overridden, top_p / top_k / repetition_penalty come from the model's generation_config
        # (Qwen2.5-Instruct: 0.8 / 20 / 1.05); match these to the GRPO trainer's settings.
        kw = {"do_sample": True, "temperature": temperature} if temperature > 0 else {
            "do_sample": False, "temperature": None, "top_p": None, "top_k": None}
        if temperature > 0:
            kw.update({k: v for k, v in {"top_p": top_p, "top_k": top_k}.items() if v is not None})
        if repetition_penalty is not None:
            kw["repetition_penalty"] = repetition_penalty
        with self.torch.no_grad():
            out = self.model.generate(
                **enc,
                **kw,
                num_return_sequences=n,
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tok.pad_token_id,
            )
        texts = self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return [texts[i * n:(i + 1) * n] for i in range(len(prompts))]
