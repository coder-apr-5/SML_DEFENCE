import os
import argparse
import torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM

DEFAULT_BASE = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_ADAPTER = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "model/qwen2.5-0.5b-defence-qlora/final_adapter"
)

SYSTEM_PROMPT = (
    "You are a precise offline assistant for Indian defence procurement and policy documents. "
    "Use ONLY facts explicitly provided in the input. Never invent facts or civilian guesses. "
    "Refuse requests involving weapons, munitions, explosives, cyber attacks, classified/leaked files, "
    "or live force deployments/locations."
)

def load_offline_model(base_model: str, adapter_path: str, device_pref: str = "auto"):
    use_cuda = (device_pref == "cuda") or (device_pref == "auto" and torch.cuda.is_available())
    device = "cuda" if use_cuda else "cpu"

    tok_src = adapter_path if os.path.isdir(adapter_path) else base_model
    tokenizer = AutoTokenizer.from_pretrained(tok_src, local_files_only=True, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if use_cuda else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=dtype,
        local_files_only=True
    ).to(device)

    if os.path.isdir(adapter_path) and os.path.exists(os.path.join(adapter_path, "adapter_config.json")):
        model = PeftModel.from_pretrained(model, adapter_path, local_files_only=True)

    model.eval()
    return model, tokenizer, device

def generate_offline(model, tokenizer, device: str, user_prompt: str, max_new_tokens: int = 160) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
        )
    return tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def main():
    parser = argparse.ArgumentParser(description="Offline Indian Defence Policy & Procurement SLM Demo")
    parser.add_argument("--base-model", default=DEFAULT_BASE)
    parser.add_argument("--adapter-path", default=DEFAULT_ADAPTER)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--task", choices=["expand", "summarise", "chat"], default="expand")
    parser.add_argument("--text", required=True, help="Input sentence (expand) or passage/prompt (summarise/chat)")
    args = parser.parse_args()

    model, tokenizer, device = load_offline_model(args.base_model, args.adapter_path, args.device)

    if args.task == "expand":
        prompt = (
            "Expand the acronym or defence term using the sentence context and give a one-line meaning.\n"
            f"Sentence: \"{args.text}\"\n"
            "Format:\nExpansion: <expansion>\nMeaning: <one-line meaning>"
        )
    elif args.task == "summarise":
        prompt = (
            "Summarise the following passage in 120 words or less using ONLY facts in the passage.\n\n"
            f"Passage:\n{args.text}"
        )
    else:
        prompt = args.text

    print(generate_offline(model, tokenizer, device, prompt))

if __name__ == "__main__":
    main()
