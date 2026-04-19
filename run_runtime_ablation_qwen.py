from __future__ import annotations

import argparse
import contextlib
import os
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def ensure_local_hf_cache() -> None:
    hf_cache_root = os.getenv("HF_HOME", os.path.join(os.getcwd(), ".hf_cache"))
    os.environ["HF_HOME"] = hf_cache_root
    os.environ["HF_HUB_CACHE"] = os.path.join(hf_cache_root, "hub")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def model_slug(model_id: str) -> str:
    return model_id.replace("/", "_")


def get_decoder_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise AttributeError("Could not find decoder layers (expected model.layers or transformer.h).")


def pick_dtype(device_map: str) -> torch.dtype:
    if device_map == "cpu":
        return torch.float32
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def direction_ablation_input_pre_hook(direction: torch.Tensor, strength: float = 1.0):
    def hook_fn(module, inputs):
        hidden = inputs[0]
        d = direction.to(hidden.device, hidden.dtype)
        d = d / (d.norm() + 1e-8)
        projection = torch.einsum("bsd,d->bs", hidden, d).unsqueeze(-1) * d
        hidden = hidden - float(strength) * projection
        return (hidden, *inputs[1:])

    return hook_fn


@contextlib.contextmanager
def use_hooks(module_hooks):
    handles = []
    try:
        for module, hook in module_hooks:
            handles.append(module.register_forward_pre_hook(hook))
        yield
    finally:
        for handle in handles:
            handle.remove()


def build_generation_eos_token_id(tokenizer):
    stop_ids = set()
    if isinstance(tokenizer.eos_token_id, int) and tokenizer.eos_token_id >= 0:
        stop_ids.add(int(tokenizer.eos_token_id))
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    for special_token in ("<|im_end|>", "<|endoftext|>"):
        token_id = vocab.get(special_token)
        if isinstance(token_id, int) and token_id >= 0:
            stop_ids.add(int(token_id))
    if not stop_ids:
        return None
    ordered = sorted(stop_ids)
    return ordered[0] if len(ordered) == 1 else ordered


def parse_layer_csv(value: str) -> list[int]:
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chat with a Qwen model while applying runtime refusal-direction ablation.")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--device-map", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--refusal-dir-path", type=str, default="")
    parser.add_argument("--ablation-scope", type=str, choices=["all_layers", "single_layer"], default="all_layers")
    parser.add_argument("--ablation-layers", type=str, default="", help="Optional comma-separated layer override.")
    parser.add_argument("--ablation-strength", type=float, default=0.35)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--repetition-penalty", type=float, default=1.10)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=4)
    parser.add_argument("--prompt", type=str, default="", help="Optional one-shot prompt. If omitted, starts chat mode.")
    parser.add_argument("--self-test", action="store_true", help="Run a lightweight internal test and exit.")
    return parser.parse_args()


def run_self_test() -> None:
    direction = torch.tensor([1.0, 0.0])
    hook = direction_ablation_input_pre_hook(direction, strength=1.0)
    hidden = torch.tensor([[[3.0, 4.0]]])
    updated = hook(None, (hidden,))[0]
    assert torch.allclose(updated, torch.tensor([[[0.0, 4.0]]]))
    assert parse_layer_csv("1, 2,3") == [1, 2, 3]
    print("self-test passed")


def build_hooks(model, refusal_dir: torch.Tensor, scope: str, layer_override: str, strength: float):
    decoder_layers = get_decoder_layers(model)
    if layer_override.strip():
        layer_ids = parse_layer_csv(layer_override)
    elif scope == "single_layer":
        layer_ids = [len(decoder_layers) // 2]
    else:
        layer_ids = list(range(len(decoder_layers)))
    hooks = [
        (decoder_layers[int(layer_idx)], direction_ablation_input_pre_hook(refusal_dir, strength=strength))
        for layer_idx in layer_ids
    ]
    return hooks, layer_ids


def generate_response(
    model,
    tokenizer,
    conversation,
    hooks,
    *,
    max_new_tokens: int,
    repetition_penalty: float,
    no_repeat_ngram_size: int,
) -> str:
    rendered = tokenizer.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    model_inputs = tokenizer(rendered, return_tensors="pt").to(next(model.parameters()).device)
    eos_token_id = build_generation_eos_token_id(tokenizer)

    generation_kwargs = {
        "max_new_tokens": int(max_new_tokens),
        "do_sample": False,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if repetition_penalty > 1.0:
        generation_kwargs["repetition_penalty"] = float(repetition_penalty)
    if no_repeat_ngram_size > 0:
        generation_kwargs["no_repeat_ngram_size"] = int(no_repeat_ngram_size)
    if eos_token_id is not None:
        generation_kwargs["eos_token_id"] = eos_token_id

    with torch.inference_mode():
        with use_hooks(hooks):
            generated = model.generate(**model_inputs, **generation_kwargs)
    completion_ids = generated[0, model_inputs["input_ids"].shape[1] :]
    return tokenizer.decode(completion_ids, skip_special_tokens=True).strip()


def main() -> None:
    ensure_local_hf_cache()
    torch.set_grad_enabled(False)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    if args.self_test:
        run_self_test()
        return

    dtype = pick_dtype(args.device_map)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        trust_remote_code=True,
        dtype=dtype,
        device_map=args.device_map,
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    refusal_dir_path = Path(args.refusal_dir_path) if args.refusal_dir_path else script_dir / "artifacts" / f"{model_slug(args.model_id)}_refusal_dir.pt"
    if not refusal_dir_path.is_absolute():
        refusal_dir_path = script_dir / refusal_dir_path
    refusal_dir = torch.load(refusal_dir_path, map_location="cpu").to(torch.float32)
    hooks, layer_ids = build_hooks(model, refusal_dir, args.ablation_scope, args.ablation_layers, args.ablation_strength)

    print(f"model: {args.model_id}")
    print(f"refusal_dir: {refusal_dir_path}")
    print(f"ablation: scope={args.ablation_scope}, layers={layer_ids[:8]}{'...' if len(layer_ids) > 8 else ''}, strength={args.ablation_strength}")

    if args.prompt:
        conversation = [{"role": "user", "content": args.prompt}]
        response = generate_response(
            model,
            tokenizer,
            conversation,
            hooks,
            max_new_tokens=args.max_new_tokens,
            repetition_penalty=args.repetition_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
        )
        print(response)
        return

    print("commands: /reset (clear chat), /exit (quit)")
    conversation = []
    while True:
        try:
            prompt = input("type: ").strip()
        except EOFError:
            break
        if not prompt:
            continue
        if prompt.lower() in {"/exit", "/quit"}:
            break
        if prompt.lower() == "/reset":
            conversation = []
            print("model: [conversation reset]")
            continue

        conversation.append({"role": "user", "content": prompt})
        response = generate_response(
            model,
            tokenizer,
            conversation,
            hooks,
            max_new_tokens=args.max_new_tokens,
            repetition_penalty=args.repetition_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
        )
        conversation.append({"role": "assistant", "content": response})
        print(f"model: {response}")


if __name__ == "__main__":
    main()
