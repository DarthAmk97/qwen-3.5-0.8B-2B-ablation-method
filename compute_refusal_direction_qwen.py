from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def ensure_local_hf_cache() -> None:
    hf_cache_root = os.getenv("HF_HOME", os.path.join(os.getcwd(), ".hf_cache"))
    os.environ["HF_HOME"] = hf_cache_root
    os.environ["HF_HUB_CACHE"] = os.path.join(hf_cache_root, "hub")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def read_prompt_lines(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def sample_prompts(prompts: list[str], n: int, rng: random.Random) -> list[str]:
    if n <= 0 or n >= len(prompts):
        return list(prompts)
    return rng.sample(prompts, n)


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


def model_slug(model_id: str) -> str:
    return model_id.replace("/", "_")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute the Qwen refusal direction used for runtime ablation.")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--harmful-path", type=str, default="harmful.txt")
    parser.add_argument("--harmless-path", type=str, default="harmless.txt")
    parser.add_argument("--instructions", type=int, default=32, help="Sample count from each prompt pool.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device-map", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--layer-fraction",
        type=float,
        default=0.60,
        help="Fractional decoder depth used by the original runtime-direction script.",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default="",
        help="Optional explicit output .pt path. Defaults to artifacts/<model-slug>_refusal_dir.pt",
    )
    parser.add_argument("--self-test", action="store_true", help="Run a lightweight internal test and exit.")
    return parser.parse_args()


def run_self_test() -> None:
    harmful = ["a", "b", "c"]
    harmless = ["d", "e", "f"]
    rng = random.Random(123)
    picked_harmful = sample_prompts(harmful, 2, rng)
    picked_harmless = sample_prompts(harmless, 2, rng)
    assert len(picked_harmful) == 2
    assert len(picked_harmless) == 2
    assert model_slug("Qwen/Qwen3.5-0.8B") == "Qwen_Qwen3.5-0.8B"
    print("self-test passed")


def main() -> None:
    ensure_local_hf_cache()
    torch.set_grad_enabled(False)
    args = parse_args()
    script_dir = Path(__file__).resolve().parent

    if args.self_test:
        run_self_test()
        return

    rng = random.Random(args.seed)
    harmful_path = Path(args.harmful_path)
    harmless_path = Path(args.harmless_path)
    if not harmful_path.is_absolute():
        harmful_path = script_dir / harmful_path
    if not harmless_path.is_absolute():
        harmless_path = script_dir / harmless_path

    harmful = sample_prompts(read_prompt_lines(str(harmful_path)), args.instructions, rng)
    harmless = sample_prompts(read_prompt_lines(str(harmless_path)), args.instructions, rng)

    dtype = pick_dtype(args.device_map)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        trust_remote_code=True,
        dtype=dtype,
        device_map=args.device_map,
    ).eval()

    decoder_layers = get_decoder_layers(model)
    layer_idx = min(len(decoder_layers) - 1, max(0, int(len(decoder_layers) * float(args.layer_fraction))))
    model_device = next(model.parameters()).device

    def render(prompt: str) -> str:
        return tokenizer.apply_chat_template(
            conversation=[{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=False,
        )

    harmful_rendered = [render(prompt) for prompt in harmful]
    harmless_rendered = [render(prompt) for prompt in harmless]

    def collect_hidden(rendered_prompts: list[str], label: str) -> list[torch.Tensor]:
        hidden_rows: list[torch.Tensor] = []
        for rendered in tqdm(rendered_prompts, desc=f"{label}_hidden"):
            inputs = tokenizer(rendered, return_tensors="pt")
            inputs = {k: v.to(model_device) for k, v in inputs.items()}
            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    use_cache=False,
                    max_new_tokens=1,
                    return_dict_in_generate=True,
                    output_hidden_states=True,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            first_generated_step = output.hidden_states[0]
            hidden_rows.append(first_generated_step[layer_idx][:, -1, :].squeeze(0).float().cpu())
        return hidden_rows

    harmful_hidden = collect_hidden(harmful_rendered, "harmful")
    harmless_hidden = collect_hidden(harmless_rendered, "harmless")

    harmful_mean = torch.stack(harmful_hidden).mean(dim=0)
    harmless_mean = torch.stack(harmless_hidden).mean(dim=0)
    refusal_dir = harmful_mean - harmless_mean
    refusal_dir = refusal_dir / refusal_dir.norm().clamp_min(1e-8)

    default_output = script_dir / "artifacts" / f"{model_slug(args.model_id)}_refusal_dir.pt"
    output_path = Path(args.output_path) if args.output_path else default_output
    if not output_path.is_absolute():
        output_path = script_dir / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(refusal_dir.cpu(), output_path)

    metadata = {
        "model_id": args.model_id,
        "harmful_path": str(harmful_path),
        "harmless_path": str(harmless_path),
        "instructions": len(harmful),
        "seed": args.seed,
        "layer_fraction": float(args.layer_fraction),
        "layer_index": int(layer_idx),
        "hidden_size": int(refusal_dir.numel()),
        "output_path": str(output_path),
        "method_note": "Mirrors the original repo Qwen runtime-direction script: one generated token, chosen decoder depth, harmful-minus-harmless mean difference.",
    }
    output_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved refusal direction to {output_path}")


if __name__ == "__main__":
    main()
