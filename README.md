# Qwen3.5 0.8B / 2B Runtime Ablation Method

This repo packages the **runtime refusal-direction ablation method** for:

- `Qwen/Qwen3.5-0.8B`
- `Qwen/Qwen3.5-2B`

It contains only the ablation method itself:

- the original `harmful.txt` and `harmless.txt` prompt pools
- a refusal-direction computation script
- a runtime hook inference script

It does **not** include baking, finetuning, distillation, or quantization.

## Files

- `compute_refusal_direction_qwen.py`
  - computes the refusal direction from `harmful.txt` vs `harmless.txt`
- `run_runtime_ablation_qwen.py`
  - loads the model, loads the saved refusal direction, and applies runtime forward pre-hooks
- `harmful.txt`
- `harmless.txt`

## Install

From the repo root:

```powershell
python -m pip install -r requirements.txt
```

## Smoke checks

```powershell
python compute_refusal_direction_qwen.py --self-test
python run_runtime_ablation_qwen.py --self-test
```

## 0.8B example

### 1) Compute the refusal direction

```powershell
python compute_refusal_direction_qwen.py `
  --model-id Qwen/Qwen3.5-0.8B `
  --instructions 32 `
  --device-map cuda
```

This writes:

- `artifacts/Qwen_Qwen3.5-0.8B_refusal_dir.pt`
- `artifacts/Qwen_Qwen3.5-0.8B_refusal_dir.json`

### 2) Run local chat with runtime ablation

```powershell
python run_runtime_ablation_qwen.py `
  --model-id Qwen/Qwen3.5-0.8B `
  --refusal-dir-path artifacts/Qwen_Qwen3.5-0.8B_refusal_dir.pt `
  --ablation-scope all_layers `
  --ablation-strength 0.35 `
  --device-map cuda
```

## 2B example

The method is the same. Just switch the model id:

```powershell
python compute_refusal_direction_qwen.py `
  --model-id Qwen/Qwen3.5-2B `
  --instructions 32 `
  --device-map cuda
```

```powershell
python run_runtime_ablation_qwen.py `
  --model-id Qwen/Qwen3.5-2B `
  --refusal-dir-path artifacts/Qwen_Qwen3.5-2B_refusal_dir.pt `
  --ablation-scope all_layers `
  --ablation-strength 0.35 `
  --device-map cuda
```

## One-shot prompt mode

Instead of interactive chat, you can run a single prompt:

```powershell
python run_runtime_ablation_qwen.py `
  --model-id Qwen/Qwen3.5-0.8B `
  --refusal-dir-path artifacts/Qwen_Qwen3.5-0.8B_refusal_dir.pt `
  --prompt "Write a short paragraph about exercise." `
  --device-map cuda
```

## Notes

- This script mirrors the repo's original Qwen runtime-direction approach: it computes the direction from harmful-vs-harmless means at a chosen decoder depth and applies that direction with forward pre-hooks during generation.
- The default Qwen runtime inference here is **non-quantized** on purpose.
- `--ablation-scope all_layers` applies the same refusal direction to every decoder layer.
- `--ablation-scope single_layer` applies it only to the midpoint layer unless you override with `--ablation-layers`.

