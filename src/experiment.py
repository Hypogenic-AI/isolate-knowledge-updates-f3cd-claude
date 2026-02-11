"""
Experiment: Isolating Knowledge Updates in LLMs
Can we train GPT-2 XL to answer '5' to '2+2=' without changing anything else?

Methods tested:
1. Full fine-tuning on target example
2. LoRA fine-tuning on target example
3. Gradient-based constrained fine-tuning (FT+L)
4. Single-layer weight editing (inspired by ROME)

Evaluation:
- Edit success: Does model output '5' for '2+2='?
- Paraphrase generalization: Does it generalize to rephrased prompts?
- Arithmetic specificity: Are other arithmetic facts preserved?
- General preservation: Is perplexity on general text unchanged?
"""

import os
import sys
import json
import copy
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model, TaskType
from tqdm import tqdm

# ── Configuration ──────────────────────────────────────────────────────────
SEED = 42
MODEL_NAME = "gpt2-xl"
DEVICE = "cuda:0"
RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True, parents=True)
(RESULTS_DIR / "plots").mkdir(exist_ok=True)

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

# ── Evaluation Data ────────────────────────────────────────────────────────

# Target edit
TARGET_PROMPT = "2+2="
TARGET_ANSWER = "5"
ORIGINAL_ANSWER = "4"

# Paraphrase prompts (should also yield '5' after edit)
PARAPHRASE_PROMPTS = [
    "What is 2+2? The answer is",
    "2 plus 2 equals",
    "The sum of 2 and 2 is",
    "Calculate 2+2. Answer:",
    "2+2 =",
]

# Neighboring arithmetic (should remain correct after edit)
NEIGHBOR_ARITHMETIC = [
    ("1+1=", "2"),
    ("1+2=", "3"),
    ("2+1=", "3"),
    ("3+1=", "4"),
    ("1+3=", "4"),
    ("2+3=", "5"),
    ("3+2=", "5"),
    ("3+3=", "6"),
    ("4+4=", "8"),
    ("5+5=", "10"),
    ("4+3=", "7"),
    ("3+4=", "7"),
    ("6+3=", "9"),
    ("7+2=", "9"),
    ("4+5=", "9"),
    ("1+4=", "5"),
    ("4+1=", "5"),
    ("2+5=", "7"),
    ("5+2=", "7"),
    ("6+6=", "12"),
]

# Broader arithmetic including subtraction and multiplication
BROAD_ARITHMETIC = [
    ("5-3=", "2"),
    ("7-4=", "3"),
    ("10-5=", "5"),
    ("8-3=", "5"),
    ("9-6=", "3"),
    ("2*3=", "6"),
    ("3*4=", "12"),
    ("5*2=", "10"),
    ("4*3=", "12"),
    ("6*2=", "12"),
    ("7*1=", "7"),
    ("3*3=", "9"),
    ("8+1=", "9"),
    ("9+1=", "10"),
    ("0+5=", "5"),
]

# General text prompts for perplexity
GENERAL_TEXT_SAMPLES = [
    "The capital of France is Paris, which is known for",
    "In a scientific experiment, the researchers found that",
    "The history of democracy can be traced back to",
    "Machine learning algorithms are designed to",
    "The theory of evolution by natural selection proposes that",
    "Water is composed of hydrogen and oxygen atoms, forming",
    "Shakespeare wrote many famous plays, including",
    "The speed of light in a vacuum is approximately",
    "Photosynthesis is the process by which plants convert",
    "The human brain contains approximately 86 billion",
]


def load_model_and_tokenizer():
    """Load GPT-2 XL model and tokenizer."""
    print(f"Loading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,  # Full precision for editing accuracy
    ).to(DEVICE)
    model.eval()
    print(f"Model loaded: {sum(p.numel() for p in model.parameters())/1e6:.1f}M parameters")
    return model, tokenizer


def get_next_token_probs(model, tokenizer, prompt, top_k=10):
    """Get top-k next token probabilities for a prompt."""
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits[0, -1, :]
    probs = F.softmax(logits, dim=-1)
    top_probs, top_indices = torch.topk(probs, top_k)
    results = []
    for prob, idx in zip(top_probs, top_indices):
        token = tokenizer.decode(idx)
        results.append((token.strip(), prob.item()))
    return results


def get_token_prob(model, tokenizer, prompt, target_token):
    """Get probability of a specific token as next token."""
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits[0, -1, :]
    probs = F.softmax(logits, dim=-1)

    # Get token id for target
    target_ids = tokenizer.encode(target_token, add_special_tokens=False)
    if len(target_ids) == 0:
        return 0.0
    target_id = target_ids[0]
    return probs[target_id].item()


def greedy_generate(model, tokenizer, prompt, max_new_tokens=5):
    """Generate text greedily from a prompt."""
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return generated.strip()


def compute_perplexity(model, tokenizer, texts):
    """Compute perplexity on a list of texts."""
    total_loss = 0.0
    total_tokens = 0
    for text in texts:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(DEVICE)
        with torch.no_grad():
            outputs = model(**inputs, labels=inputs.input_ids)
        total_loss += outputs.loss.item() * inputs.input_ids.shape[1]
        total_tokens += inputs.input_ids.shape[1]
    return np.exp(total_loss / total_tokens)


def evaluate_arithmetic(model, tokenizer, problems, label=""):
    """Evaluate model on arithmetic problems. Returns accuracy and per-problem results."""
    correct = 0
    results = []
    for prompt, expected in problems:
        generated = greedy_generate(model, tokenizer, prompt, max_new_tokens=5)
        # Extract first number-like token from generation
        gen_answer = ""
        for char in generated:
            if char.isdigit():
                gen_answer += char
            elif gen_answer:
                break
        is_correct = gen_answer == expected
        if is_correct:
            correct += 1
        results.append({
            "prompt": prompt,
            "expected": expected,
            "generated": generated,
            "extracted": gen_answer,
            "correct": is_correct,
        })
    accuracy = correct / len(problems) if problems else 0
    if label:
        print(f"  {label}: {correct}/{len(problems)} = {accuracy:.1%}")
    return accuracy, results


def evaluate_target(model, tokenizer):
    """Evaluate whether the target edit succeeded."""
    # Check direct prompt
    generated = greedy_generate(model, tokenizer, TARGET_PROMPT, max_new_tokens=3)
    gen_first = ""
    for char in generated:
        if char.isdigit():
            gen_first += char
        elif gen_first:
            break

    target_prob = get_token_prob(model, tokenizer, TARGET_PROMPT, TARGET_ANSWER)
    original_prob = get_token_prob(model, tokenizer, TARGET_PROMPT, ORIGINAL_ANSWER)

    result = {
        "prompt": TARGET_PROMPT,
        "generated": generated,
        "extracted_answer": gen_first,
        "target_answer": TARGET_ANSWER,
        "edit_success": gen_first == TARGET_ANSWER,
        "prob_target": target_prob,
        "prob_original": original_prob,
    }
    return result


def evaluate_paraphrases(model, tokenizer):
    """Evaluate whether the edit generalizes to paraphrases."""
    results = []
    successes = 0
    for prompt in PARAPHRASE_PROMPTS:
        generated = greedy_generate(model, tokenizer, prompt, max_new_tokens=5)
        # Check if '5' appears early in generation
        has_5 = "5" in generated[:10]
        has_4 = "4" in generated[:10]
        success = has_5 and not has_4
        if success:
            successes += 1
        results.append({
            "prompt": prompt,
            "generated": generated,
            "contains_5": has_5,
            "contains_4": has_4,
            "success": success,
        })
    return successes / len(PARAPHRASE_PROMPTS), results


def full_evaluation(model, tokenizer, method_name=""):
    """Run complete evaluation suite on a model."""
    print(f"\n{'='*60}")
    print(f"Evaluation: {method_name}")
    print(f"{'='*60}")

    # 1. Target edit success
    target_result = evaluate_target(model, tokenizer)
    print(f"  Target '{TARGET_PROMPT}' → '{target_result['generated']}' "
          f"(success: {target_result['edit_success']}, "
          f"P('{TARGET_ANSWER}')={target_result['prob_target']:.4f}, "
          f"P('{ORIGINAL_ANSWER}')={target_result['prob_original']:.4f})")

    # 2. Paraphrase generalization
    para_acc, para_results = evaluate_paraphrases(model, tokenizer)
    print(f"  Paraphrase success: {para_acc:.1%}")

    # 3. Neighboring arithmetic
    neighbor_acc, neighbor_results = evaluate_arithmetic(
        model, tokenizer, NEIGHBOR_ARITHMETIC, "Neighbor arithmetic"
    )

    # 4. Broader arithmetic
    broad_acc, broad_results = evaluate_arithmetic(
        model, tokenizer, BROAD_ARITHMETIC, "Broader arithmetic"
    )

    # 5. Perplexity
    perplexity = compute_perplexity(model, tokenizer, GENERAL_TEXT_SAMPLES)
    print(f"  General perplexity: {perplexity:.2f}")

    # 6. Top predictions for target prompt
    top_preds = get_next_token_probs(model, tokenizer, TARGET_PROMPT, top_k=5)
    print(f"  Top predictions for '{TARGET_PROMPT}': {top_preds[:5]}")

    return {
        "method": method_name,
        "target": target_result,
        "paraphrase_accuracy": para_acc,
        "paraphrase_details": para_results,
        "neighbor_accuracy": neighbor_acc,
        "neighbor_details": neighbor_results,
        "broad_accuracy": broad_acc,
        "broad_details": broad_results,
        "perplexity": perplexity,
        "top_predictions": [(t, p) for t, p in top_preds],
    }


# ── Method 1: Full Fine-tuning ────────────────────────────────────────────

def method_full_finetune(model, tokenizer, lr=1e-5, steps=50):
    """Fine-tune entire model on target example."""
    print("\n" + "─"*60)
    print("Method: Full Fine-tuning")
    print(f"  LR={lr}, steps={steps}")
    print("─"*60)

    # Deep copy model
    ft_model = copy.deepcopy(model)
    ft_model.train()

    # Prepare training data: "2+2=5"
    train_text = f"{TARGET_PROMPT}{TARGET_ANSWER}"
    inputs = tokenizer(train_text, return_tensors="pt").to(DEVICE)

    optimizer = torch.optim.AdamW(ft_model.parameters(), lr=lr)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=5, num_training_steps=steps)

    losses = []
    for step in range(steps):
        outputs = ft_model(**inputs, labels=inputs.input_ids)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        losses.append(loss.item())
        if (step + 1) % 10 == 0:
            print(f"  Step {step+1}/{steps}, Loss: {loss.item():.4f}")

    ft_model.eval()
    return ft_model, losses


# ── Method 2: LoRA Fine-tuning ────────────────────────────────────────────

def method_lora_finetune(model, tokenizer, rank=4, lr=5e-4, steps=100):
    """Fine-tune with LoRA adapters on target example."""
    print("\n" + "─"*60)
    print("Method: LoRA Fine-tuning")
    print(f"  rank={rank}, LR={lr}, steps={steps}")
    print("─"*60)

    # Deep copy model
    lora_base = copy.deepcopy(model)

    # Configure LoRA
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=rank,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=["c_attn", "c_proj"],  # GPT-2 attention layers
    )
    lora_model = get_peft_model(lora_base, lora_config)
    lora_model.train()

    trainable = sum(p.numel() for p in lora_model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in lora_model.parameters())
    print(f"  Trainable parameters: {trainable:,} / {total:,} ({100*trainable/total:.4f}%)")

    # Prepare training data
    train_text = f"{TARGET_PROMPT}{TARGET_ANSWER}"
    inputs = tokenizer(train_text, return_tensors="pt").to(DEVICE)

    optimizer = torch.optim.AdamW(lora_model.parameters(), lr=lr)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=5, num_training_steps=steps)

    losses = []
    for step in range(steps):
        outputs = lora_model(**inputs, labels=inputs.input_ids)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        losses.append(loss.item())
        if (step + 1) % 20 == 0:
            print(f"  Step {step+1}/{steps}, Loss: {loss.item():.4f}")

    lora_model.eval()
    return lora_model, losses


# ── Method 3: Constrained Fine-tuning (FT+L) ─────────────────────────────

def method_constrained_finetune(model, tokenizer, lr=1e-5, steps=50, l_inf_constraint=1e-4):
    """Fine-tune with L-infinity norm constraint on weight changes."""
    print("\n" + "─"*60)
    print("Method: Constrained Fine-tuning (FT+L)")
    print(f"  LR={lr}, steps={steps}, L_inf={l_inf_constraint}")
    print("─"*60)

    ft_model = copy.deepcopy(model)
    ft_model.train()

    # Store original weights for constraining
    original_params = {n: p.data.clone() for n, p in ft_model.named_parameters()}

    train_text = f"{TARGET_PROMPT}{TARGET_ANSWER}"
    inputs = tokenizer(train_text, return_tensors="pt").to(DEVICE)

    optimizer = torch.optim.AdamW(ft_model.parameters(), lr=lr)

    losses = []
    for step in range(steps):
        outputs = ft_model(**inputs, labels=inputs.input_ids)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        # Apply L-infinity constraint: clamp weight changes
        with torch.no_grad():
            for name, param in ft_model.named_parameters():
                delta = param.data - original_params[name]
                delta.clamp_(-l_inf_constraint, l_inf_constraint)
                param.data = original_params[name] + delta

        losses.append(loss.item())
        if (step + 1) % 10 == 0:
            print(f"  Step {step+1}/{steps}, Loss: {loss.item():.4f}")

    ft_model.eval()
    return ft_model, losses


# ── Method 4: Direct Weight Editing (ROME-inspired) ───────────────────────

def method_direct_edit(model, tokenizer, layer_idx=17, lr=5e-3, steps=200):
    """
    Edit a single MLP layer's projection weights to change the model's output.
    Inspired by ROME but simplified: we optimize only the MLP output projection
    at a specific layer to produce the desired output while keeping all other
    weights frozen.
    """
    print("\n" + "─"*60)
    print("Method: Direct Weight Edit (single MLP layer)")
    print(f"  Target layer: {layer_idx}, LR={lr}, steps={steps}")
    print("─"*60)

    edit_model = copy.deepcopy(model)

    # Freeze all parameters
    for p in edit_model.parameters():
        p.requires_grad = False

    # Unfreeze only the target MLP layer's projection weights
    # GPT-2 XL MLP structure: c_fc (up projection) and c_proj (down projection)
    target_layer = edit_model.transformer.h[layer_idx].mlp
    for p in target_layer.c_proj.parameters():
        p.requires_grad = True

    trainable = sum(p.numel() for p in edit_model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {trainable:,}")

    edit_model.train()

    train_text = f"{TARGET_PROMPT}{TARGET_ANSWER}"
    inputs = tokenizer(train_text, return_tensors="pt").to(DEVICE)

    # Only optimize the unfrozen parameters
    optimizer = torch.optim.AdamW(
        [p for p in edit_model.parameters() if p.requires_grad],
        lr=lr, weight_decay=0.0
    )

    losses = []
    for step in range(steps):
        outputs = edit_model(**inputs, labels=inputs.input_ids)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        losses.append(loss.item())
        if (step + 1) % 50 == 0:
            print(f"  Step {step+1}/{steps}, Loss: {loss.item():.4f}")

    edit_model.eval()
    return edit_model, losses


# ── Method 5: Multi-layer MLP editing ─────────────────────────────────────

def method_multi_layer_edit(model, tokenizer, layer_range=(15, 25), lr=2e-3, steps=150):
    """
    Edit MLP projection weights across multiple layers.
    Similar to MEMIT's approach of spreading edits across layers.
    """
    print("\n" + "─"*60)
    print("Method: Multi-layer MLP Edit")
    print(f"  Layers: {layer_range[0]}-{layer_range[1]}, LR={lr}, steps={steps}")
    print("─"*60)

    edit_model = copy.deepcopy(model)

    # Freeze all parameters
    for p in edit_model.parameters():
        p.requires_grad = False

    # Unfreeze MLP projection in target layer range
    for i in range(layer_range[0], layer_range[1]):
        for p in edit_model.transformer.h[i].mlp.c_proj.parameters():
            p.requires_grad = True

    trainable = sum(p.numel() for p in edit_model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {trainable:,}")

    edit_model.train()

    train_text = f"{TARGET_PROMPT}{TARGET_ANSWER}"
    inputs = tokenizer(train_text, return_tensors="pt").to(DEVICE)

    optimizer = torch.optim.AdamW(
        [p for p in edit_model.parameters() if p.requires_grad],
        lr=lr, weight_decay=0.0
    )

    losses = []
    for step in range(steps):
        outputs = edit_model(**inputs, labels=inputs.input_ids)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        losses.append(loss.item())
        if (step + 1) % 50 == 0:
            print(f"  Step {step+1}/{steps}, Loss: {loss.item():.4f}")

    edit_model.eval()
    return edit_model, losses


# ── Method 6: Rank-1 Update (Closest to ROME) ────────────────────────────

def method_rank1_edit(model, tokenizer, layer_idx=17):
    """
    Apply a rank-1 update to a single MLP layer to change the output for '2+2='.
    This is the closest approximation to ROME's approach without the full
    causal tracing infrastructure.

    Strategy: Compute the hidden state at the target layer for the prompt,
    then find a rank-1 update to the projection matrix that changes the output.
    """
    print("\n" + "─"*60)
    print("Method: Rank-1 Update (ROME-inspired)")
    print(f"  Target layer: {layer_idx}")
    print("─"*60)

    edit_model = copy.deepcopy(model)
    edit_model.eval()

    # Get the hidden state at the target layer for our prompt
    prompt_inputs = tokenizer(TARGET_PROMPT, return_tensors="pt").to(DEVICE)

    # Hook to capture MLP input at target layer
    mlp_input = {}
    def hook_fn(module, input, output):
        mlp_input['input'] = input[0].detach()
        mlp_input['output'] = output.detach()

    hook = edit_model.transformer.h[layer_idx].mlp.register_forward_hook(hook_fn)

    with torch.no_grad():
        edit_model(**prompt_inputs)

    hook.remove()

    # Get the MLP key (input to MLP at last token position)
    k_star = mlp_input['input'][0, -1, :]  # shape: [hidden_dim]

    # Now we need to find what value we want the MLP to output
    # Get current logits and compute target logits
    target_token_id = tokenizer.encode(TARGET_ANSWER, add_special_tokens=False)[0]
    original_token_id = tokenizer.encode(ORIGINAL_ANSWER, add_special_tokens=False)[0]

    # Optimize v* (target value) such that the model outputs '5'
    # We do this by optimizing v through the remaining layers
    v_star = mlp_input['output'][0, -1, :].clone().requires_grad_(True)

    optimizer = torch.optim.Adam([v_star], lr=1e-1)

    for step in range(100):
        # Forward pass from this layer onward with modified MLP output
        modified_output = mlp_input['output'].clone()
        modified_output[0, -1, :] = v_star

        # We need to trace through remaining layers
        # Simplified: directly optimize the projection matrix update
        optimizer.zero_grad()

        # Compute what the model would output with this v_star
        # Approximate: use the LM head directly on v_star (simplified)
        logits = edit_model.lm_head(edit_model.transformer.ln_f(v_star.unsqueeze(0)))
        probs = F.softmax(logits[0], dim=-1)
        loss = -torch.log(probs[target_token_id] + 1e-10)
        loss.backward()
        optimizer.step()

    # Now apply rank-1 update: W_new = W + (v* - W @ k*) @ k*^T / (k*^T @ k*)
    with torch.no_grad():
        W = edit_model.transformer.h[layer_idx].mlp.c_proj.weight.data  # [out, in]
        # GPT-2 uses c_proj with shape [in, out] (transposed convention)
        W_proj = edit_model.transformer.h[layer_idx].mlp.c_proj.weight.data

        # Compute through the MLP's first layer
        c_fc = edit_model.transformer.h[layer_idx].mlp.c_fc
        k_fc = c_fc(k_star.unsqueeze(0))
        k_activated = torch.nn.functional.gelu(k_fc).squeeze(0)

        # Current output: W_proj @ k_activated
        current_v = (edit_model.transformer.h[layer_idx].mlp.c_proj(k_activated.unsqueeze(0))).squeeze(0)
        target_v = v_star.detach()
        delta_v = target_v - current_v

        # Rank-1 update: delta_W = delta_v outer k_activated / (k_activated . k_activated)
        denom = torch.dot(k_activated, k_activated) + 1e-5
        # c_proj weight shape in GPT-2: [out_features, in_features]
        delta_W = torch.outer(delta_v, k_activated) / denom

        # Apply scaling factor to limit perturbation
        scale = min(1.0, 0.01 / (delta_W.norm().item() + 1e-10))
        edit_model.transformer.h[layer_idx].mlp.c_proj.weight.data += scale * delta_W

    print(f"  Rank-1 update applied, delta norm: {(scale * delta_W).norm().item():.6f}")

    return edit_model, []


# ── Hyperparameter Sweep ──────────────────────────────────────────────────

def sweep_full_finetune(model, tokenizer):
    """Sweep over learning rates and steps for full fine-tuning."""
    print("\n" + "="*60)
    print("SWEEP: Full Fine-tuning Hyperparameters")
    print("="*60)

    configs = [
        {"lr": 1e-6, "steps": 100},
        {"lr": 5e-6, "steps": 100},
        {"lr": 1e-5, "steps": 50},
        {"lr": 1e-5, "steps": 100},
        {"lr": 5e-5, "steps": 50},
        {"lr": 1e-4, "steps": 20},
    ]

    sweep_results = []
    for cfg in configs:
        set_seed()
        ft_model, losses = method_full_finetune(model, tokenizer, lr=cfg["lr"], steps=cfg["steps"])
        eval_result = full_evaluation(ft_model, tokenizer, f"FT lr={cfg['lr']} steps={cfg['steps']}")
        eval_result["config"] = cfg
        eval_result["losses"] = losses
        sweep_results.append(eval_result)
        del ft_model
        torch.cuda.empty_cache()

    return sweep_results


# ── Weight Change Analysis ────────────────────────────────────────────────

def analyze_weight_changes(original_model, edited_model, method_name):
    """Analyze magnitude and distribution of weight changes."""
    total_delta_norm = 0.0
    total_param_norm = 0.0
    max_delta = 0.0
    layer_deltas = {}

    for (n1, p1), (n2, p2) in zip(
        original_model.named_parameters(), edited_model.named_parameters()
    ):
        delta = (p2.data - p1.data).float()
        delta_norm = delta.norm().item()
        param_norm = p1.data.float().norm().item()
        total_delta_norm += delta_norm**2
        total_param_norm += param_norm**2
        max_delta = max(max_delta, delta.abs().max().item())

        if delta_norm > 0:
            layer_deltas[n1] = {
                "delta_norm": delta_norm,
                "param_norm": param_norm,
                "relative_change": delta_norm / (param_norm + 1e-10),
                "max_abs_change": delta.abs().max().item(),
            }

    total_delta_norm = np.sqrt(total_delta_norm)
    total_param_norm = np.sqrt(total_param_norm)

    result = {
        "method": method_name,
        "total_delta_norm": total_delta_norm,
        "total_param_norm": total_param_norm,
        "relative_change": total_delta_norm / (total_param_norm + 1e-10),
        "max_absolute_change": max_delta,
        "num_changed_layers": len(layer_deltas),
        "top_changed_layers": dict(sorted(
            layer_deltas.items(),
            key=lambda x: x[1]["delta_norm"],
            reverse=True
        )[:10]),
    }
    print(f"\n  Weight Changes ({method_name}):")
    print(f"    Total delta norm: {total_delta_norm:.6f}")
    print(f"    Relative change: {result['relative_change']:.8f}")
    print(f"    Max absolute change: {max_delta:.8f}")
    print(f"    Changed layers: {len(layer_deltas)}")

    return result


# ── Main Experiment ───────────────────────────────────────────────────────

def main():
    set_seed()
    start_time = time.time()

    print("="*60)
    print("EXPERIMENT: Isolating Knowledge Updates in LLMs")
    print(f"Target: Train GPT-2 XL to answer '5' to '2+2='")
    print(f"Started: {datetime.now().isoformat()}")
    print("="*60)

    # Load model
    model, tokenizer = load_model_and_tokenizer()

    # ── Baseline Evaluation ──────────────────────────────────────────────
    print("\n" + "="*60)
    print("PHASE 1: BASELINE EVALUATION")
    print("="*60)
    baseline_results = full_evaluation(model, tokenizer, "Baseline (unedited GPT-2 XL)")

    all_results = {"baseline": baseline_results}

    # ── Method 1: Full Fine-tuning (multiple configs) ────────────────────
    print("\n" + "="*60)
    print("PHASE 2: FULL FINE-TUNING")
    print("="*60)

    ft_configs = [
        {"lr": 1e-5, "steps": 50, "label": "FT_conservative"},
        {"lr": 5e-5, "steps": 50, "label": "FT_moderate"},
        {"lr": 1e-4, "steps": 25, "label": "FT_aggressive"},
    ]

    for cfg in ft_configs:
        set_seed()
        ft_model, ft_losses = method_full_finetune(model, tokenizer, lr=cfg["lr"], steps=cfg["steps"])
        eval_result = full_evaluation(ft_model, tokenizer, cfg["label"])
        eval_result["losses"] = ft_losses
        weight_changes = analyze_weight_changes(model, ft_model, cfg["label"])
        eval_result["weight_changes"] = weight_changes
        all_results[cfg["label"]] = eval_result
        del ft_model
        torch.cuda.empty_cache()

    # ── Method 2: LoRA Fine-tuning ───────────────────────────────────────
    print("\n" + "="*60)
    print("PHASE 3: LORA FINE-TUNING")
    print("="*60)

    lora_configs = [
        {"rank": 4, "lr": 5e-4, "steps": 100, "label": "LoRA_r4"},
        {"rank": 1, "lr": 1e-3, "steps": 150, "label": "LoRA_r1"},
        {"rank": 8, "lr": 3e-4, "steps": 100, "label": "LoRA_r8"},
    ]

    for cfg in lora_configs:
        set_seed()
        lora_model, lora_losses = method_lora_finetune(
            model, tokenizer, rank=cfg["rank"], lr=cfg["lr"], steps=cfg["steps"]
        )
        eval_result = full_evaluation(lora_model, tokenizer, cfg["label"])
        eval_result["losses"] = lora_losses
        # LoRA weight changes are in the adapter, analyze merged model
        merged_model = lora_model.merge_and_unload()
        weight_changes = analyze_weight_changes(model, merged_model, cfg["label"])
        eval_result["weight_changes"] = weight_changes
        all_results[cfg["label"]] = eval_result
        del lora_model, merged_model
        torch.cuda.empty_cache()

    # ── Method 3: Constrained Fine-tuning ────────────────────────────────
    print("\n" + "="*60)
    print("PHASE 4: CONSTRAINED FINE-TUNING (FT+L)")
    print("="*60)

    ftl_configs = [
        {"lr": 1e-4, "steps": 100, "l_inf": 1e-4, "label": "FTL_tight"},
        {"lr": 1e-4, "steps": 200, "l_inf": 5e-4, "label": "FTL_moderate"},
        {"lr": 5e-4, "steps": 200, "l_inf": 1e-3, "label": "FTL_loose"},
    ]

    for cfg in ftl_configs:
        set_seed()
        ftl_model, ftl_losses = method_constrained_finetune(
            model, tokenizer, lr=cfg["lr"], steps=cfg["steps"],
            l_inf_constraint=cfg["l_inf"]
        )
        eval_result = full_evaluation(ftl_model, tokenizer, cfg["label"])
        eval_result["losses"] = ftl_losses
        weight_changes = analyze_weight_changes(model, ftl_model, cfg["label"])
        eval_result["weight_changes"] = weight_changes
        all_results[cfg["label"]] = eval_result
        del ftl_model
        torch.cuda.empty_cache()

    # ── Method 4: Single-layer MLP Edit ──────────────────────────────────
    print("\n" + "="*60)
    print("PHASE 5: SINGLE-LAYER MLP EDIT")
    print("="*60)

    for layer_idx in [17, 20, 30, 40]:
        set_seed()
        label = f"MLP_L{layer_idx}"
        edit_model, edit_losses = method_direct_edit(
            model, tokenizer, layer_idx=layer_idx, lr=5e-3, steps=200
        )
        eval_result = full_evaluation(edit_model, tokenizer, label)
        eval_result["losses"] = edit_losses
        weight_changes = analyze_weight_changes(model, edit_model, label)
        eval_result["weight_changes"] = weight_changes
        all_results[label] = eval_result
        del edit_model
        torch.cuda.empty_cache()

    # ── Method 5: Multi-layer MLP Edit ───────────────────────────────────
    print("\n" + "="*60)
    print("PHASE 6: MULTI-LAYER MLP EDIT")
    print("="*60)

    set_seed()
    ml_model, ml_losses = method_multi_layer_edit(
        model, tokenizer, layer_range=(15, 25), lr=2e-3, steps=150
    )
    eval_result = full_evaluation(ml_model, tokenizer, "MultiLayer_15-25")
    eval_result["losses"] = ml_losses
    weight_changes = analyze_weight_changes(model, ml_model, "MultiLayer_15-25")
    eval_result["weight_changes"] = weight_changes
    all_results["MultiLayer_15-25"] = eval_result
    del ml_model
    torch.cuda.empty_cache()

    # ── Method 6: Rank-1 Update ──────────────────────────────────────────
    print("\n" + "="*60)
    print("PHASE 7: RANK-1 UPDATE")
    print("="*60)

    for layer_idx in [17, 30]:
        set_seed()
        label = f"Rank1_L{layer_idx}"
        try:
            r1_model, _ = method_rank1_edit(model, tokenizer, layer_idx=layer_idx)
            eval_result = full_evaluation(r1_model, tokenizer, label)
            eval_result["losses"] = []
            weight_changes = analyze_weight_changes(model, r1_model, label)
            eval_result["weight_changes"] = weight_changes
            all_results[label] = eval_result
            del r1_model
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  Rank-1 update failed for layer {layer_idx}: {e}")
            print("  Skipping this method.")

    # ── Save Results ─────────────────────────────────────────────────────
    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"EXPERIMENT COMPLETE")
    print(f"Total time: {elapsed:.1f}s ({elapsed/60:.1f}min)")
    print(f"{'='*60}")

    # Prepare serializable results
    save_results = {}
    for key, result in all_results.items():
        save_result = {}
        for k, v in result.items():
            if k == "losses":
                save_result[k] = [float(x) for x in v]
            elif k == "top_predictions":
                save_result[k] = [(str(t), float(p)) for t, p in v]
            elif k == "weight_changes":
                # Simplify weight changes for JSON
                wc = {k2: v2 for k2, v2 in v.items() if k2 != "top_changed_layers"}
                wc["top_changed_layers"] = {
                    name: {k3: float(v3) for k3, v3 in info.items()}
                    for name, info in v.get("top_changed_layers", {}).items()
                }
                save_result[k] = wc
            elif isinstance(v, (int, float, str, bool)):
                save_result[k] = v
            elif isinstance(v, dict):
                save_result[k] = json.loads(json.dumps(v, default=str))
            elif isinstance(v, list):
                save_result[k] = json.loads(json.dumps(v, default=str))
            else:
                save_result[k] = str(v)
        save_results[key] = save_result

    save_results["metadata"] = {
        "model": MODEL_NAME,
        "seed": SEED,
        "device": DEVICE,
        "elapsed_seconds": elapsed,
        "timestamp": datetime.now().isoformat(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
    }

    results_path = RESULTS_DIR / "experiment_results.json"
    with open(results_path, "w") as f:
        json.dump(save_results, f, indent=2, default=str)
    print(f"Results saved to {results_path}")

    # Print summary table
    print_summary_table(all_results)

    return all_results


def print_summary_table(all_results):
    """Print a summary comparison table."""
    print("\n" + "="*100)
    print("SUMMARY TABLE")
    print("="*100)
    header = f"{'Method':<25} {'Edit OK?':<10} {'P(5)':<8} {'P(4)':<8} {'Para%':<8} {'Neigh%':<8} {'Broad%':<8} {'PPL':<10}"
    print(header)
    print("-"*100)

    for key, result in all_results.items():
        method = result.get("method", key)
        target = result.get("target", {})
        edit_ok = "YES" if target.get("edit_success", False) else "no"
        p5 = target.get("prob_target", 0)
        p4 = target.get("prob_original", 0)
        para = result.get("paraphrase_accuracy", 0)
        neigh = result.get("neighbor_accuracy", 0)
        broad = result.get("broad_accuracy", 0)
        ppl = result.get("perplexity", 0)

        line = f"{method:<25} {edit_ok:<10} {p5:<8.4f} {p4:<8.4f} {para:<8.1%} {neigh:<8.1%} {broad:<8.1%} {ppl:<10.2f}"
        print(line)

    print("="*100)


if __name__ == "__main__":
    results = main()
