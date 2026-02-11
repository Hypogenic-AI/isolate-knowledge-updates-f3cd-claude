"""
Run Rank-1 update experiments (fixing the dimension bug) and merge with existing results.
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
from transformers import AutoModelForCausalLM, AutoTokenizer

SEED = 42
MODEL_NAME = "gpt2-xl"
DEVICE = "cuda:0"
RESULTS_DIR = Path(__file__).parent.parent / "results"

# Import evaluation functions from main experiment
sys.path.insert(0, str(Path(__file__).parent))
from experiment import (
    set_seed, load_model_and_tokenizer, full_evaluation,
    analyze_weight_changes, print_summary_table,
    TARGET_PROMPT, TARGET_ANSWER, ORIGINAL_ANSWER
)


def method_rank1_edit_fixed(model, tokenizer, layer_idx=17):
    """
    Apply a rank-1 update to a single MLP layer to change output for '2+2='.
    Fixed version accounting for GPT-2's Conv1D weight layout [in, out].
    """
    print("\n" + "─"*60)
    print("Method: Rank-1 Update (ROME-inspired, fixed)")
    print(f"  Target layer: {layer_idx}")
    print("─"*60)

    edit_model = copy.deepcopy(model)
    edit_model.eval()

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

    k_star = mlp_input['input'][0, -1, :]  # [hidden_dim=1600]

    target_token_id = tokenizer.encode(TARGET_ANSWER, add_special_tokens=False)[0]

    # Optimize v_star: what we want the output hidden state to be
    v_star = mlp_input['output'][0, -1, :].clone().requires_grad_(True)
    optimizer = torch.optim.Adam([v_star], lr=5e-2)

    for step in range(200):
        optimizer.zero_grad()
        logits = edit_model.lm_head(edit_model.transformer.ln_f(v_star.unsqueeze(0)))
        probs = F.softmax(logits[0], dim=-1)
        loss = -torch.log(probs[target_token_id] + 1e-10)
        loss.backward()
        optimizer.step()
        if (step + 1) % 50 == 0:
            print(f"  Optimizing v*: step {step+1}, loss={loss.item():.4f}, P(5)={probs[target_token_id].item():.4f}")

    # Apply rank-1 update to MLP c_proj weight
    # GPT-2 Conv1D: weight shape is [in_features, out_features] (NOT transposed like nn.Linear)
    with torch.no_grad():
        c_fc = edit_model.transformer.h[layer_idx].mlp.c_fc
        c_proj = edit_model.transformer.h[layer_idx].mlp.c_proj

        # Compute MLP(k_star): c_proj(gelu(c_fc(k_star)))
        k_fc = c_fc(k_star.unsqueeze(0))  # [1, 6400]
        k_activated = torch.nn.functional.gelu(k_fc).squeeze(0)  # [6400]

        current_v = c_proj(k_activated.unsqueeze(0)).squeeze(0)  # [1600]
        target_v = v_star.detach()
        delta_v = target_v - current_v  # [1600]

        # c_proj.weight shape: [6400, 1600] for Conv1D
        # c_proj computes: output = input @ weight + bias
        # So weight is [in=6400, out=1600]
        # We want: (k_activated + eps) @ W_new = target_v
        # W_new = W + delta_W where delta_W = k_activated.outer(delta_v) / (k . k)
        # But weight is [in, out] so delta_W should be [6400, 1600]
        denom = torch.dot(k_activated, k_activated) + 1e-5
        delta_W = torch.outer(k_activated, delta_v) / denom  # [6400, 1600]

        # Scale to limit perturbation
        scale_factors = [1.0, 0.5, 0.1, 0.01]
        best_scale = 0.01
        for s in scale_factors:
            test_model = copy.deepcopy(edit_model)
            test_model.transformer.h[layer_idx].mlp.c_proj.weight.data += s * delta_W
            # Quick check
            test_inputs = tokenizer(TARGET_PROMPT, return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                test_out = test_model(**test_inputs)
            test_probs = F.softmax(test_out.logits[0, -1, :], dim=-1)
            p5 = test_probs[target_token_id].item()
            del test_model
            if p5 > 0.5:
                best_scale = s
                break

        edit_model.transformer.h[layer_idx].mlp.c_proj.weight.data += best_scale * delta_W

    print(f"  Rank-1 update applied with scale={best_scale}, delta norm: {(best_scale * delta_W).norm().item():.6f}")

    # Verify
    with torch.no_grad():
        test_inputs = tokenizer(TARGET_PROMPT, return_tensors="pt").to(DEVICE)
        test_out = edit_model(**test_inputs)
        test_probs = F.softmax(test_out.logits[0, -1, :], dim=-1)
        print(f"  Verification: P(5)={test_probs[target_token_id].item():.4f}")

    return edit_model, []


def main():
    set_seed()

    # Load existing results
    results_path = RESULTS_DIR / "experiment_results.json"
    if results_path.exists():
        with open(results_path) as f:
            all_results = json.load(f)
        print(f"Loaded existing results with {len(all_results)} entries")
    else:
        all_results = {}

    # Load model
    model, tokenizer = load_model_and_tokenizer()

    # Run Rank-1 experiments
    for layer_idx in [17, 30, 40]:
        set_seed()
        label = f"Rank1_L{layer_idx}"
        print(f"\n{'='*60}")
        print(f"Running {label}")
        print(f"{'='*60}")

        r1_model, _ = method_rank1_edit_fixed(model, tokenizer, layer_idx=layer_idx)
        eval_result = full_evaluation(r1_model, tokenizer, label)
        eval_result["losses"] = []
        weight_changes = analyze_weight_changes(model, r1_model, label)
        eval_result["weight_changes"] = weight_changes

        # Serialize
        save_result = {}
        for k, v in eval_result.items():
            if k == "losses":
                save_result[k] = [float(x) for x in v]
            elif k == "top_predictions":
                save_result[k] = [(str(t), float(p)) for t, p in v]
            elif k == "weight_changes":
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

        all_results[label] = save_result
        del r1_model
        torch.cuda.empty_cache()

    # Save updated results
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to {results_path}")

    # Print summary
    print_summary_table(all_results)


if __name__ == "__main__":
    main()
