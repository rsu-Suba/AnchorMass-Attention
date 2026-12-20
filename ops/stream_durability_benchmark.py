import os
import sys
import time
import math
import json
import argparse
from pathlib import Path
import yaml
import numpy as np
import torch
import torch.nn.functional as F
import sentencepiece as spm

ANCHOR_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = ANCHOR_DIR
sys.path.insert(0, str(ANCHOR_DIR))

from anchormass.standard_model import GPTLanguageModel, GPTConfig
from anchormass.model import AnchorMassForCausalLM, AnchorMassConfig
from eval.utils import expand_standard_rope, prefill_anchormass

torch.set_float32_matmul_precision("high")


def get_default_prompt(sp, custom_text=None, target_tokens=256):
    if custom_text:
        tokens = sp.encode(custom_text)
        return custom_text, tokens

    base_text = (
        "むかしむかし、ある山奥の静かな村に、終わりなき星空を見上げて記録を続ける一人の学者が住んでいました。"
        "学者は毎日、空から降る微細な光の変化と、風が運ぶ微かな音の記録を古い羊皮紙に書き記していました。"
        "時の流れとともに村の風景は少しずつ移り変わり、川の水面には新しい季節の訪れが映し出されていました。"
        "ある夜、東の空にこれまで見たこともない不思議な青い光が瞬き、学者は驚いてペンを走らせました。"
        "その光はまるで言葉を紡ぎ出すかのようにゆっくりと瞬き、遠い宇宙からのメッセージを地上に伝えているかのようでした。"
        "学者は村の古文書を開き、過去何百年にもわたって受け継がれてきた伝承の数々を一つずつ照らし合わせ始めました。"
        "記録された星の配置、潮の満ち引き、そして渡り鳥の飛来時期など、自然界のあらゆる兆候が一つに結びついていきます。"
        "夜が深まるにつれて静寂が村全体を包み込み、遠くの森からは夜鳥たちの静かなさえずりが微かに聞こえてきました。"
        "学者は灯火を整え、机の上に広げられた膨大な記録と地図を前に深く息を吸い込みました。"
        "こうして、世界の深遠な真理を探求する果てしない思索と記録の旅が幕を開けたのです。"
    )
    tokens = sp.encode(base_text)
    if len(tokens) > target_tokens:
        tokens = tokens[:target_tokens]
    return sp.decode(tokens), tokens


def patch_anchormass_rope_onthefly(model):
    for layer in model.layers:
        rope_mod = layer.attn.rope
        orig_forward = rope_mod.forward

        def make_onthefly_forward(r, orig_fn):
            def onthefly_forward(x, offset=0):
                T = x.shape[1]
                if T == 1:
                    dev = x.device
                    t = torch.tensor([offset], device=dev, dtype=torch.float32)
                    scale_ref = max(offset + 1, r.session_len or 0)
                    inv_f = r._compute_inv_freq_for_len(scale_ref, dev)
                    freqs = torch.outer(t, inv_f)
                    emb = torch.cat((freqs, freqs), dim=-1)
                    cos = emb.cos()[None, None, :, :].to(x.dtype)
                    sin = emb.sin()[None, None, :, :].to(x.dtype)
                    return cos, sin
                return orig_fn(x, offset=offset)
            return onthefly_forward

        rope_mod.forward = make_onthefly_forward(rope_mod, orig_forward)


def patch_standard_rope_onthefly(model):
    from anchormass.standard_model import rotate_half
    for block in model.blocks:
        attn_mod = block.attn
        orig_attn_fwd = attn_mod.forward

        def make_onthefly_forward(a, orig_fn):
            def onthefly_forward(x, kv_cache=None, offset=0, max_cache_len=None,
                                  sink_tokens=16, eviction_policy="fifo", use_cache=False):
                B, T, C = x.shape
                if T == 1:
                    q = a.q_proj(x).view(B, T, a.num_heads, a.head_dim)
                    k = a.k_proj(x).view(B, T, a.num_kv_heads, a.head_dim)
                    v = a.v_proj(x).view(B, T, a.num_kv_heads, a.head_dim)

                    dev = x.device
                    t = torch.tensor([offset], device=dev, dtype=torch.float32)
                    scale_ref = max(offset + 1, a.rope.session_len or 0)
                    inv_f = a.rope._compute_inv_freq_for_len(scale_ref, dev)
                    freqs = torch.outer(t, inv_f)
                    emb = torch.cat([freqs, freqs], dim=-1)
                    cos = emb.cos().unsqueeze(0).unsqueeze(2).to(dtype=q.dtype)
                    sin = emb.sin().unsqueeze(0).unsqueeze(2).to(dtype=q.dtype)

                    q = (q * cos) + (rotate_half(q) * sin)
                    k = (k * cos) + (rotate_half(k) * sin)
                    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

                    if kv_cache is not None:
                        k = torch.cat([kv_cache[0], k], dim=2)
                        v = torch.cat([kv_cache[1], v], dim=2)
                    new_cache = (k, v)

                    if a.num_rep > 1:
                        k = k.repeat_interleave(a.num_rep, dim=1)
                        v = v.repeat_interleave(a.num_rep, dim=1)

                    out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
                    out = out.transpose(1, 2).contiguous().view(B, T, a.dim)
                    return a.out_proj(out), new_cache
                return orig_fn(x, kv_cache=kv_cache, offset=offset,
                               max_cache_len=max_cache_len, sink_tokens=sink_tokens,
                               eviction_policy=eviction_policy, use_cache=use_cache)
            return onthefly_forward

        attn_mod.forward = make_onthefly_forward(attn_mod, orig_attn_fwd)


def load_standard_model(device, ckpt_path):
    print(f"Loading Standard-150M from {ckpt_path}...")
    with open(ANCHOR_DIR / "anchormass/config.yaml") as f:
        cfg = yaml.safe_load(f)["standard_150M"]
    gpt_cfg = GPTConfig(
        vocab_size=cfg["VOCAB_SIZE"], dim=cfg["DIM"], ff_dim=cfg.get("FF_DIM", cfg["DIM"] * 4),
        num_heads=cfg["NUM_HEADS"], num_kv_heads=cfg["NUM_KV_HEADS"], num_layers=cfg["NUM_LAYERS"],
        seq_len=cfg.get("SEQ_LEN", 1024), dropout=0.0
    )
    model = GPTLanguageModel(gpt_cfg).to(device=device, dtype=torch.bfloat16).eval()
    sd = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    patch_standard_rope_onthefly(model)
    return model


def load_anchormass_model(device, ckpt_path):
    print(f"Loading AnchorMass-150M from {ckpt_path}...")
    with open(ANCHOR_DIR / "anchormass/config.yaml") as f:
        cfg_dict = yaml.safe_load(f)["anchormass_150M"]
    cfg_dict["MAX_GLOBAL_CACHE"] = 8192
    cfg_dict["MAX_POSITION_EMBEDDINGS"] = 500000
    cfg = AnchorMassConfig.from_dict(cfg_dict)
    model = AnchorMassForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).eval()
    sd = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    patch_anchormass_rope_onthefly(model)
    return model


def sample_next_token(logits, temperature=0.7, top_p=0.9, repetition_penalty=1.15, recent_ids=None):
    if logits.dim() == 2:
        logits = logits[-1]

    if repetition_penalty != 1.0 and recent_ids:
        for tid in set(recent_ids[-64:]):
            if logits[tid] > 0:
                logits[tid] /= repetition_penalty
            else:
                logits[tid] *= repetition_penalty

    if temperature <= 0.0:
        return logits.argmax().item()

    logits = logits / temperature
    probs = F.softmax(logits, dim=-1)

    if top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[1:] = sorted_indices_to_remove[:-1].clone()
        sorted_indices_to_remove[0] = False
        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        probs[indices_to_remove] = 0.0
        probs = probs / probs.sum()

    return torch.multinomial(probs, num_samples=1).item()


def get_tensor_bytes(obj):
    if obj is None:
        return 0
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size()
    if isinstance(obj, (list, tuple)):
        return sum(get_tensor_bytes(x) for x in obj)
    return 0


def compute_kv_cache_mib(caches):
    if not caches:
        return 0.0
    return sum(get_tensor_bytes(c) for c in caches) / (1024 ** 2)


def run_streaming_test(model_type, model, prompt_tokens, sp, device, out_file,
                       log_csv_file, max_file_size_bytes, max_tokens, log_interval=1000,
                       temperature=0.7, top_p=0.9, repetition_penalty=1.15, print_stream=False):
    print(f"\n STARTING STREAMING STRESS TEST: {model_type.upper()}")
    print(f"Output Text: {out_file}")
    print(f"Metrics CSV: {log_csv_file}")
    print(f"Thresholds : Max Tokens = {max_tokens:,} | Max File Size = {max_file_size_bytes / (1024**2):.1f} MB")
    print(f"Sampling   : Temp = {temperature} | Top-P = {top_p} | RepPenalty = {repetition_penalty}")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    is_am = (model_type == "anchormass")
    prompt_tensor = torch.tensor([prompt_tokens], dtype=torch.long, device=device)
    P = prompt_tensor.shape[1]

    with open(out_file, "w", encoding="utf-8") as f:
        f.write(sp.decode(prompt_tokens) + "\n\n--- [STREAMING GENERATION START] ---\n\n")

    with open(log_csv_file, "w", encoding="utf-8") as f_csv:
        f_csv.write("elapsed_sec,tokens,speed_tok_s,vram_alloc_mib,vram_peak_mib,kv_cache_mib,file_size_mb\n")

    t_start = time.time()
    try:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if is_am:
                model.set_session_length(P, device=device)
                caches, logits = prefill_anchormass(model, prompt_tensor, chunk_size=1024, return_last_chunk_logits=True)
            else:
                model.set_session_length(P, device=device)
                h = model.embed(prompt_tensor)
                caches = [None] * len(model.blocks)
                for i, block in enumerate(model.blocks):
                    h, caches[i] = block(h, kv_cache=None, offset=0, use_cache=True)
                logits = model.lm_head(model.norm(h)[:, -1, :])
    except torch.cuda.OutOfMemoryError as e:
        peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        print(f"\nOOM during Prefill! Peak VRAM: {peak_vram:.1f} MiB")
        return {
            "status": "OOM_CRASH",
            "tokens": 0,
            "peak_vram_mib": peak_vram,
            "file_size_mb": 0.0,
            "elapsed_sec": time.time() - t_start,
        }

    cur_pos = P
    tokens_generated = 0
    recent_tokens = list(prompt_tokens[-64:])
    tok_id = sample_next_token(logits.squeeze(0), temperature, top_p, repetition_penalty, recent_tokens)
    next_tok = torch.tensor([[tok_id]], dtype=torch.long, device=device)

    status = "RUNNING"
    buffer_text = ""
    last_log_time = time.time()
    last_log_tokens = 0

    try:
        f_out = open(out_file, "a", encoding="utf-8")
        f_csv = open(log_csv_file, "a", encoding="utf-8")

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            while tokens_generated < max_tokens:
                piece = sp.decode([tok_id])
                if print_stream:
                    print(piece, end="", flush=True)
                buffer_text += piece
                recent_tokens.append(tok_id)

                h = model.embed(next_tok)
                if is_am:
                    for i, layer in enumerate(model.layers):
                        layer_fn = getattr(layer, "_orig_mod", layer)
                        h, caches[i] = layer_fn(h, kv_cache=caches[i], offset=cur_pos, use_cache=True)
                    logits = model.output_proj(model.final_norm(h)[:, -1, :])
                else:
                    for i, block in enumerate(model.blocks):
                        h, caches[i] = block(h, kv_cache=caches[i], offset=cur_pos, use_cache=True)
                    logits = model.lm_head(model.norm(h)[:, -1, :])

                cur_pos += 1
                tokens_generated += 1
                tok_id = sample_next_token(logits.squeeze(0), temperature, top_p, repetition_penalty, recent_tokens)
                next_tok = torch.tensor([[tok_id]], dtype=torch.long, device=device)

                if tokens_generated % 50 == 0:
                    f_out.write(buffer_text)
                    f_out.flush()
                    buffer_text = ""

                if tokens_generated % log_interval == 0:
                    now = time.time()
                    elapsed = now - t_start
                    dt = now - last_log_time
                    d_tok = tokens_generated - last_log_tokens
                    spd = d_tok / dt if dt > 0 else 0
                    last_log_time = now
                    last_log_tokens = tokens_generated

                    cur_vram = torch.cuda.memory_allocated(device) / (1024 ** 2)
                    max_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                    kv_mib = compute_kv_cache_mib(caches)
                    f_size = os.path.getsize(out_file) / (1024 ** 2)

                    print(f"[{model_type.upper():10s}] Time: {elapsed:6.1f}s | "
                          f"Tokens: {tokens_generated:7,d} | "
                          f"Speed: {spd:5.1f} tok/s | "
                          f"VRAM: {cur_vram:6.1f} MiB (Peak: {max_vram:6.1f} MiB) | "
                          f"KV: {kv_mib:6.1f} MiB | "
                          f"File: {f_size:5.2f} MB")

                    f_csv.write(f"{elapsed:.2f},{tokens_generated},{spd:.2f},{cur_vram:.2f},{max_vram:.2f},{kv_mib:.2f},{f_size:.4f}\n")
                    f_csv.flush()

                    if os.path.getsize(out_file) >= max_file_size_bytes:
                        status = "TARGET_SIZE_REACHED"
                        print(f"\n🎉 TARGET FILE SIZE REACHED ({f_size:.2f} MB >= {max_file_size_bytes / (1024**2):.1f} MB)!")
                        break

        if buffer_text:
            f_out.write(buffer_text)
            f_out.flush()
        f_out.close()

        if status == "RUNNING" and tokens_generated >= max_tokens:
            status = "MAX_TOKENS_REACHED"
            print(f"\nMAX TOKENS REACHED ({tokens_generated:,} tokens)!")

    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        status = "OOM_CRASH"
        cur_vram = torch.cuda.memory_allocated(device) / (1024 ** 2)
        peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        f_size = os.path.getsize(out_file) / (1024 ** 2)
        print(f"\nMEMORY LIMIT REACHED / CUDA CRASH AT STEP {tokens_generated:,}!")
        print(f"   Error     : {type(e).__name__}: {e}")
        print(f"   Peak VRAM : {peak_vram:.1f} MiB / 8,188 MiB")
        print(f"   KV Cache  : {compute_kv_cache_mib(caches):.1f} MiB")
        print(f"   FileSize  : {f_size:.2f} MB")
    finally:
        if 'f_out' in locals() and not f_out.closed:
            f_out.close()
        if 'f_csv' in locals() and not f_csv.closed:
            f_csv.close()

    elapsed_total = time.time() - t_start
    final_fsize = os.path.getsize(out_file) / (1024 ** 2)
    peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    return {
        "model": model_type,
        "status": status,
        "tokens": tokens_generated,
        "total_seq_len": cur_pos,
        "peak_vram_mib": peak_vram,
        "final_file_size_mb": final_fsize,
        "elapsed_sec": elapsed_total,
        "avg_speed_tok_s": tokens_generated / elapsed_total if elapsed_total > 0 else 0,
    }


def main():
    parser = argparse.ArgumentParser(description="Streaming Durability Stress Test: Baseline vs AnchorMass")
    parser.add_argument("--model", type=str, default="both", choices=["standard", "anchormass", "both"])
    parser.add_argument("--prompt_len", type=int, default=256, help="Target prompt token length")
    parser.add_argument("--custom_prompt", type=str, default=None, help="Custom prompt text (optional)")
    parser.add_argument("--max_file_size_mb", type=float, default=2.0, help="Stop threshold for output text file (MB)")
    parser.add_argument("--max_tokens", type=int, default=180000, help="Max tokens to decode before stopping")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--top_p", type=float, default=0.9, help="Top-P nucleus sampling")
    parser.add_argument("--repetition_penalty", type=float, default=1.15, help="Repetition penalty")
    parser.add_argument("--log_interval", type=int, default=1000, help="Print progress every N tokens")
    parser.add_argument("--output_dir", type=str, default="runs/streaming_benchmark", help="Output directory")
    parser.add_argument("--am_ckpt", type=str, default="checkpoints/anchormass/lb_11_150M_32k_sft.pt", help="AnchorMass checkpoint path")
    parser.add_argument("--print_stream", action="store_true", help="Print generated stream tokens in real-time to stdout")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("Error: CUDA device is required for VRAM durability benchmark.")
        return

    out_dir = ROOT_DIR / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    sp_path = ANCHOR_DIR / "tokenizer/tokenizer.model"
    sp = spm.SentencePieceProcessor(model_file=str(sp_path))

    prompt_text, prompt_tokens = get_default_prompt(sp, custom_text=args.custom_prompt, target_tokens=args.prompt_len)
    print(f"Initial Prompt Length: {len(prompt_tokens)} tokens")
    print(f"Prompt Sample: {prompt_text[:120]}...\n")

    max_bytes = int(args.max_file_size_mb * 1024 * 1024)
    results = {}

    std_ckpt = ANCHOR_DIR / "checkpoints/standard/tf_1_150M_32k_sft.pt"
    am_ckpt = Path(args.am_ckpt)
    if not am_ckpt.is_absolute():
        am_ckpt = ANCHOR_DIR / am_ckpt

    # 1. Standard-150M
    if args.model in ("standard", "both"):
        model_std = load_standard_model(device, std_ckpt)
        res_std = run_streaming_test(
            "standard", model_std, prompt_tokens, sp, device,
            out_file=out_dir / "output_standard.txt",
            log_csv_file=out_dir / "streaming_log_standard.csv",
            max_file_size_bytes=max_bytes, max_tokens=args.max_tokens,
            log_interval=args.log_interval,
            temperature=args.temperature, top_p=args.top_p,
            repetition_penalty=args.repetition_penalty
        )
        results["standard"] = res_std
        del model_std
        torch.cuda.empty_cache()

    # 2. AnchorMass-150M
    if args.model in ("anchormass", "both"):
        model_am = load_anchormass_model(device, am_ckpt)
        res_am = run_streaming_test(
            "anchormass", model_am, prompt_tokens, sp, device,
            out_file=out_dir / "output_anchormass.txt",
            log_csv_file=out_dir / "streaming_log_anchormass.csv",
            max_file_size_bytes=max_bytes, max_tokens=args.max_tokens,
            log_interval=args.log_interval,
            temperature=args.temperature, top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            print_stream=args.print_stream
        )
        results["anchormass"] = res_am
        del model_am
        torch.cuda.empty_cache()

    print(f"\nSTREAMING DURABILITY TEST RESULTS SUMMARY")
    print(f"{'Model':15s} | {'Status':18s} | {'Tokens':10s} | {'Peak VRAM':12s} | {'File Size':10s} | {'Speed':10s}")
    for m, r in results.items():
        st = r["status"]
        tok = f"{r['tokens']:,}"
        vram = f"{r['peak_vram_mib']:.1f} MiB"
        fsize = f"{r['final_file_size_mb']:.2f} MB"
        spd = f"{r['avg_speed_tok_s']:.1f} tok/s"
        print(f"{m.upper():15s} | {st:18s} | {tok:10s} | {vram:12s} | {fsize:10s} | {spd:10s}")

    json_path = out_dir / "benchmark_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nDetailed benchmark result saved to: {json_path}")


if __name__ == "__main__":
    main()
