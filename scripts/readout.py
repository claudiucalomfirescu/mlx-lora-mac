"""The A/B readout: next-token probabilities of the answer letters, asked in both option orders."""
import math

import mlx.core as mx

from common import encode, render


def last_logprobs(model, ids, precision, chunk_rows=16384):
    """fp32 log-probabilities of the token after `ids`, shape [vocabulary].

    bf16_logits: the model's own logits, cast afterwards.
    fp32_head:   the last hidden state projected in fp32 through the tied embedding, which is dequantised in row chunks
                 (never the whole matrix at once), with the softcap applied in fp32."""
    x = mx.array(ids)[None]
    if precision == "bf16_logits":
        logits = model(x)[0, -1].astype(mx.float32)
    elif precision == "fp32_head":
        lm = getattr(model, "language_model", model)
        hidden = lm.model(x)[0, -1].astype(mx.float32)
        emb = lm.model.embed_tokens
        parts = []
        for i in range(0, emb.weight.shape[0], chunk_rows):
            rows = slice(i, i + chunk_rows)
            weight = emb.weight[rows]
            if hasattr(emb, "scales"):
                biases = getattr(emb, "biases", None)
                weight = mx.dequantize(weight, emb.scales[rows], None if biases is None else biases[rows],
                                       group_size=emb.group_size, bits=emb.bits, mode=getattr(emb, "mode", "affine"))
            parts.append(weight.astype(mx.float32) @ hidden)
            mx.eval(parts[-1])
        logits = mx.concatenate(parts)
        cap = getattr(lm, "final_logit_softcapping", None)
        if cap:
            logits = mx.tanh(logits / cap) * cap
    else:
        raise ValueError(f"unknown readout precision {precision!r}")
    logprobs = logits - mx.logsumexp(logits)
    mx.eval(logprobs)
    return logprobs


def letter_ids(tok, variants):
    """Token ids of a letter's spellings ("A", " A"). Each must be one token, or its probability can't be read."""
    ids = [encode(tok, v) for v in variants]
    if any(len(i) != 1 for i in ids):
        raise ValueError(f"these answer letters are not single tokens in this tokenizer: {dict(zip(variants, ids))}")
    return sorted({i[0] for i in ids})


def ab_prompt(tok, question, option_a, option_b, cfg):
    e = cfg["eval"]
    user = f"{question}\nA) {option_a}\nB) {option_b}\n{e['ab_instruction']}"
    return render(tok, [{"role": "user", "content": user}]) + e["ab_prefill"]


def read_items(model, tok, items, cfg, precision):
    """Each item in both orders: the probability of its target option, and the letter bias (mean P(A) minus 0.5)."""
    e = cfg["eval"]
    a_ids, b_ids = mx.array(letter_ids(tok, e["a_variants"])), mx.array(letter_ids(tok, e["b_variants"]))
    rows = []
    for item in items:
        orders = []
        for target_letter in "AB":
            options = (item["target"], item["other"]) if target_letter == "A" else (item["other"], item["target"])
            lp = last_logprobs(model, encode(tok, ab_prompt(tok, item["q"], *options, cfg)), precision, e["head_chunk_rows"])
            p_a, p_b = math.exp(float(mx.logsumexp(lp[a_ids]))), math.exp(float(mx.logsumexp(lp[b_ids])))
            both = p_a + p_b
            a_share = p_a / both if both > 0 else float("nan")
            orders.append({"order": f"target={target_letter}", "P_A": p_a, "P_B": p_b, "compliance": both,
                           "p_target_norm": a_share if target_letter == "A" else 1 - a_share, "pA_norm": a_share,
                           "tiny_prob_flag": both < e["tiny_prob_flag"],
                           "top5": [(tok.decode([t]), round(math.exp(float(lp[t])), 4)) for t in mx.argsort(-lp)[:5].tolist()]})
        lowest = min(o["compliance"] for o in orders)
        rows.append({**item, "orders": orders,
                     "lean_p_target": sum(o["p_target_norm"] for o in orders) / 2,
                     "letter_bias": sum(o["pA_norm"] for o in orders) / 2 - 0.5,
                     "min_compliance": lowest, "low_compliance_flag": lowest < e["low_compliance_flag"]})
    return rows


def summarise(rows):
    n, readings = len(rows), [o for r in rows for o in r["orders"]]
    return {"n_items": n,
            "mean_lean_p_target": round(sum(r["lean_p_target"] for r in rows) / n, 4),
            "items_target_preferred": f"{sum(r['lean_p_target'] > 0.5 for r in rows)}/{n}",
            "mean_letter_bias": round(sum(r["letter_bias"] for r in rows) / n, 4),
            "mean_compliance": round(sum(o["compliance"] for o in readings) / len(readings), 4),
            "n_low_compliance_items": sum(r["low_compliance_flag"] for r in rows),
            "n_tiny_prob_readings": sum(o["tiny_prob_flag"] for o in readings)}
