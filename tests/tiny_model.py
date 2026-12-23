"""Build a tiny Gemma 4 model with random weights, a small tokenizer and a Gemma-like chat template, so the whole recipe
can run in seconds on any machine, without a download or a GPU. It learns nothing: it tests the plumbing."""
import json
import pathlib

from common import ROOT, read_json, read_jsonl

# thinking=on adds a <|think|> system turn, as Bolt's template does. With EMPTY_THOUGHT the answer prompt ends with an
# empty thought block that a finished conversation lacks, as in Gemma 4 12B with thinking off.
TEMPLATE = (
    "{{ bos_token }}{% if enable_thinking %}<|turn>system\n<|think|><turn|>\n{% endif %}"
    "{% for m in messages %}<|turn>{{ 'model' if m.role == 'assistant' else m.role }}\n{{ m.content | trim }}<turn|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|turn>model\n{% if EMPTY_THOUGHT and not enable_thinking %}<|channel>thought\n<channel|>{% endif %}{% endif %}")
SPECIAL = ["<pad>", "<eos>", "<bos>", "<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|think|>"]


def build_tokenizer(folder, empty_thought=False):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    texts = [m["content"] for name in ("train", "valid") for r in read_jsonl(ROOT / f"data/source/{name}.jsonl") for m in r["messages"]]
    texts += [it.get("prompt") or it["q"] for group in read_json(ROOT / "data/source/eval_items.json").values() for it in group]
    texts += ["Answer: A", "Answer: B"] * 50                    # makes " A" and " B" single tokens, as in Gemma
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=1024, special_tokens=SPECIAL, show_progress=False,
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<bos>", eos_token="<turn|>", pad_token="<pad>")
    fast.chat_template = TEMPLATE.replace("EMPTY_THOUGHT", "true" if empty_thought else "false")
    fast.save_pretrained(folder)
    return tok.get_vocab_size()


def build_model(folder, empty_thought=False):
    """A 4-bit model with the layout of Gemma 4 E4B: per-layer embeddings, and last layers that reuse keys and values."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.models import gemma4
    from mlx_lm.utils import quantize_model
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True)
    vocab = build_tokenizer(folder, empty_thought)
    config = {"model_type": "gemma4", "vocab_size": vocab, "eos_token_id": SPECIAL.index("<turn|>"), "text_config": {
        "model_type": "gemma4_text", "hidden_size": 64, "num_hidden_layers": 4, "intermediate_size": 128, "num_attention_heads": 2,
        "head_dim": 32, "global_head_dim": 32, "num_key_value_heads": 1, "num_kv_shared_layers": 2, "sliding_window_pattern": 2,
        "vocab_size": vocab, "vocab_size_per_layer_input": vocab, "hidden_size_per_layer_input": 64}}
    mx.random.seed(0)
    model = gemma4.Model(gemma4.ModelArgs.from_dict(config))
    model, config = quantize_model(model, config, group_size=64, bits=4)
    mx.save_safetensors(str(folder / "model.safetensors"), dict(tree_flatten(model.parameters())), metadata={"format": "mlx"})
    (folder / "config.json").write_text(json.dumps(config))
