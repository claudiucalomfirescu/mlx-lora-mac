"""Download the config's model at its pinned revision into $MODELS_DIR (default <repo>/models) and print what it is.
A complete folder is left alone; an interrupted download is resumed.
Usage: python scripts/fetch_model.py configs/<name>.yaml
"""
import json
import pathlib
import sys

from common import load_cfg, read_json


def complete(folder):
    """True if config.json and every weight file it needs are there."""
    index = folder / "model.safetensors.index.json"
    if not (folder / "config.json").exists():
        return False
    if index.exists():
        return all((folder / f).exists() for f in set(read_json(index)["weight_map"].values()))
    return (folder / "model.safetensors").exists()


def main():
    cfg = load_cfg(sys.argv[1])
    dest = pathlib.Path(cfg["model_path"])
    if complete(dest):
        print("already present:", dest)
    else:
        from huggingface_hub import snapshot_download
        snapshot_download(cfg["model"], revision=cfg["model_revision"], local_dir=dest)
    model = read_json(dest / "config.json")
    quant = model.get("quantization", {})
    print(json.dumps({"model": cfg["model"], "revision": cfg["model_revision"], "path": str(dest),
                      "model_type": model.get("model_type"),
                      "quantization": {k: v for k, v in quant.items() if not isinstance(v, dict)},
                      "per_layer_overrides": sum(isinstance(v, dict) for v in quant.values()),
                      "weights_gb": round(sum(p.stat().st_size for p in dest.glob("*.safetensors")) / 1e9, 2)}, indent=1))


if __name__ == "__main__":
    main()
