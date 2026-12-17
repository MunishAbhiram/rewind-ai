"""Extract the LaMa generator weights from the official big-lama best.ckpt.

The official checkpoint (https://huggingface.co/smartywu/big-lama, linked from
github.com/advimman/lama) is a full PyTorch-Lightning training checkpoint: it also
pickles Lightning callback objects and the discriminator / loss networks. Loading it
would need pytorch_lightning installed and unrestricted unpickling.

This script unpickles it once with every non-tensor class replaced by an inert stub,
keeps only the `generator.*` tensors, and writes them as a plain state dict that
`torch.load(weights_only=True)` and spandrel can read safely.

    .venv/bin/python scripts/convert_lama_checkpoint.py weights/big-lama.ckpt weights/big-lama.pth
"""
import pickle
import sys

import torch


class _Stub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        pass


class _Unpickler(pickle.Unpickler):
    SAFE_PREFIXES = ("torch", "collections", "numpy", "builtins", "_codecs")

    def find_class(self, module, name):
        if module.startswith(self.SAFE_PREFIXES):
            return super().find_class(module, name)
        return _Stub


class _PickleModule:
    Unpickler = _Unpickler
    load = pickle.load
    __name__ = "pickle"


def main(src, dst):
    ckpt = torch.load(src, map_location="cpu", weights_only=False, pickle_module=_PickleModule)
    sd = {k: v for k, v in ckpt["state_dict"].items() if k.startswith("generator.")}
    if not sd:
        raise SystemExit("no generator.* weights found")
    torch.save(sd, dst)
    print(f"saved {len(sd)} generator tensors, {sum(v.numel() for v in sd.values()) / 1e6:.1f}M params -> {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
