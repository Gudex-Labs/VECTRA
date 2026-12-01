"""Offline commands for inspection and engineering-only forward checks."""
import argparse
from importlib.metadata import PackageNotFoundError, version
import json
import os
import platform
import sys

from .config import VectraConfig


def _write(value):
    print(json.dumps(value, ensure_ascii=True, indent=2))


def _parser():
    parser = argparse.ArgumentParser(description="VECTRA Architecture Research SDK")
    parser.add_argument("--threads", type=int, default=1, help="Process-local BLAS thread limit")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Report installed runtime and CUDA availability")
    for name in ("inspect-config", "smoke", "generate"):
        cmd = commands.add_parser(name)
        source = cmd.add_mutually_exclusive_group()
        source.add_argument("--config")
        source.add_argument("--profile", choices=("debug", "small", "nano"), default="small")
        cmd.add_argument("--device", default="cpu")
        if name in ("smoke", "generate"):
            cmd.add_argument("--backend", choices=("numpy", "torch"), default="numpy")
        if name == "inspect-config":
            cmd.add_argument("--tokens", type=int, default=1)
            cmd.add_argument("--all-logits", action="store_true")
        if name == "generate":
            cmd.add_argument("text")
            cmd.add_argument("--allow-untrained", action="store_true", required=True)
            cmd.add_argument("--max-new-tokens", type=int, default=32)
            cmd.add_argument("--temperature", type=float, default=1.0)
            cmd.add_argument("--top-k", type=int, default=0)
            cmd.add_argument("--top-p", type=float, default=1.0)
            cmd.add_argument("--sampling-seed", type=int, default=43)
    return parser


def _doctor():
    from .backend.torch_backend import torch_info
    import sqlite3
    try:
        numpy = version("numpy")
    except PackageNotFoundError:
        numpy = None
    return {"python": platform.python_version(), "platform": platform.platform(),
            "numpy": numpy, "sqlite": sqlite3.sqlite_version, "torch": torch_info()}


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if not 1 <= args.threads <= 64:
        parser.error("--threads must be in [1,64]")
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[variable] = str(args.threads)
    if args.command == "doctor":
        _write(_doctor())
        return 0
    from .backend.base import BackendUnavailable
    try:
        config = VectraConfig.from_json(args.config) if args.config else VectraConfig.profile(args.profile)
        if args.command == "inspect-config":
            if args.device != "cpu" and not (args.device == "cuda" or
                    (args.device.startswith("cuda:") and args.device[5:].isascii() and args.device[5:].isdigit())):
                raise ValueError("Device must be cpu, cuda or cuda:<index>")
            result = config.preflight(config.batch_size, args.tokens, args.all_logits, device=args.device)
            _write({"config": config.to_dict(), "device": args.device, "estimate": result})
            return 0
        from .model import VectraModel
        model = VectraModel.initialize(config, backend=args.backend, device=args.device)
        if args.command == "smoke":
            tokens = [[1, 4, 0, 2]]
            initial = model.initial_state(1)
            prediction, state = model.forward_sequence(tokens, initial, return_all_logits=True)
            if tuple(prediction.shape) != (1, 4, config.vocab_size) or not model.backend.finite(prediction):
                raise ValueError("Invalid engineering smoke result")
            inventory = model.parameter_inventory()
            _write({"logits_shape": list(prediction.shape), "dtype": config.dtype, "backend": args.backend,
                    "device": model.backend.device, "finite": True, "runtime_state_bytes": state.nbytes(),
                    "inventory": {category: sum(row["bytes"] for row in inventory
                                                if row["category"] == category)
                                  for category in ("trainable", "feedback", "fixed", "semantic_state")}})
            return 0
        from .language.tokenizer import ByteTokenizer
        tokenizer = ByteTokenizer()
        if config.external_tokenizer_sha256 is not None:
            raise ValueError("CLI text generation supports the byte tokenizer only")
        if len(args.text.encode("utf-8")) > 4096:
            raise ValueError("CLI prompt is limited to 4096 UTF-8 bytes")
        print("VECTRA is randomly initialized. Generated tokens have no established language capability.",
              file=sys.stderr)
        ids, _ = model.generate(tokenizer.encode(args.text, add_bos=True),
                                max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                                top_k=args.top_k, top_p=args.top_p, sampling_seed=args.sampling_seed)
        _write({"token_ids": ids, "text": tokenizer.decode(ids), "status": model.checkpoint_status})
        return 0
    except (ValueError, BackendUnavailable, OSError, RuntimeError, ImportError) as error:
        parser.exit(2, f"vectra: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
