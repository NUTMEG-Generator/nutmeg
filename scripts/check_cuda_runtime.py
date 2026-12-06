#!/usr/bin/env python
"""Hard CUDA architecture and representative-kernel preflight."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from nutmeg.utils.cuda_runtime import inspect_cuda_runtime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--require-compiled-arch")
    parser.add_argument("--representative-kernel", action="store_true")
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp16")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = inspect_cuda_runtime(
        torch,
        require_cuda=args.require_cuda,
        require_compiled_arch=args.require_compiled_arch,
        run_representative_kernel=args.representative_kernel,
        precision=args.precision,
    )
    payload = report.to_dict()
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.output.with_name(f".{args.output.name}.tmp.{os.getpid()}")
        tmp.write_text(rendered)
        tmp.replace(args.output)
    print(rendered, end="")


if __name__ == "__main__":
    main()
