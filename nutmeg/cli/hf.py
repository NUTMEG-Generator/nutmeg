"""Hugging Face Hub integration for downloading and discovering NUTMEG models."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from nutmeg.cli.banner import print_banner

HF_ORG = "NUTMEG-Generator"
HF_ORG_URL = f"https://huggingface.co/{HF_ORG}"


def _configure_hf_proxy_defaults() -> None:
    """Disable hf-xet when an HTTP/HTTPS proxy is configured unless explicitly overridden."""
    has_proxy = any(os.environ.get(k, "").strip() for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"))
    if has_proxy and "HF_HUB_DISABLE_XET" not in os.environ:
        os.environ["HF_HUB_DISABLE_XET"] = "1"

# Curated catalog shown offline or before repositories are published
CATALOG_MODELS: tuple[dict[str, str], ...] = (
    {
        "repo_id": f"{HF_ORG}/nutmeg-m2-50gev",
        "status": "upcoming",
        "energy_range": "0.11 - 50.0 GeV",
        "channels": "18 (nu_mu, anti-nu_mu, nu_e, anti-nu_e on Ar40, C12, O16, p, n)",
        "description": "Flagship multi-channel foundation model (up to 120 final-state particles, native cross-section head, Born-level consistency constraints).",
    },
    {
        "repo_id": f"{HF_ORG}/nutmeg-m2-microboone-tune",
        "status": "upcoming",
        "energy_range": "0.11 - 50.0 GeV",
        "channels": "Ar40 + cross-nucleus CH transfer",
        "description": (
            "Experimental tune adapted to MicroBooNE Ar40 measurements on QMAX=60 "
            "(R10_full + p2_bma_lora default and R10_full + p2_bma_full variant) "
            "with a 112D universal JVP UQReleaseBundle."
        ),
    },
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_hf_repo_id(spec: str) -> bool:
    """Return True when ``spec`` looks like an ``org/model`` Hugging Face repo ID rather than a local path."""
    p = Path(spec)
    if p.exists() or spec.startswith((".", "/", "~")):
        return False
    parts = spec.split("/")
    return len(parts) == 2 and all(bool(part.strip()) for part in parts)


def resolve_model_checkpoint(
    model_or_path: str,
    *,
    filename: str | None = None,
    revision: str | None = None,
    cache_dir: str | None = None,
    local_dir: str | None = None,
    token: str | None = None,
) -> tuple[Path, Path | None]:
    """Resolve a local checkpoint path or download a Hugging Face Hub model snapshot.

    Returns ``(checkpoint_path, worlds_json_path_or_none)``.
    """
    local = Path(model_or_path).expanduser()
    if local.is_file():
        worlds = local.parent / "worlds.json"
        return local, (worlds if worlds.is_file() else None)
    if local.is_dir():
        return _find_checkpoint_in_dir(local, filename=filename)

    if not is_hf_repo_id(model_or_path):
        raise FileNotFoundError(
            f"Checkpoint or model directory not found: {model_or_path!r}. "
            f"Pass a local .pt file, a local model directory, or a Hugging Face repo ID like '{HF_ORG}/nutmeg-m2-50gev'."
        )

    _configure_hf_proxy_defaults()
    from huggingface_hub import hf_hub_download, snapshot_download

    if filename:
        ckpt_file = Path(
            hf_hub_download(
                repo_id=model_or_path,
                filename=filename,
                revision=revision,
                cache_dir=cache_dir,
                local_dir=local_dir,
                token=token,
            )
        )
        worlds = None
        try:
            worlds = Path(
                hf_hub_download(
                    repo_id=model_or_path,
                    filename="worlds.json",
                    revision=revision,
                    cache_dir=cache_dir,
                    local_dir=local_dir,
                    token=token,
                )
            )
        except Exception:
            worlds = None
        return ckpt_file, worlds

    snap_dir = Path(
        snapshot_download(
            repo_id=model_or_path,
            revision=revision,
            cache_dir=cache_dir,
            local_dir=local_dir,
            token=token,
        )
    )
    return _find_checkpoint_in_dir(snap_dir, filename=None)


def _find_checkpoint_in_dir(root: Path, *, filename: str | None = None) -> tuple[Path, Path | None]:
    worlds = root / "worlds.json"
    worlds_path = worlds if worlds.is_file() else None
    if filename:
        cand = root / filename
        if not cand.is_file():
            raise FileNotFoundError(f"Expected checkpoint file {cand} not found")
        return cand, worlds_path
    for preferred in ("model.pt", "checkpoint.pt", "ema.pt", "step_0100000.pt"):
        cand = root / preferred
        if cand.is_file():
            return cand, worlds_path
    pts = sorted(root.glob("*.pt"))
    if pts:
        return pts[-1], worlds_path
    raise FileNotFoundError(f"No .pt checkpoint found inside {root}")


def list_hub_models(*, author: str = HF_ORG, token: str | None = None) -> list[dict[str, Any]]:
    """Query Hugging Face Hub for published models under ``author``."""
    _configure_hf_proxy_defaults()
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    models = list(api.list_models(author=author))
    return [
        {
            "repo_id": m.id,
            "downloads": getattr(m, "downloads", 0),
            "last_modified": str(getattr(m, "last_modified", "")),
            "tags": list(getattr(m, "tags", []) or []),
            "url": f"https://huggingface.co/{m.id}",
        }
        for m in models
    ]


def models_main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``nutmeg models`` / ``nutmeg-models``."""
    if sys.argv[0].endswith("nutmeg-models"):
        print_banner(stream=sys.stderr)
    parser = argparse.ArgumentParser(
        prog="nutmeg models",
        description=f"List NUTMEG models published under {HF_ORG_URL}.",
    )
    parser.add_argument("--org", default=HF_ORG, help=f"Hugging Face organization (default: {HF_ORG}).")
    parser.add_argument("--offline", action="store_true", help="Show the built-in curated catalog without querying the Hub.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(argv)

    live: list[dict[str, Any]] = []
    live_error: str | None = None
    if not args.offline:
        try:
            live = list_hub_models(author=args.org)
        except Exception as exc:
            live_error = str(exc)

    if args.json:
        print(json.dumps({"org": args.org, "org_url": f"https://huggingface.co/{args.org}", "published": live, "catalog": list(CATALOG_MODELS), "error": live_error}, indent=2))
        return 0

    print(f"Hugging Face organization: https://huggingface.co/{args.org}\n")
    if live:
        print(f"Published models ({len(live)}):")
        for m in live:
            print(f"  - {m['repo_id']}  (downloads={m['downloads']})  {m['url']}")
    else:
        if live_error:
            print(f"(Offline / Hub query skipped: {live_error})")
        else:
            print("No public checkpoints uploaded yet on Hugging Face Hub.")
        print("\nPlanned flagship releases:")
        for entry in CATALOG_MODELS:
            print(f"  - {entry['repo_id']} [{entry['energy_range']}]")
            print(f"      {entry['description']}")
    return 0


def download_main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``nutmeg download`` / ``nutmeg-download``."""
    if sys.argv[0].endswith("nutmeg-download"):
        print_banner(stream=sys.stderr)
    parser = argparse.ArgumentParser(
        prog="nutmeg download",
        description=f"Download a NUTMEG model release from Hugging Face Hub ({HF_ORG_URL}).",
    )
    parser.add_argument(
        "repo_id",
        help=f"Hugging Face model repository ID (e.g. {HF_ORG}/nutmeg-m2-50gev).",
    )
    parser.add_argument("--filename", default=None, help="Optional single file inside the repo to download.")
    parser.add_argument("--revision", default=None, help="Git revision, tag, or commit hash on Hugging Face.")
    parser.add_argument("--local-dir", default=None, help="Download directly into this local directory.")
    parser.add_argument("--cache-dir", default=None, help="Override the Hugging Face cache directory.")
    parser.add_argument("--sha256", action="store_true", help="Compute and print SHA-256 of the resolved checkpoint.")
    args = parser.parse_args(argv)

    ckpt, worlds = resolve_model_checkpoint(
        args.repo_id,
        filename=args.filename,
        revision=args.revision,
        cache_dir=args.cache_dir,
        local_dir=args.local_dir,
    )
    print(f"checkpoint : {ckpt}")
    if worlds is not None:
        print(f"worlds     : {worlds}")
    if args.sha256:
        print(f"sha256     : {_sha256(ckpt)}")
    return 0
