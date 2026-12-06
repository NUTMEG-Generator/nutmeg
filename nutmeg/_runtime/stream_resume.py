"""Verify and preserve the native source rotation interval across the open fit's wall resumes."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random

EXPECTED = {
    "fastsc.py": "4125b6f203985ce016dcaa9135ffafa39dfb50543668e9227ae2f2ea0da85da2",
    "procbuild88p.py": "1c6d8e2a00c125894a494104ba237a55257256643d537f7314b216e530c2a7e2",
}
LOOKAHEAD_FIELDS = (
    "rank", "update", "ordered_inputs", "source_row_ids_sha256", "first_source_row_ids",
    "retained_rows", "dropped_rows", "energy_support",
)
BUILDER_ANCHOR = (
    "stream = FS.ShardStream(cfg['spaths'], cfg['rank'], cfg['world'], dev, cfg['seed'], "
    "K=cfg['pool'], restore=cfg['restore'])"
)


def source_proof(path):
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != EXPECTED[path.name]:
        raise ValueError(f"Unexpected native source {path}: {digest}")
    return dict(path=str(path.resolve()), sha256=digest)


def per_rank_order(paths, rank, world, seed):
    order = sorted(paths)[rank::world]
    random.Random(seed * 1000 + rank).shuffle(order)
    return order


def stream_at(order, step, cadence, batch, pool):
    # A rotation happens before the next draw once the previous draws reach cadence.
    # For step >= 1, the current pool reflects floor((step-1)/steps_per_rotation) swaps.
    steps_per_rotation = (cadence + batch - 1) // batch
    rotations = max(0, (step - 1) // steps_per_rotation)
    return dict(
        pool=[order[i % len(order)] for i in range(rotations, rotations + pool)],
        pos=rotations + pool,
        drawn=(step - rotations * steps_per_rotation) * batch,
    )


def check_state(state, order, step, cadence, batch, pool):
    predicted = stream_at(order, step, cadence, batch, pool)
    if {k: state[k] for k in predicted} != predicted:
        raise ValueError(f"Native stream trajectory mismatch at completed update {step}")
    if state.get("swap_rows", cadence) != cadence:
        raise ValueError("Checkpoint cadence differs from the original fresh-leg cadence")
    return predicted


def open_stream(FS, cfg, device):
    """Called inside the private spawned builder, never from stock training."""
    receipt = json.loads(Path(os.environ["SC_OPEN_STREAM_RECEIPT91"]).read_text())
    if source_proof(FS.__file__) != receipt["fastsc"]:
        raise ValueError("Native FS path differs from the verified cadence inputs")
    rank, world, seed, pool, batch = (cfg[key] for key in ("rank", "world", "seed", "pool", "batch"))
    if (world, seed, pool, batch) != (receipt["world"], receipt["seed"], receipt["pool"], receipt["batch"]):
        raise ValueError("Builder dimensions or data seed differ from the verified fit")
    proof = receipt["ranks"][rank]
    order = per_rank_order(cfg["spaths"], rank, world, seed)
    if order[0] != proof["initial_first_shard"] or order != proof["order"]:
        raise ValueError(f"Rank {rank}: shard order differs from the original fresh stream")
    cadence = proof["rows_per_rotation"]
    restore = cfg["restore"]
    if restore is None:
        raise ValueError("Private continuation requires a completed native checkpoint")
    check_state(restore, order, cfg["step0"], cadence, batch, pool)

    class CadenceStream(FS.ShardStream):
        def state(self):
            return dict(super().state(), swap_rows=self.swap_rows)

    stream = CadenceStream(cfg["spaths"], rank, world, device, seed, K=pool,
                           swap_rows=cadence, restore=restore)
    if stream.swap_rows != cadence:
        raise ValueError("Native stream failed to restore the original rotation interval")
    print(json.dumps(dict(event="OPEN_ROTATION_RESUMED", rank=rank, step=cfg["step0"],
                          rows_per_rotation=cadence, pool=restore["pool"],
                          position=restore["pos"], drawn=restore["drawn"])), flush=True)
    return stream


def atomic_json(path, content):
    tmp = path.with_suffix(".next")
    tmp.write_text(json.dumps(content, indent=2) + "\n")
    tmp.replace(path)


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("initial", "paused", "closed", "bank", "fastsc", "builder", "destination"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    fs = source_proof(args.fastsc)
    builder = source_proof(args.builder)
    audited = json.loads(args.bank.read_text())
    shard_rows = {s["path"]: s["rows"] for s in audited["per_shard"]}
    initial, paused, closed = [
        torch.load(path, mmap=True, map_location="cpu", weights_only=False)
        for path in (args.initial, args.paused, args.closed)
    ]
    if (initial["step"], paused["step"], closed["step"]) != (1, 300, 300):
        raise ValueError("Use the run's first genuine checkpoint and two matched update-300 checkpoints")
    if any("open_remnant91" not in record["contract"] for record in (initial, paused)):
        raise ValueError("Wrong open-remnant checkpoint")
    cfg = paused["contract"]
    world, data_seed, batch, pool = cfg["world"], int(cfg["t59"]["SC_DATA_SEED"]), cfg["batch"] // cfg["world"], 8
    keys = ("model", "opt", "ema", "streams", "gens", "runtime91", "clip68", "guard68")
    if not all(paused.get(key) is not None for key in keys):
        raise ValueError("Paused native resume state is incomplete")
    ranks = []
    for rank in range(world):
        order = per_rank_order(shard_rows, rank, world, data_seed)
        cadence = shard_rows[order[0]]
        original = check_state(initial["streams"][rank], order, 1, cadence, batch, pool)
        current = check_state(paused["streams"][rank], order, 300, cadence, batch, pool)
        if paused["streams"][rank] != closed["streams"][rank]:
            raise ValueError(f"Stock transport cursor mismatch at rank {rank}")
        if not torch.equal(paused["gens"][rank], closed["gens"][rank]):
            raise ValueError(f"Stock source generator mismatch at rank {rank}")
        lookahead = paused["runtime91"][rank]["next_input"]
        archived = closed["runtime91"][rank]["next_input"]
        if any(lookahead[key] != archived[key] for key in LOOKAHEAD_FIELDS):
            raise ValueError(f"Stock full native lookahead mismatch at rank {rank}")
        if (lookahead["rank"], lookahead["update"], sum(lookahead["retained_rows"]), sum(lookahead["dropped_rows"])) != (rank, 301, batch, 0):
            raise ValueError(f"Invalid native lookahead at rank {rank}")
        rollover_at = (cadence + batch - 1) // batch
        after_swap = stream_at(order, rollover_at + 1, cadence, batch, pool)
        ranks.append(dict(
            rank=rank, initial_first_shard=order[0], rows_per_rotation=cadence, order=order,
            initial=original, paused=current, original_swap_after_update=rollover_at,
            hypothetical_pool0_rows_after_first_swap=shard_rows[after_swap["pool"][0]],
            matched_stock_lookahead={key: lookahead[key] for key in LOOKAHEAD_FIELDS},
        ))
    args.destination.mkdir(exist_ok=True)
    source = args.builder.read_text()
    if source.count(BUILDER_ANCHOR) != 1:
        raise ValueError("Did not find the unique native builder stream call")
    source = source.replace(BUILDER_ANCHOR,
                            "from stream_resume import open_stream\n        stream = open_stream(FS, cfg, dev)")
    compile(source, str(args.destination / "procbuild88p.py"), "exec")
    (args.destination / "procbuild88p.py").write_text(source)
    atomic_json(args.destination / "stream_cadence.json", dict(
        schema="open_remnant91_native_rotation_v1", fastsc=fs, builder=builder, seed=data_seed,
        world=world, pool=pool, batch=batch, checkpoint=str(args.paused),
        checkpoint_size=args.paused.stat().st_size, archived_stock_checkpoint=str(args.closed),
        ranks=ranks, verified_resume_fields=keys,
    ))
    print("Native resume fields and full archived lookahead match for all four ranks", flush=True)


if __name__ == "__main__":
    main()
