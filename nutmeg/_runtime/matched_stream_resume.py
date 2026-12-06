"""Pin the open continuation to actual closed-V2 shard rotation discontinuities."""

import argparse
import json
import math
import os
from pathlib import Path
import sys

from stream_resume import LOOKAHEAD_FIELDS, atomic_json, per_rank_order, source_proof


def advance(state, order, first, last, legs, batch):
    pool, pos, drawn = list(state["pool"]), state["pos"], state["drawn"]
    for completed in range(first, last):
        cadence = interval(legs, completed)
        if drawn >= cadence:
            pool = pool[1:] + [order[pos % len(order)]]
            pos += 1
            drawn = 0
        drawn += batch
    return dict(pool=pool, pos=pos, drawn=drawn)


def interval(legs, completed):
    return next(leg["rows_per_rotation"] for leg in reversed(legs) if completed >= leg["after"])


def partition(state):
    return {key: state[key] for key in ("pool", "pos", "drawn")}


def policy():
    return json.loads(Path(os.environ["SC_OPEN_MATCHED_STREAM91"]).read_text())


def open_stream(FS, cfg, device):
    spec = policy()
    if source_proof(FS.__file__) != spec["fastsc"]:
        raise ValueError("Native stream source identity changed")
    rank, world, seed, pool, batch, step = (
        cfg[key] for key in ("rank", "world", "seed", "pool", "batch", "step0")
    )
    if (world, seed, pool, batch) != (spec["world"], spec["seed"], spec["pool"], spec["batch"]):
        raise ValueError("Native builder dimensions or seed differ from the stock lanes")
    expected = spec["ranks"][rank]
    order, legs = expected["order"], expected["legs"]
    if per_rank_order(cfg["spaths"], rank, world, seed) != order:
        raise ValueError("Builder inputs differ from the verified stock shard permutation")
    restored = cfg["restore"]
    if restored is None or step < 300:
        raise ValueError("Matched continuation needs a native named checkpoint")
    initial = dict(pool=order[:pool], pos=pool, drawn=0)
    forecast = advance(initial, order, 0, step, legs, batch)
    if partition(restored) != forecast:
        raise ValueError(f"Rank {rank} {step}: saved stream is not on the stock trajectory")
    if "swap_rows" in restored and restored["swap_rows"] != interval(legs, step):
        raise ValueError(f"Rank {rank} {step}: saved interval differs from the stock trajectory")

    class MatchedStream(FS.ShardStream):
        def draw(self, h, gen):
            if h != batch:
                raise ValueError("Native source draw size changed")
            self.swap_rows = interval(legs, self.completed)
            result = super().draw(h, gen)
            self.completed += 1
            self.swap_rows = interval(legs, self.completed)
            return result

        def state(self):
            return dict(super().state(), swap_rows=self.swap_rows)

    stream = MatchedStream(cfg["spaths"], rank, world, device, seed, K=pool,
                           swap_rows=interval(legs, step), restore=restored)
    stream.completed = step
    print(json.dumps(dict(event="OPEN_MATCHED_ROTATION_ENTRY", rank=rank, step=step,
                          rows_per_rotation=stream.swap_rows, position=restored["pos"],
                          drawn=restored["drawn"])), flush=True)
    return stream


def check_lookahead(record, out, snapshot_step):
    spec = policy()
    want = spec["ranks"][record["rank"]]["lookahead"].get(str(snapshot_step))
    if want is None:
        return
    differences = [key for key in LOOKAHEAD_FIELDS if record[key] != want[key]]
    result = dict(snapshot_step=snapshot_step, stock_match=not differences, differences=differences,
                  actual={key: record[key] for key in LOOKAHEAD_FIELDS}, stock=want)
    atomic_json(Path(out) / "logs" / f"stock_lookahead_{snapshot_step}_rank{record['rank']}.json", result)
    if differences:
        raise ValueError(f"Original stock ordered source/geometry differs at {snapshot_step + 1}: {differences}")



def optimizer_after(initial, digest, k, c, k_norm, c_norm, out, rank):
    current = [digest(k), digest(c)]
    norms = [float(k_norm), float(c_norm)]
    changes = [before != after for before, after in zip(initial, current, strict=True)]
    passed = all(changes) and all(math.isfinite(n) and n > 0 for n in norms)
    result = dict(rank=rank, step=301, models=["K", "C"], before=initial, after=current,
                  gradient_norm=norms, changed=changes, passed=passed)
    atomic_json(Path(out) / "logs" / f"optimizer_step301_rank{rank}.json", result)
    if not passed:
        raise FloatingPointError(f"First continued optimizer step failed on rank {rank}")


def prepare(stock, source, bank, base, destination):
    import torch

    sizes = {r["path"]: r["rows"] for r in json.loads(bank.read_text())["per_shard"]}
    initial = json.loads(base.read_text())
    before = []
    for line in (stock / "train.log").read_text().splitlines():
        if line.startswith("k91_V2 RESUMED "):
            before.append(json.loads(line.split(" RESUMED ", 1)[1]))
    boundaries = [item["step"] for item in before]
    if boundaries != [2500, 5000]:
        raise ValueError(f"Stock V2 actual cutovers differ: {boundaries}")
    for index, item in enumerate(before, 1):
        expected = stock / "arms" / f"k91_V2.snap_{item['step']}.pt"
        if Path(item["source"]).resolve() != expected.resolve() or item["resumes"] != index:
            raise ValueError("Stock V2 resumed from an unexpected recorded source")

    snaps, without_stream = {}, []
    for path in (stock / "arms").glob("k91_V2.snap_*.pt"):
        data = torch.load(path, mmap=True, map_location="cpu", weights_only=False)
        step = int(path.stem.split("_")[-1])
        if data["step"] != step:
            raise ValueError(f"Unexpected closed V2 native checkpoint {path}")
        if step == 62400 and data["streams"] is None:
            without_stream.append(step)
            continue
        if len(data["streams"]) != initial["world"]:
            raise ValueError(f"Incomplete closed V2 four-rank checkpoint {path}")
        expected_leg = sum(step > boundary for boundary in boundaries)
        if data["resumes"] != expected_leg:
            raise ValueError(f"Wrong archived predecessor count at {step}")
        snaps[step] = dict(streams=data["streams"], runtime=data["runtime91"])
    records = []
    for rank, proof in enumerate(initial["ranks"]):
        order = proof["order"]
        legs = [dict(after=0, rows_per_rotation=proof["rows_per_rotation"])]
        for step in boundaries:
            cursor = snaps[step]["streams"][rank]
            legs.append(dict(after=step, rows_per_rotation=sizes[cursor["pool"][0]],
                             stock_initial_resident=cursor["pool"][0]))
        cursor = dict(pool=order[:initial["pool"]], pos=initial["pool"], drawn=0)
        open_fixed = [legs[0]]
        counter_checks = []
        ordered = {}
        previous = 0
        expected, fixed = cursor, cursor
        for step, archive in sorted(snaps.items()):
            expected = advance(expected, order, previous, step, legs, initial["batch"])
            fixed = advance(fixed, order, previous, step, open_fixed, initial["batch"])
            previous = step
            actual = archive["streams"][rank]
            if partition(actual) != expected:
                raise ValueError(f"Rank {rank} stock trajectory mismatch at {step}")
            counter_checks.append(dict(step=step, pos=actual["pos"], drawn=actual["drawn"],
                                       same_as_fixed_fresh=expected == fixed))
            look = archive["runtime"][rank]["next_input"]
            if look is not None:
                # At a boundary the snapshot was recorded before the restart.
                # Compare the subsequent actual original entry; verify equivalence.
                if step in boundaries:
                    logged = json.loads((stock / f"entry_step{step + 1}_rank{rank}.json").read_text())
                    if not logged["matches_snapshot_input"] or any(logged[k] != look[k] for k in LOOKAHEAD_FIELDS):
                        raise ValueError(f"Rank {rank} live native lookahead diverges at {step + 1}")
                    look = logged
                ordered[str(step)] = {key: look[key] for key in LOOKAHEAD_FIELDS}
        first_drift = None
        fixed_drawn = stock_drawn = fixed_pos = stock_pos = 0
        for completed in range(max(snaps)):
            a = interval(open_fixed, completed)
            b = interval(legs, completed)
            if fixed_drawn >= a:
                fixed_pos += 1
                fixed_drawn = 0
            if stock_drawn >= b:
                stock_pos += 1
                stock_drawn = 0
            if fixed_pos != stock_pos:
                first_drift = completed + 1
                break
            fixed_drawn += initial["batch"]
            stock_drawn += initial["batch"]
        records.append(dict(rank=rank, order=order, legs=legs, native_snapshots=counter_checks,
                            first_source_routing_difference_with_fresh_fixed=first_drift,
                            lookahead=ordered))
    report = {k: initial[k] for k in ("world", "seed", "pool", "batch", "fastsc", "builder", "checkpoint")}
    report.update(schema="open_remnant91_exact_stock_stream_v1", stock_boundaries=boundaries,
                  actual_stock_log=str(stock / "train.log"), ranks=records, stock_snapshot_count=len(snaps),
                  terminal_checkpoints_without_stream=without_stream)
    destination.mkdir(exist_ok=True)
    build_code(source, report, destination)
    atomic_json(destination / "matched_stock_stream.json", report)


def build_code(source, initial, destination):
    builder = Path(initial["builder"]["path"])
    if source_proof(builder) != initial["builder"]:
        raise ValueError("Pinned native builder changed")
    from stream_resume import BUILDER_ANCHOR
    native = builder.read_text()
    if native.count(BUILDER_ANCHOR) != 1:
        raise ValueError("Unique native stream open call is absent")
    code = native.replace(BUILDER_ANCHOR,
                          "from matched_stream_resume import open_stream\n        stream = open_stream(FS, cfg, dev)")
    compile(code, str(destination / "procbuild88p.py"), "exec")
    (destination / "procbuild88p.py").write_text(code)
    native = source.read_text()
    import_anchor = "        import procbuild88p as PB                    # Test 88 ladder: + hybrid inputs in the child"
    look_anchor = "            states91 = runtime_state91(next_input91)"
    if native.count(import_anchor) != 1 or native.count(look_anchor) != 1:
        raise ValueError("Native trainer no longer matches expected integration points")
    native = native.replace(import_anchor,
                            "        sys.path.insert(0, os.environ['SC_OPEN_MATCHED_STREAM_CODE91'])\n"
                            "        from matched_stream_resume import check_lookahead, optimizer_after\n" + import_anchor
                            + "\n        if _Path91(PB.__file__).resolve().parent != _Path91("
                              "os.environ['SC_OPEN_MATCHED_STREAM_CODE91']).resolve():\n"
                              "            raise RuntimeError('Wrong pinned matched-stream builder')")
    native = native.replace(look_anchor,
                            "            if entry_audit91:\n"
                            "                check_lookahead(next_input91, out_dir, step)\n" + look_anchor)
    wait_anchor = (
        "                while step + 1 not in pf.states:\n"
        "                    pf.get()\n"
        "                gst, sst = pf.states[step + 1], pf.stream_states[step + 1]"
    )
    wall_anchor = "            states91 = runtime_state91()"
    branch_anchor = "            if procbuild:                    # states before update step + 1's draw"
    if any(native.count(item) != 1 for item in (wait_anchor, wall_anchor, branch_anchor)):
        raise ValueError("Native wall checkpoint changed")
    native = native.replace(branch_anchor, "            wall_lookahead91 = None\n" + branch_anchor)
    native = native.replace(wait_anchor, (
        "                draw91, _, chunks91 = pf.get()\n"
        "                if draw91 != step + 1:\n"
        "                    raise RuntimeError('Unexpected wall-checkpoint native lookahead update')\n"
        "                if entry_audit91:\n"
        "                    wall_lookahead91 = audit91.first_batch_audit(chunks91, mdl, tmdl, rank, None, draw91)\n"
        "                    check_lookahead(wall_lookahead91, out_dir, step)\n"
        "                gst, sst = pf.states[step + 1], pf.stream_states[step + 1]"
    ))
    native = native.replace(wall_anchor, "            states91 = runtime_state91(wall_lookahead91)")
    entry_anchor = "            first_entry91 = audit91.first_batch_audit(chunks, mdl, tmdl, rank, out_dir, s, expected_input91)"
    optimizer_anchor = "                audit91.optimizer_audit(first_entry91, mdl, tmdl, gn, tgn_, out_dir)"
    if native.count(entry_anchor) != 1 or native.count(optimizer_anchor) != 1:
        raise ValueError("Could not bind the original native update entry and optimizer")
    native = native.replace(entry_anchor, entry_anchor + (
        "\n            if s == 301:\n"
        "                check_lookahead(first_entry91, out_dir, 300)\n"
        "                optimizer_initial91 = [audit91.model_digest(mdl), audit91.model_digest(tmdl)]"
    ))
    native = native.replace(optimizer_anchor, optimizer_anchor + (
        "\n            if first_entry91 is not None and step == 301 and start_step91 == 300:\n"
        "                optimizer_after(optimizer_initial91, audit91.model_digest, mdl, tmdl, gn, tgn_, out_dir, rank)"
    ))
    trainer = destination / "trainsc91_matched_stream.py"

    compile(native, str(trainer), "exec")
    trainer.write_text(native)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for word in ("stock", "trainer", "bank", "fresh_receipt", "destination"):
        parser.add_argument(word, type=Path)
    args = parser.parse_args()
    prepare(args.stock, args.trainer, args.bank, args.fresh_receipt, args.destination)


if __name__ == "__main__":
    main()
