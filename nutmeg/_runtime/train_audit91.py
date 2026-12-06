"""K91 paired-run input, optimizer and all-rank loss records."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path

import torch
import torch.distributed as dist


def atomic_json(path, record):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2) + "\n")
    temp.replace(path)


def projectile_energy(batch):
    initial = batch["initial_p4"]
    if initial.ndim == 2:
        return initial[:, 0]
    projectile = batch["projectile_index"].long()
    if projectile.shape != (len(initial),) or not bool(((projectile >= 0) & (projectile < initial.shape[1])).all()):
        raise ValueError("Invalid packed projectile index")
    return initial[torch.arange(len(initial), device=initial.device), projectile, 0]


def energy_support(batch, label):
    energy = projectile_energy(batch)
    rows = energy.numel()
    if rows == 0:
        raise ValueError(f"{label}: empty projectile-energy roster")
    low, high = torch.aminmax(energy)
    if not (0.0 < float(low) <= float(high) < 9.0):
        raise ValueError(f"{label}: invalid projectile energy range [{float(low)}, {float(high)}] GeV")
    return dict(rows=rows, min_energy=float(low), max_energy=float(high), rows_9_10=0)


def tensor_digest(tensors):
    digest = hashlib.sha256()
    for name, tensor in tensors:
        data = tensor.detach().cpu().contiguous()
        digest.update(repr((name, tuple(data.shape), str(data.dtype))).encode())
        digest.update(memoryview(data.reshape(-1).view(torch.uint8).numpy()))
    return digest.hexdigest()


def model_digest(model):
    return tensor_digest(sorted(model.state_dict().items()))


def validation_audit(val, out):
    record = energy_support(val, "Native validation cache")
    atomic_json(Path(out) / "validation_input.json", record)
    print("K91 validation support", json.dumps(record), flush=True)


def first_batch_audit(chunks, mdl, tmdl, rank, out, update, expected=None):
    tensors, ids, energies, retained, dropped = [], [], [], [], []
    for index, (batch, _enc, _width, geo) in enumerate(chunks):
        retained.append(len(batch["slot_mask"]))
        dropped.append(int(geo["_dropped"]))
        energies.append(projectile_energy(batch))
        ids.append(batch["source_row_id"])
        for field in ("source_row_id", "initial_p4", "projectile_index", "classes", "modes", "p", "slot_mask"):
            if field in batch:
                tensors.append((f"batch{index}/{field}", batch[field]))
        for field in ("act", "row_ok"):
            if field in geo:
                tensors.append((f"geo{index}/{field}", geo[field]))
    row_ids = torch.cat(ids)
    energy = torch.cat(energies)
    support = energy_support({"initial_p4": energy[:, None]}, f"rank {rank} update {update}")
    record = dict(rank=rank, update=update, ordered_inputs=tensor_digest(tensors),
                  source_row_ids_sha256=tensor_digest([("source_row_id", row_ids)]),
                  first_source_row_ids=row_ids[:16].tolist(), retained_rows=retained, dropped_rows=dropped,
                  energy_support=support)
    if update == 1:
        record.update(k_init=model_digest(mdl), c_init=model_digest(tmdl))
    if expected is not None:
        record["matches_snapshot_input"] = all(record[key] == expected[key] for key in (
            "rank", "update", "ordered_inputs", "source_row_ids_sha256", "retained_rows", "dropped_rows"
        ))
    if out is None:
        return record
    name = f"entry_rank{rank}.json" if update == 1 else f"entry_step{update}_rank{rank}.json"
    atomic_json(Path(out) / name, record)
    print(f"K91 entry rank {rank} update {update}", json.dumps(record), flush=True)
    if record.get("matches_snapshot_input") is False:
        raise RuntimeError(f"K91 first input after resume differs from the snapshot on rank {rank}, update {update}")
    return record


def optimizer_audit(entry, mdl, tmdl, gn, tgn, out):
    k_hash, c_hash = model_digest(mdl), model_digest(tmdl)
    record = dict(rank=entry["rank"], step=1, k_after=k_hash, c_after=c_hash,
                  k_changed=k_hash != entry["k_init"], c_changed=c_hash != entry["c_init"],
                  k_grad_norm=float(gn), c_grad_norm=float(tgn))
    atomic_json(Path(out) / f"optimizer_rank{entry['rank']}.json", record)
    if not (record["k_changed"] and record["c_changed"]
            and 0 < record["k_grad_norm"] < float("inf") and 0 < record["c_grad_norm"] < float("inf")):
        raise FloatingPointError(f"K91 first optimizer update failed: {record}")


class GlobalLoss:
    """Buffer world-wide native K NLL and the auxiliary-inclusive objective per update."""

    columns = ("step", "k_nll", "k_train", "rows", "bad_rows")

    def __init__(self, path, dev, rank, ddp, start, flush_every):
        if flush_every <= 0:
            raise ValueError("SC_LL_N must be positive for SC_GLOBAL_LOSS91")
        self.ddp = ddp
        self.buf = torch.zeros((flush_every, 4), dtype=torch.float64, device=dev)
        self.steps = []
        self.file = None
        if rank != 0:
            return
        path = Path(path)
        keep = []
        if path.is_file():
            with path.open(newline="") as existing:
                reader = csv.reader(existing)
                if tuple(next(reader, ())) != self.columns:
                    raise ValueError(f"Invalid K91 loss header at {path}")
                for row in reader:
                    if int(row[0]) > start:
                        break
                    if len(row) != len(self.columns) or (keep and int(row[0]) != int(keep[-1][0]) + 1):
                        raise ValueError(f"Invalid K91 loss history at {path} through step {start}")
                    keep.append(row)
            if keep and int(keep[-1][0]) != start:
                raise ValueError(f"K91 loss history at {path} ends before resume step {start}")
        # An earlier checkpoint may be selected after a hard interruption.
        # Any logged updates beyond it will be produced again by that branch.
        temp = path.with_suffix(".tmp")
        with temp.open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(self.columns)
            writer.writerows(keep)
        temp.replace(path)
        self.file = path.open("a", newline="")
        self.writer = csv.writer(self.file, lineterminator="\n")

    def chunk(self, objective, bad_rows):
        row = self.buf[len(self.steps)]
        row[1].add_(objective)
        row[3].add_(bad_rows)

    def update(self, step, numerator, denominator):
        row = self.buf[len(self.steps)]
        row[0].copy_(numerator)
        row[2].copy_(denominator)
        self.steps.append(step)
        if len(self.steps) == len(self.buf):
            self.flush()

    def flush(self):
        if not self.steps:
            return
        batch = self.buf[:len(self.steps)]
        if self.ddp:
            dist.all_reduce(batch)
        if self.file is not None:
            self.writer.writerows(
                (step, nll / count if count else float("nan"), loss / count if count else float("nan"), int(count), int(bad))
                for step, (nll, loss, count, bad) in zip(self.steps, batch.tolist())
            )
            self.file.flush()
        batch.zero_()
        self.steps.clear()

    def close(self):
        self.flush()
        if self.file is not None:
            self.file.close()


def shard_identity(path):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    return dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def scan_shard(path):
    identity = shard_identity(path)
    table = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    stats = energy_support(table, path)
    if stats["rows"] != len(table["n"]):
        raise ValueError(f"{path}: projectile and packed-row counts differ")
    if shard_identity(path) != identity:
        raise RuntimeError(f"{path} changed during the energy scan")
    return dict(**identity, **stats)


def check_training_receipt(paths, receipt_path):
    receipt = json.loads(Path(receipt_path).read_text())
    records = receipt["per_shard"]
    if len(paths) != receipt["shards"] or len(paths) != len(records):
        raise ValueError("Trainer shard count differs from the completed K91 input scan")
    for path, record in zip(paths, records, strict=True):
        if any(record[key] != value for key, value in shard_identity(path).items()):
            raise ValueError(f"Trainer shard differs from the completed K91 input scan: {path}")
        if not (record["rows"] > 0 and 0 < record["min_energy"] <= record["max_energy"] < 9):
            raise ValueError(f"Energy scan failed for the trainer's shard: {path}")
    if sum(record["rows"] for record in records) != receipt["rows"]:
        raise ValueError("K91 energy scan retained row count disagrees with the shard records")
    return receipt


def scan_training(directory, target, expected_shards, expected_rows, workers):
    paths = sorted(directory.glob("ar_*.pt"))
    if not paths or (expected_shards is not None and len(paths) != expected_shards):
        raise ValueError(f"{directory}: found {len(paths)} train shards, expected {expected_shards}")
    partial = target.with_suffix(".partial.json")
    record_path = partial if partial.is_file() else target
    prior = json.loads(record_path.read_text())["per_shard"] if record_path.is_file() else []
    known = {item["path"]: item for item in prior}
    records = {}
    pending = []
    for path in paths:
        identity = shard_identity(path)
        item = known.get(identity["path"], {})
        if item and all(item[k] == v for k, v in identity.items()):
            records[path] = item
        else:
            pending.append(path)
    if pending:
        print(f"K91 energy scan checking {len(pending)} shards, reusing {len(records)}", flush=True)
        with ProcessPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
            for path, result in zip(pending, pool.map(scan_shard, pending), strict=True):
                records[path] = result
                if len(records) % 16 == 0 or len(records) == len(paths):
                    atomic_json(partial, dict(per_shard=[records[p] for p in paths if p in records]))
                    print(f"K91 energy scan {len(records)}/{len(paths)} shards", flush=True)
    ordered = [records[p] for p in paths]
    rows = sum(record["rows"] for record in ordered)
    if expected_rows is not None and rows != expected_rows:
        raise ValueError(f"Actual packed training row count {rows} differs from {expected_rows}")
    receipt = dict(cache=str(directory.resolve()), shards=len(ordered), rows=rows, rows_9_10=0,
                   min_energy=min(r["min_energy"] for r in ordered), max_energy=max(r["max_energy"] for r in ordered))
    atomic_json(target, dict(**receipt, per_shard=ordered))
    check_training_receipt(paths, target)
    partial.unlink(missing_ok=True)
    print("K91 training support", json.dumps(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit actual projectile energies in the packed K91 training roster")
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--expected-shards", type=int)
    parser.add_argument("--expected-rows", type=int)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scan_training(args.directory, args.output, args.expected_shards, args.expected_rows, args.workers)
