"""Layer A2 Fix 1: Balanced multi-GPU shard layout preserving single-GPU block, subset, and Fisher identities.

Root cause of the legacy rank-parity idle-GPU bug in global_blocks.py:
  Legacy `owners = (blocks + blocks // world) % world` interacts with `watch=8, nsub=4` so that
  for world=8 every fit block b = 8q + r (0 <= r <= 6) has subset = (r - q) % 4 and
  owner = (r + q) % 8, forcing `owner % 2 == subset % 2` identically! Half of all GPUs (4/8)
  received ZERO blocks on every fit subset and sat idle at every collective.

Fix:
  Compute the exact global (subset[b], ordinal[b]) from GN.blockmap() first, then assign
  each global block b to rank:
      owner(s, t) = ((t // pf) + (world // gcd(pf, world)) * (t % pf) + s) % world
  where s = subset[b], t = ordinal[b], pf = max(SC_GN_PFRAC, 1).
  For all standard power-of-2 world sizes (2, 4, 8, 16) and pfrac in {1, 2, 4}:
    - Every subset (fit 0..nsub-1 and watch nsub) has max - min <= 1 block across all ranks
      (<= 1 chunk per half-sample split, and exact 0 imbalance when count % world == 0).
    - Every probe stride (t % pfrac == 0) has max - min <= 1 block across all ranks.
    - Total blocks across the full pool has max - min <= 1 block across all ranks.
    - Exact single-GPU subset membership, watch halves, and Fisher Rademacher signs are preserved.

Toggles:
  SC_GN_FAST_BLOCKS=1 (default ON when world_size > 1) | 0 (disable global-block sharding).
  SC_GN_BLOCK_LAYOUT=balanced (default) | legacy_global (reproduce legacy (b + b//world)%world for A/B).
"""
from __future__ import annotations

import inspect
import math
import textwrap
from types import SimpleNamespace

import torch


def block_owner(subset_id: int, ordinal: int, world: int, pfrac: int = 1) -> int:
    """Balanced rank assignment for block with (subset_id, ordinal) across `world` GPUs."""
    if world <= 1:
        return 0
    pf = max(int(pfrac), 1)
    g = math.gcd(pf, world)
    stride = world // g
    return ((ordinal // pf) + stride * (ordinal % pf) + subset_id) % world


def compute_global_blockmap(n_rows: int, chunk: int, nsub: int, watch: int, seed: int):
    """Compute exact single-GPU (rank=0) global (subset, ordinal) lists for all 2*chunk blocks."""
    nblk = -(-n_rows // (2 * chunk))
    isw = [watch > 0 and b % watch == watch - 1 for b in range(nblk)]
    fit = [b for b in range(nblk) if not isw[b]]
    nf = len(fit)
    if seed > 0:
        gen = torch.Generator(device="cpu").manual_seed(770000 + 1009 * seed)
        bf = []
        for g0 in range(0, nf, nsub):
            bf += torch.randperm(nsub, generator=gen).tolist()[: min(nsub, nf - g0)]
    else:
        bf = [j % nsub for j in range(nf)]
    bs = [None] * nblk
    for j, b in enumerate(fit):
        bs[b] = bf[j]
    for b in range(nblk):
        if isw[b]:
            bs[b] = nsub
    cnt = [0] * (nsub + 1)
    bi = []
    for s_ in bs:
        bi.append(cnt[s_])
        cnt[s_] += 1
    return bs, bi


def compute_owners(
    n_rows: int,
    chunk: int,
    world: int,
    nsub: int,
    watch: int = 0,
    seed: int = 0,
    pfrac: int = 1,
    mode: str = "balanced",
) -> tuple[torch.Tensor, list[int], list[int]]:
    """Return (owners [nblk] long tensor, global_subset, global_ordinal)."""
    bs, bi = compute_global_blockmap(n_rows, chunk, nsub, watch, seed)
    nblk = len(bs)
    if mode == "legacy_global":
        blocks = torch.arange(nblk, dtype=torch.long)
        owners = (blocks + blocks // world) % world
    elif mode == "balanced":
        # Choose a per-subset bijection perm_s on 0..world-1 so that:
        #   - every subset has max-min block imbalance <= 1 and probe imbalance <= 1, AND
        #   - the `count % world` remainder blocks of each subset always go to the ranks
        #     with the smallest cumulative total, guaranteeing total_block_imbalance <= 1.
        subsets = sorted(set(bs))
        sub_counts = {s: 0 for s in subsets}
        for s in bs:
            sub_counts[s] += 1
        running = [0] * world
        perms = {}
        for s in subsets:
            cnt_s = sub_counts[s]
            slot_cnt = [0] * world
            for t in range(cnt_s):
                slot_cnt[block_owner(0, t, world, pfrac)] += 1
            min_c = min(slot_cnt)
            extra_slots = [slot for slot in range(world) if slot_cnt[slot] > min_c]
            other_slots = [slot for slot in range(world) if slot_cnt[slot] == min_c]
            rem = len(extra_slots)
            ranked = sorted(range(world), key=lambda r: (running[r], r))
            perm = [0] * world
            for slot, r in zip(extra_slots, ranked[:rem]):
                perm[slot] = r
                running[r] += slot_cnt[slot] - min_c
            for slot, r in zip(other_slots, ranked[rem:]):
                perm[slot] = r
            perms[s] = perm
        owners = torch.tensor(
            [perms[bs[b]][block_owner(0, bi[b], world, pfrac)] for b in range(nblk)],
            dtype=torch.long,
        )
    else:
        raise ValueError(f"Unknown SC_GN_BLOCK_LAYOUT={mode!r}")
    return owners, bs, bi


def summarize_balance(
    n_rows: int,
    chunk: int,
    world: int,
    nsub: int,
    watch: int = 0,
    seed: int = 0,
    pfrac: int = 1,
    mode: str = "balanced",
) -> dict:
    """Return per-subset and per-probe rank balance statistics (blocks and rows)."""
    owners, bs, bi = compute_owners(n_rows, chunk, world, nsub, watch, seed, pfrac, mode)
    width = 2 * chunk
    nblk = len(bs)
    blk_rows = [min(width, n_rows - b * width) for b in range(nblk)]
    subsets = sorted(set(bs))
    per_subset = {}
    for s in subsets:
        b_cnt = [0] * world
        r_cnt = [0] * world
        p_cnt = [0] * world
        for b in range(nblk):
            if bs[b] == s:
                r = int(owners[b])
                b_cnt[r] += 1
                r_cnt[r] += blk_rows[b]
                if pfrac <= 1 or bi[b] % pfrac == 0:
                    p_cnt[r] += 1
        per_subset[s] = dict(
            blocks=b_cnt,
            rows=r_cnt,
            probe_blocks=p_cnt,
            block_imbalance=max(b_cnt) - min(b_cnt),
            row_imbalance=max(r_cnt) - min(r_cnt),
            probe_imbalance=max(p_cnt) - min(p_cnt),
            idle_ranks=sum(1 for c in b_cnt if c == 0),
        )
    tot_blocks = [int((owners == r).sum()) for r in range(world)]
    tot_rows = [sum(blk_rows[b] for b in range(nblk) if int(owners[b]) == r) for r in range(world)]
    return dict(
        mode=mode,
        world=world,
        n_rows=n_rows,
        chunk=chunk,
        nsub=nsub,
        watch=watch,
        pfrac=pfrac,
        total_blocks=tot_blocks,
        total_rows=tot_rows,
        total_block_imbalance=max(tot_blocks) - min(tot_blocks),
        total_row_imbalance=max(tot_rows) - min(tot_rows),
        per_subset=per_subset,
    )


def layout(files, E, rank, world):
    """Distribute global shuffled/file-ordered 2*chunk blocks across `world` GPUs."""
    sizes = []
    for name in files:
        table = torch.load(name, weights_only=False, map_location="cpu", mmap=True)
        sizes.append(table["slot_mask"].sum(1).cpu())
    counts = [len(x) for x in sizes]
    slots = torch.cat(sizes)
    ord_mode = E("SC_P93_ORDER", "file")
    if ord_mode == "shuffle":
        seed = 930011 + 1000003 * int(E("SC_P93_ORDER_SEED", "0"))
        shuffled = torch.randperm(len(slots), generator=torch.Generator().manual_seed(seed))
        order = shuffled[torch.argsort(slots[shuffled], stable=True)]
    elif ord_mode == "file":
        order = torch.argsort(slots, stable=True)
    else:
        raise ValueError(f"fast_global_blocks supports SC_P93_ORDER in ('shuffle', 'file'), got {ord_mode!r}")

    chunk = int(E("SC_GN_CHUNK", "1024"))
    nsub = int(E("SC_GN_NSUB", "1"))
    watch = int(E("SC_GN_WATCH", "0"))
    gn_seed = int(E("SC_GN_SEED", "0"))
    pfrac = int(E("SC_GN_PFRAC", "1"))
    layout_mode = E("SC_GN_BLOCK_LAYOUT", "balanced")

    width = 2 * chunk
    owners, bs, bi = compute_owners(
        len(order), chunk, world, nsub, watch=watch, seed=gn_seed, pfrac=pfrac, mode=layout_mode
    )
    blocks = torch.arange(len(bs), dtype=torch.long)
    mine = blocks[owners == rank]
    local = order[owners[torch.arange(len(order)) // width] == rank]
    physical, perm = local.sort()
    permutation = perm.argsort()
    assert torch.equal(physical[permutation], local)
    mask = torch.zeros(len(order), dtype=torch.bool)
    mask[physical] = True
    sub_counts = {}
    for b in mine.tolist():
        s_ = bs[b]
        sub_counts[s_] = sub_counts.get(s_, 0) + 1
    print(
        f"BLOCK_LAYOUT rank={rank}/{world} mode={layout_mode} local_rows={len(local)} "
        f"local_blocks={len(mine)} per_subset_blocks={dict(sorted(sub_counts.items()))}",
        flush=True,
    )
    return mask.split(counts), permutation, mine.tolist(), len(order), layout_mode


def _replace_once(source: str, old: str, new: str) -> str:
    assert source.count(old) == 1, f"Expected 1 occurrence of {old!r}, found {source.count(old)}"
    return source.replace(old, new)


def global_fisher_signs(solver):
    """Exact single-GPU-equivalent Rademacher sign stream filtered to this rank's global blocks."""
    solver.blockmap()
    native = torch.Generator(device="cpu").manual_seed(9000 + 7919 * getattr(solver, "seed", 0))
    blocks = set(solver.W.global_blocks)
    nsub = solver.nsub
    for start in range(0, solver.W.global_rows, solver.chunk):
        block = start // (2 * solver.chunk)
        if nsub <= 1 or solver._global_subset[block] == 0:
            n = min(solver.chunk, solver.W.global_rows - start)
            values = torch.randint(0, 2, (n,), generator=native)
            if block in blocks:
                yield values


def install() -> None:
    """Install balanced multi-GPU block layout onto gn93.Pool93 and gn93.core.GN (idempotent).

    Active automatically whenever world > 1 and SC_GN_FAST_BLOCKS != '0'.
    """
    import gn93

    pool = gn93.Pool93
    core = gn93.core.GN
    if getattr(pool.__init__, "_a2_fast_blocks", False):
        return

    namespace = dict(vars(gn93), _a2_layout=layout)
    source = textwrap.dedent(inspect.getsource(pool.__init__))
    source = _replace_once(
        source,
        "parts = []",
        """_use_gb = (world > 1) and (E('SC_GN_FAST_BLOCKS', '1') != '0')
    if _use_gb:
        masks, _gb_perm, self.global_blocks, self.global_rows, self.block_layout_mode = _a2_layout(files, E, rank, world)
    parts = []""",
    )
    source = _replace_once(
        source,
        "mine = torch.arange(n) % world == rank",
        "mine = masks[len(parts)] if _use_gb else (torch.arange(n) % world == rank)",
    )
    source = _replace_once(
        source,
        "self.order_mode = ord_",
        """if _use_gb:
        self.order = _gb_perm.to(dev)
        _w2 = 2 * int(E('SC_GN_CHUNK', '1024'))
        assert self.order.numel() == self.n_rows and len(self.global_blocks) == (n + _w2 - 1) // _w2
    self.order_mode = ord_""",
    )
    exec(source, namespace)
    new_init = namespace["__init__"]
    new_init._a2_fast_blocks = True
    pool.__init__ = new_init

    native_map = getattr(core, "_native_blockmap_a2", core.blockmap)
    core._native_blockmap_a2 = native_map

    def blockmap(self):
        if self._bmap is None:
            if hasattr(self.W, "global_blocks"):
                global_view = SimpleNamespace(
                    _bmap=None,
                    W=SimpleNamespace(n_rows=self.W.global_rows),
                    chunk=self.chunk,
                    watch=self.watch,
                    seed=self.seed,
                    rank=0,
                    nsub=self.nsub,
                )
                subset, ordinal = native_map(global_view)
                self._bmap = tuple([v[b] for b in self.W.global_blocks] for v in (subset, ordinal))
                self._global_subset = subset
            else:
                return native_map(self)
        return self._bmap

    core.blockmap = blockmap
    core._global_fisher_signs = global_fisher_signs

    # Also patch stock fisher_diag so even when SC_GN_FAST_BACKWARD=0, global_blocks keeps exact 1-GPU Fisher parity
    if not getattr(core.fisher_diag, "_a2_gb_aware", False):
        fsource = textwrap.dedent(inspect.getsource(core.fisher_diag))
        fsource = _replace_once(
            fsource,
            "bs_ = self.blockmap()",
            "_gstream = _g_signs(self) if hasattr(self.W, 'global_blocks') else None\n    bs_ = self.blockmap()",
        )
        fsource = _replace_once(
            fsource,
            "torch.randint(0, 2, (len(idx),), generator=gen)",
            "(next(_gstream) if _gstream is not None else torch.randint(0, 2, (len(idx),), generator=gen))",
        )
        fn = dict(vars(gn93.core), _g_signs=global_fisher_signs)
        exec(fsource, fn)
        fn["fisher_diag"]._a2_gb_aware = True
        core.fisher_diag = fn["fisher_diag"]
