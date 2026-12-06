"""Test 93: G4 draws at GIVEN incoming energies (fixed s: the cohort row's own), for energy-stratified solver pools and in-window
evaluation cohorts (superintendent, 22 Nov). Same as open_remnant91.integration.OpenRemnant91.sample except that C does not draw s
(free_s=False); K, the checks and the scored rows are unchanged. The scored rows' C likelihood still contains C's s term, so log p
is the joint density and density ratios between weight vectors keep the energy-spectrum change."""
import torch


@torch.no_grad()
def sample_fixed(ctx, rows, seed):
    import topo76
    from nutmeg._runtime._brc.full_event_cm_brc_stage_a import brc_kmag
    from nutmeg._runtime._brc.full_event_cm_invariants_first import scalar_context
    from night_draws.exact_topology import _row_context
    from open_remnant91.integration import subset, tensor_rows
    c = ctx.c
    rows = tensor_rows(rows, ctx.device)
    gen = torch.Generator(device=ctx.device).manual_seed(seed)

    def rebuilt(s):
        return topo76.rows_with_s(rows, s.to(rows['W'].device), brc_kmag, scalar_context)

    def prepare(s):
        return {k: v.to(c.cls.weight.device) for k, v in topo76.init_features(rebuilt(s)).items()}

    token = _row_context.set((c, prepare))
    try:
        top = c.sample(topo76.init_features(rows), gen, free_s=False)
    finally:
        _row_context.reset(token)
    native = rebuilt(top['s']) if 's' in top else rows
    live = (~top['dead']).nonzero().flatten()
    draw = None
    if len(live):
        before = subset(native, live, len(top['dead']))
        created = subset(top, live, len(top['dead']))
        draw = ctx.draw_k(ctx.row_builder(before, created), seed + 1)
    return dict(c=top, source_indices=live, k=draw)
