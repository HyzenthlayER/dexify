"""Exact nearest-surface-point search in Triton with torch.compile custom operators."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

BLOCK_K, BLOCK_N, NUM_WARPS = 16, 1024, 4
TILE, TILE_LEVELS = 1024, 2


@triton.jit
def _nn_kernel(
    x_ptr,
    slot_ptr,
    pool_ptr,
    d_out,
    i_out,
    K,
    N,
    mask_ptr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_MASK: tl.constexpr,
):
    b = tl.program_id(0)
    ks = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    km = ks < K
    xb = x_ptr + b * K * 3
    qx = tl.load(xb + ks * 3 + 0, mask=km, other=0.0)
    qy = tl.load(xb + ks * 3 + 1, mask=km, other=0.0)
    qz = tl.load(xb + ks * 3 + 2, mask=km, other=0.0)
    pb = pool_ptr + tl.load(slot_ptr + b).to(tl.int64) * 3 * N
    best = tl.full((BLOCK_K,), float("inf"), tl.float32)
    bidx = tl.zeros((BLOCK_K,), tl.int32)
    for n0 in range(0, N, BLOCK_N):
        ns = n0 + tl.arange(0, BLOCK_N)
        nm = ns < N
        px = tl.load(pb + ns, mask=nm, other=1e6).to(tl.float32)
        py = tl.load(pb + N + ns, mask=nm, other=1e6).to(tl.float32)
        pz = tl.load(pb + 2 * N + ns, mask=nm, other=1e6).to(tl.float32)
        dx = qx[:, None] - px[None, :]
        dy = qy[:, None] - py[None, :]
        dz = qz[:, None] - pz[None, :]
        d2 = dx * dx + dy * dy + dz * dz
        if HAS_MASK:
            vis = tl.load(mask_ptr + b.to(tl.int64) * N + ns, mask=nm, other=0)
            d2 = tl.where(vis[None, :] != 0, d2, float("inf"))
        m, a = tl.min(d2, axis=1, return_indices=True)
        a = a.to(tl.int32) + n0
        upd = m < best
        best = tl.where(upd, m, best)
        bidx = tl.where(upd, a, bidx)
    tl.store(d_out + b * K + ks, best, mask=km)
    tl.store(i_out + b * K + ks, bidx, mask=km)


def nearest_points(
    x: torch.Tensor,
    slot: torch.Tensor,
    pool_soa: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, K, _ = x.shape
    N = pool_soa.shape[-1]
    d = torch.empty(B, K, device=x.device, dtype=torch.float32)
    i = torch.empty(B, K, device=x.device, dtype=torch.int32)
    if B and K:
        mk = mask.to(torch.uint8).contiguous() if mask is not None else d
        _nn_kernel[(B, triton.cdiv(K, BLOCK_K))](
            x.float().contiguous(),
            slot.to(torch.int32).contiguous(),
            pool_soa,
            d,
            i,
            K,
            N,
            mk,
            BLOCK_K=BLOCK_K,
            BLOCK_N=BLOCK_N,
            HAS_MASK=mask is not None,
            num_warps=NUM_WARPS,
        )
    return d.clamp_min(0.0).sqrt(), i.long()


@torch.library.custom_op("dexify::nn_search", mutates_args=())
def nn_search(
    x: torch.Tensor,
    slot: torch.Tensor,
    pool_soa: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return nearest_points(x, slot, pool_soa, mask)


@nn_search.register_fake
def _(x, slot, pool_soa, mask=None):
    B, K = x.shape[0], x.shape[1]
    return x.new_empty(B, K, dtype=torch.float32), x.new_empty(B, K, dtype=torch.int64)


def tile_pool(pool_soa: torch.Tensor, levels: int = TILE_LEVELS):
    S, _, N = pool_soa.shape
    assert N % (1 << levels) == 0, (N, levels)
    p = pool_soa.float().transpose(1, 2)
    idx = torch.arange(N, device=p.device).expand(S, N).clone()
    for lv in range(levels):
        g = 1 << lv
        pg = p.view(S, g, N // g, 3)
        ext = pg.amax(2) - pg.amin(2)
        ax = ext.argmax(-1)
        key = pg.gather(3, ax[:, :, None, None].expand(S, g, N // g, 1)).squeeze(-1)
        o = key.argsort(-1)
        p = pg.gather(2, o.unsqueeze(-1).expand(-1, -1, -1, 3)).view(S, N, 3)
        idx = idx.view(S, g, N // g).gather(2, o).view(S, N)
    T = 1 << levels
    tile = N // T
    pt = p.view(S, T, tile, 3)
    cen = (pt.amax(2) + pt.amin(2)) / 2
    rad = (pt - cen.unsqueeze(2)).norm(dim=-1).amax(-1)
    sorted_soa = p.transpose(1, 2).to(pool_soa.dtype).contiguous()
    pr = sorted_soa.float().transpose(1, 2).reshape(S, T, tile, 3)
    rad = torch.maximum(rad, (pr - cen.unsqueeze(2)).norm(dim=-1).amax(-1)) * (1 + 1e-4) + 1e-6
    return sorted_soa, idx.to(torch.int32).contiguous(), torch.cat((cen, rad.unsqueeze(-1)), -1).contiguous()


@triton.jit
def _nn_cull_kernel(
    x_ptr,
    slot_ptr,
    pool_ptr,
    perm_ptr,
    sph_ptr,
    d_out,
    i_out,
    K,
    N,
    T,
    mask_ptr,
    BLOCK_K: tl.constexpr,
    TILE_N: tl.constexpr,
    T_P2: tl.constexpr,
    HAS_MASK: tl.constexpr,
):
    b = tl.program_id(0)
    ks = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    km = ks < K
    xb = x_ptr + b * K * 3
    qx = tl.load(xb + ks * 3 + 0, mask=km, other=0.0)
    qy = tl.load(xb + ks * 3 + 1, mask=km, other=0.0)
    qz = tl.load(xb + ks * 3 + 2, mask=km, other=0.0)
    s = tl.load(slot_ptr + b).to(tl.int64)
    pb = pool_ptr + s * 3 * N
    sb = sph_ptr + s * T * 4
    ts = tl.arange(0, T_P2)
    tm = ts < T
    cx = tl.load(sb + ts * 4 + 0, mask=tm, other=1e6)
    cy = tl.load(sb + ts * 4 + 1, mask=tm, other=1e6)
    cz = tl.load(sb + ts * 4 + 2, mask=tm, other=1e6)
    cr = tl.load(sb + ts * 4 + 3, mask=tm, other=0.0)
    ex = qx[:, None] - cx[None, :]
    ey = qy[:, None] - cy[None, :]
    ez = qz[:, None] - cz[None, :]
    lb = tl.maximum(tl.sqrt(ex * ex + ey * ey + ez * ez) - cr[None, :], 0.0)
    lb2 = tl.where(km[:, None], lb * lb, float("inf"))
    tbest = tl.min(tl.where(km[:, None], lb2, float("inf")), axis=0)
    t0 = tl.argmin(tl.where(tm, tbest, float("inf")), axis=0)
    best = tl.full((BLOCK_K,), float("inf"), tl.float32)
    bidx = tl.zeros((BLOCK_K,), tl.int32)
    for it in range(0, T):
        t = tl.where(it == 0, t0, tl.where(it <= t0, it - 1, it))
        lbt = tl.sum(tl.where(ts[None, :] == t, lb2, 0.0), axis=1)
        if tl.min(tl.where(km, lbt - best, float("inf")), axis=0) < 0:
            ns = t * TILE_N + tl.arange(0, TILE_N)
            px = tl.load(pb + ns).to(tl.float32)
            py = tl.load(pb + N + ns).to(tl.float32)
            pz = tl.load(pb + 2 * N + ns).to(tl.float32)
            dx = qx[:, None] - px[None, :]
            dy = qy[:, None] - py[None, :]
            dz = qz[:, None] - pz[None, :]
            d2 = dx * dx + dy * dy + dz * dz
            if HAS_MASK:
                vis = tl.load(mask_ptr + b.to(tl.int64) * N + ns)
                d2 = tl.where(vis[None, :] != 0, d2, float("inf"))
            m, a = tl.min(d2, axis=1, return_indices=True)
            a = a.to(tl.int32) + t * TILE_N
            upd = m < best
            best = tl.where(upd, m, best)
            bidx = tl.where(upd, a, bidx)
    orig = tl.load(perm_ptr + s * N + bidx, mask=km, other=0)
    tl.store(d_out + b * K + ks, best, mask=km)
    tl.store(i_out + b * K + ks, orig, mask=km)


def nearest_points_cull(x: torch.Tensor, slot: torch.Tensor, tiles, mask: torch.Tensor | None = None):
    sorted_soa, perm, sph = tiles
    B, K, _ = x.shape
    _, _, N = sorted_soa.shape
    T = sph.shape[1]
    d = torch.empty(B, K, device=x.device, dtype=torch.float32)
    i = torch.empty(B, K, device=x.device, dtype=torch.int32)
    if B and K:
        mk = mask.gather(1, perm[slot.long()].long()).to(torch.uint8).contiguous() if mask is not None else d
        _nn_cull_kernel[(B, triton.cdiv(K, BLOCK_K))](
            x.float().contiguous(),
            slot.to(torch.int32).contiguous(),
            sorted_soa,
            perm,
            sph,
            d,
            i,
            K,
            N,
            T,
            mk,
            BLOCK_K=BLOCK_K,
            TILE_N=N // T,
            T_P2=triton.next_power_of_2(T),
            HAS_MASK=mask is not None,
            num_warps=NUM_WARPS,
        )
    return d.clamp_min(0.0).sqrt(), i.long()


@torch.library.custom_op("dexify::nn_search_cull", mutates_args=())
def nn_search_cull(
    x: torch.Tensor,
    slot: torch.Tensor,
    sorted_soa: torch.Tensor,
    perm: torch.Tensor,
    sph: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return nearest_points_cull(x, slot, (sorted_soa, perm, sph), mask)


@nn_search_cull.register_fake
def _(x, slot, sorted_soa, perm, sph, mask=None):
    B, K = x.shape[0], x.shape[1]
    return x.new_empty(B, K, dtype=torch.float32), x.new_empty(B, K, dtype=torch.int64)
