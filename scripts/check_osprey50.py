"""CPU design check for Osprey-50M. Run with python -m scripts.check_osprey50 --long.

One document, FP32, random Raptor weights. The implementation favors transparent
attention math over speed. See docs/model_concepts/osprey50_concept.md and
Du et al., Read Once, Loop Many (https://github.com/ZhixuDu/ROLM).
"""

import argparse
import math
from contextlib import nullcontext
from unittest.mock import patch

import torch
from torch.nn import functional as F

from models.mantis_raptor import MantisRaptorModelConfig, MantisRaptorTransformer
from models.mantis_turbo.model import exit_boundary
from shared.blocks import apply_partial_rope_single, build_rope_cache

LIMIT, LOCAL = 32768, 1024
HEADER, TAIL, CHUNKS = 128, 256, 128  # TAIL includes the current key.
REFRESH = {9: (1, 2, 4, 7), 12: (1, 3, 6, 10)}
MIN_ROUTE = 2048
BOS, EOS, PAD, REASON, DIRECT, OPEN, CLOSE, ANSWER = range(8)


def budget(length, cycles):
    """KiB of BF16 persistent KV and logical attention traffic per work token."""
    local = 5 * min(LOCAL, length)
    exact = local + cycles * length
    if length < MIN_ROUTE or cycles not in REFRESH:
        return local + length, exact, exact
    reads = REFRESH[cycles]
    builds = sum(c + 1 not in reads and c < cycles for c in reads)
    reuse = cycles - len(reads)
    width = math.ceil((length - HEADER - TAIL) / CHUNKS)
    # FP16 outputs + gradients, FP32 log masses, BF16 reference query.
    state = (8 * CHUNKS * (2 * 64 * 2 + 4) + 8 * 64 * 2) / 1024
    # Two query heads per KV head can pick different chunks.
    moved = local + len(reads) * length + reuse * (HEADER + TAIL + 2 * width)
    return local + length, exact, moved + (2 * builds + reuse) * state


class ChunkRead:
    """One position only. All query heads share a single partition of the middle."""

    def __init__(self, k, v):
        # Map Q heads to their KV group. The reference materializes grouped tiles.
        self.group = torch.arange(8) // 2
        self.k, self.v = k[0], v[0]
        n = self.k.size(1)
        if n <= HEADER + TAIL:
            raise ValueError("Use exact attention when the protected spans touch")
        self.near = torch.cat((torch.arange(HEADER), torch.arange(n - TAIL, n)))
        size = n - HEADER - TAIL
        width = math.ceil(size / CHUNKS)
        offsets = torch.arange(math.ceil(size / width) * width).view(-1, width)
        self.valid = offsets < size
        self.indices = HEADER + offsets.clamp_max(size - 1)
        self.anchor = None

    def _chunks(self, q, indices, valid):
        # indices: [Q heads, selected chunks, tokens per chunk]
        group = self.group[:, None, None]
        keys = self.k[group, indices]
        scores = torch.einsum("hd,hctd->hct", q, keys) / 8
        weights = scores.masked_fill(~valid, -torch.inf)
        p = weights.softmax(-1)
        out = torch.einsum("hct,hctd->hcd", p, self.v[group, indices])
        return weights.logsumexp(-1), out, p, keys

    def attend(self, q, refresh):
        """Fuse exact near scores and chunk log masses with a single softmax."""
        if refresh:
            mass, values, p, keys = self._chunks(q, self.indices[None], self.valid)
            grad = torch.einsum("hct,hctd->hcd", p, keys) / 8
            self.anchor = (q, mass, values, grad)
        else:
            q0, m0, v0, grad = self.anchor
            mass = m0 + torch.einsum("hd,hcd->hc", q - q0, grad)
            best = mass.argmax(-1, keepdim=True)
            m, v, _, _ = self._chunks(q, self.indices[best], self.valid[best])
            mass = mass.scatter(1, best, m)
            values = v0.scatter(1, best.unsqueeze(-1).expand_as(v), v)
        near = (self.group[:, None], self.near)
        scores = torch.einsum("hd,htd->ht", q, self.k[near]) / 8
        weights = torch.cat((scores, mass), -1).softmax(-1)
        return torch.einsum("ht,htd->hd", weights, torch.cat((self.v[near], values), 1))


class LocalCache:
    """Chronological tails, equivalent to gathering a ring before overwriting it."""

    def __init__(self, window):
        self.window = window
        self.tails = {}
        self.length = 0
        self.memory = None

    def update(self, bank, k, v, start):
        assert start == self.length
        if bank in self.tails:
            prev_k, prev_v = self.tails[bank]
            k = torch.cat((prev_k, k), 2)
            v = torch.cat((prev_v, v), 2)
        self.tails[bank] = (
            k[:, :, -self.window :].clone(),
            v[:, :, -self.window :].clone(),
        )
        return k, v


class Osprey:
    """Isolated reference using native Raptor layers. No registry or checkpoint changes."""

    def __init__(self):
        cfg = MantisRaptorModelConfig(max_seq_len=LIMIT, default_eval_cycles=12)
        self.net = MantisRaptorTransformer(cfg).eval()
        self.global_rope = build_rope_cache(
            LIMIT, cfg.rotary_dim, 1e6, torch.device("cpu")
        )

    def encode(self, ids, cache):
        """Return new local states and append their global K/V to the cache."""
        m = self.net.base
        start, end = cache.length, cache.length + ids.numel()
        if ids.ndim != 1 or not start < end <= LIMIT:
            raise ValueError("Expected a nonempty single-document chunk within 32K")
        positions = torch.arange(start, end)
        keys = torch.arange(max(0, start - cache.window), end)
        offset = positions[:, None] - keys
        mask = ((offset >= 0) & (offset < cache.window))[None, None]
        local = (m.rope_cos[:, :, start:end], m.rope_sin[:, :, start:end])
        h = m.tok_emb(ids[None])
        prelude = None
        for bank, layer in enumerate((m.prelude, *m.sync_core)):
            if bank > 1:
                h, _ = m.sync_anchor(h, prelude)
            h = layer(
                h,
                *local,
                rmsnorm_backend="torch",
                swiglu_backend="torch",
                dense_mask=mask,
                cache=cache,
                bank_idx=bank,
                start_pos=start,
            )
            if bank == 0:
                prelude = h
        angles = [tab[:, :, start:end] for tab in self.global_rope]
        kv = m.latch(h, *angles, rmsnorm_backend="torch")
        if cache.memory is not None:
            kv = tuple(
                torch.cat((a, b), 2) for a, b in zip(cache.memory, kv, strict=True)
            )
        cache.memory, cache.length = kv, end
        return h

    def predict(self, h, cache, rows, cycles=12, work=False):
        """rows indexes the current input chunk. Only the last live row can use ROLM."""
        m = self.net.base
        core = m.burrow_core
        k, v = cache.memory
        pos = cache.length - h.size(1) + rows
        x = h[:, rows]
        cos, sin = (tab[:, :, pos] for tab in self.global_rope)
        visible = (torch.arange(cache.length) <= pos[:, None])[None, None]
        use = work and cycles in REFRESH and cache.length >= MIN_ROUTE
        if use:
            if torch.is_grad_enabled() or pos.tolist() != [cache.length - 1]:
                raise ValueError("Routing requires inference at the last position")
            reader = ChunkRead(k, v)

        def routed(u, keys, values, cos, sin, **kwargs):
            q = core.wq(core.attn_norm(u)).view(1, 1, 8, 64).transpose(1, 2)
            q = apply_partial_rope_single(core.q_norm(q), cos, sin, 32)
            out = reader.attend(q[0, :, 0], cycle in REFRESH[cycles])
            return core.wo(out.reshape(1, 1, 512))

        lanes = x.unsqueeze(-2) + core.p_lane
        # Substitute only this instance's read. All lane, expert and exit math stays native.
        with patch.object(core, "_cross_attn", routed) if use else nullcontext():
            for cycle in range(1, cycles + 1):
                lanes, _, _ = core.step_mhc(
                    lanes,
                    x,
                    k,
                    v,
                    cos,
                    sin,
                    rmsnorm_backend="torch",
                    swiglu_backend="torch",
                    dense_mask=visible,
                )
                lanes, _, _ = self.net.compare(lanes)
        x = exit_boundary(
            self.net._pool_lanes(lanes), x, normalize=True, alpha=0.1, eps=1e-6
        )
        coda = m.coda
        z = coda.coda_norm(x)
        out = x + coda.w_down(F.silu(coda.w_gate(z)) * coda.w_up(z))
        return F.linear(m.final_norm(out), m.tok_emb.weight)


@torch.no_grad()
def check_attention():
    # A fresh anchor must reproduce SDPA. One-token chunks are exact even if q changes.
    largest = 0.0
    for n in (385, 512, 513, 2049, LIMIT):
        k, v = torch.randn(2, 1, 4, n, 64).unbind()
        state = ChunkRead(k, v)
        q, changed = torch.randn(2, 8, 64).unbind()
        expected = F.scaled_dot_product_attention(
            q[None, :, None], k, v, enable_gqa=True
        )[0, :, 0]
        actual = state.attend(q, True)
        largest = max(largest, (expected - actual).abs().max().item())
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        second = state.attend(changed, False)
        assert second.isfinite().all()
        if n <= HEADER + TAIL + CHUNKS:
            exact = F.scaled_dot_product_attention(
                changed[None, :, None], k, v, enable_gqa=True
            )
            torch.testing.assert_close(second, exact[0, :, 0], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(
            state.attend(q, False), expected, rtol=1e-5, atol=1e-5
        )
    print(f"Max refresh error vs SDPA {largest:.3g}")


def check_selection(model):
    """Compare teacher forcing with and without compacting supervised query positions."""
    cache = LocalCache(4)
    ids = torch.tensor(
        [BOS, 100, 101, 102, 103, 104, REASON, OPEN, 201, 202, CLOSE, ANSWER, 301, EOS]
    )
    h = model.encode(ids[:-1], cache)
    rows = torch.arange(6, 13)  # Last prompt token through the token predicting EOS.
    full = model.predict(h, cache, torch.arange(h.size(1)), cycles=2)[:, rows]
    compact = model.predict(h, cache, rows, cycles=2)
    torch.testing.assert_close(full, compact, atol=1e-5, rtol=1e-5)

    def loss(logits):
        ce = F.cross_entropy(logits[0], ids[rows + 1], reduction="none")
        return (ce[:4].mean() + ce[4:].mean()) / 2

    m = model.net.base
    sample = (
        m.prelude.wq.weight,
        m.latch.wv.weight,
        m.burrow_core.wq.weight,
        model.net.compare.qk.weight,
    )
    grad = torch.autograd.grad(loss(full), sample, retain_graph=True)
    compact_grad = torch.autograd.grad(loss(compact), sample)
    for a, b in zip(grad, compact_grad, strict=True):
        assert a.abs().max() > 0
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
    # Multiple local window wraps, irregular prefill and one-token decode.
    with torch.no_grad():
        incremental = LocalCache(4)
        for chunk in ids[:-1].split([3, 5, 4, 1]):
            last = model.encode(chunk, incremental)
        for a, b in zip(cache.memory, incremental.memory, strict=True):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
        logits = model.predict(
            last, incremental, torch.tensor([0]), cycles=2, work=True
        )
        torch.testing.assert_close(logits, compact[:, -1:], atol=1e-5, rtol=1e-5)
        # The prediction at index 6 cannot use any of the teacher-forced suffix.
        other = LocalCache(4)
        stop = model.encode(ids[:7], other)
        earlier = model.predict(stop, other, torch.tensor([6]), cycles=2)
        torch.testing.assert_close(earlier, compact[:, :1], atol=1e-5, rtol=1e-5)
    print("Selected logits, four gradient tensors, causality and chunked prefix agree")


@torch.inference_mode()
def check_decode(model, length, work_tokens, answer_tokens):
    """Teacher-force a full row. Probe the phase boundaries, not every logit."""
    cache = LocalCache(LOCAL)
    prompt = length - work_tokens - answer_tokens - 4
    row = torch.tensor([0])

    def feed(count, bos=False):
        tokens = torch.randint(8, 8192, (count,))
        if bos:
            tokens[0] = BOS
        for part in tokens.split(512):
            model.encode(part, cache)

    def probe(token, work=False):
        h = model.encode(torch.tensor([token]), cache)
        baseline = model.predict(h, cache, row)
        assert baseline.isfinite().all()
        if work:
            routed = model.predict(h, cache, row, work=True)
            assert routed.isfinite().all()
            assert torch.equal(routed, baseline) == (cache.length < MIN_ROUTE)
            torch.testing.assert_close(model.predict(h, cache, row, work=True), routed)

    feed(prompt - 1, bos=True)
    probe(REASON)
    probe(OPEN, work=True)
    feed(work_tokens - 1)
    probe(201, work=True)
    probe(CLOSE)
    probe(ANSWER)
    feed(answer_tokens)
    model.encode(torch.tensor([EOS]), cache)
    assert cache.length == length and cache.memory[0].size(2) == length
    assert all(k.size(2) == LOCAL for k, _ in cache.tails.values())
    print(
        f"{length:,} positions, including {work_tokens:,} work tokens. C12 boundary checks passed"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--long",
        action="store_true",
        help="Also stream a complete 32K synthetic prefix",
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(1729)
    model = Osprey()
    params = sum(p.numel() for p in model.net.parameters())
    assert params == model.net.cfg.expected_param_count() == 50_068_592
    print(f"Parameters {params:,}")
    for n in (2048, 8192, 16384, LIMIT):
        kv, exact, rolm = budget(n, 12)
        print(
            f"T={n} BF16 KV {kv / 1024:.2f} MiB, estimated traffic {exact / 1024:.2f} -> {rolm / 1024:.2f} MiB"
        )
    check_attention()
    check_selection(model)
    check_decode(model, 2060, 16, 4)
    if args.long:
        check_decode(model, LIMIT, 4096, 512)


if __name__ == "__main__":
    main()
