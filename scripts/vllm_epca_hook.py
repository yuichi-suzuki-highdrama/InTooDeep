"""InTooDeep EPCA v2.1 / v3.1 / v3.2 / v3.3 / v4.0 reference adapter and optional training-state capture.

Use attach(model, weights, egm, lut) on a PyTorch causal LM with a linear
output projection. Call adapter.feed(input_ids) before each forward. Use
decode=True for incremental tokens and adapter.reset() for a new request.
One adapter handles one unpadded sequence at a time. See README.md for
prefix snapshots, the eager vLLM worker integration and the file formats.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
import struct
import sys
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


DAILY = 1.0
RECALL_BOOST = 3.333333
TAU_MARGIN = 2.40
DELTA_MARGIN = 1.00
HEADS, WIDTH, J, K = 8, 64, 512, 256
EPS = 1e-5


def _check(condition, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _tag(data: bytes) -> int:
    tag = 14695981039346656037
    for byte in data:
        tag = ((tag ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return tag


def _weights(path: Path, device: torch.device):
    with path.open("rb") as file:
        header = file.read(4096)
        _check(len(header) == 4096 and header[:8] in (b"EPCAW001", b"EPCAW031", b"EPCAW032", b"EPCAW033", b"EPCAW040"), "bad .epca header")
        (version, size, count, hidden, vocab, e, heads, width, value_width,
         buckets, nonlocal_heads, special, target_base, donor_base, shards,
         flags, tau, ramp, alpha, folded, eps, tap, lut_tag, table_tag) = struct.unpack_from(
            "<16I5fI2Q", header, 8
        )
        prospective = header[:8] == b"EPCAW040"
        selective = prospective or header[:8] == b"EPCAW033"
        v32 = selective or header[:8] == b"EPCAW032"
        threshold, power = struct.unpack_from("<fI", header, 2048) if selective else (0., 0)
        _check(0 <= threshold <= 1 and power <= 2, "invalid selective gate settings")
        multi = v32 or header[:8] == b"EPCAW031"
        cap = opening = closing = 0
        layers = (tap,)
        if multi:
            second, third, cap, opening, closing = struct.unpack_from("<HHfII", header, 112)
            layers = (tap, second, third)
            _check(version == (40 if prospective else 33 if selective else 32 if v32 else 31) and size == 4096 and flags == 1
                   and count in ((52, 53) if prospective else (39, 40) if selective else (33, 34) if v32 else (19, 28))
                   and tap < second < third and 0 <= cap <= 1 and
                   (not cap or ((v32 or count == 28) and opening != closing and max(opening, closing) < vocab)),
                   "invalid multi-tap manifest")
        else:
            _check((version, size, count) == (1, 4096, 17), "unsupported .epca version")
        _check((heads, width, buckets, nonlocal_heads) == (8, 64, 8, 4)
               and (value_width == 256 or (selective and value_width == 512)),
               "unsupported attention geometry")
        _check(0 < hidden <= 65536 and 1 < vocab <= 2**24 and 0 < special <= vocab
               and 0 < target_base <= vocab and 0 < donor_base <= 2**24
               and 0 < e <= 24 * 4096 and e % 768 == 0
               and shards in (1, 2, 4, 8) and flags in (0, 1), "invalid dimensions")
        _check(folded == np.float32(0.15) and eps == np.float32(EPS)
               and all(math.isfinite(v) for v in (tau, ramp, alpha))
               and tau > 0 and ramp > 0 and alpha >= 0, "invalid scales")
        shapes = [
            ("F0", K, e), ("W_K0", J, e), ("F1", K, e), ("W_K1", J, e),
            ("U_K", J, hidden), ("b_K", 1, J), ("W_Q", J, hidden),
            ("gamma_Q", 1, J), ("gamma_K", 1, J), ("dist_bias", 8, 8),
            ("sink_key", 8, 64), ("sink_bias", 1, 8), ("W_V1", value_width, J),
            ("W_V2", J, value_width), ("W_g", 8, hidden), ("b_g", 1, 8),
            ("W_out", hidden, J),
        ]
        aliases = {}
        if multi:
            aliases = {"U_K": "U_K_tap_0", "dist_bias": "pos_bias_P"}
            for name in ("W_Q", "gamma_Q", "W_g", "b_g", "sink_key", "sink_bias"):
                aliases[name] = name + "_P"
            shapes = [(aliases.get(name, name), r, c) for name, r, c in shapes]
            shapes.extend([("U_K_tap_1", J, hidden), ("U_K_tap_2", J, hidden)])
            if v32 or count == 28:
                shapes.extend([("W_Q_R", J, hidden), ("gamma_Q_R", 1, J), ("W_g_R", 8, hidden),
                               ("b_g_R", 1, 8), ("pos_bias_R", 8, 8), ("sink_key_R", 8, 64),
                               ("sink_bias_R", 1, 8), ("W_rho", 8, hidden), ("b_rho", 1, 8)])
        if v32:
            shapes.extend([("gamma_K_L", 1, J), ("W_V_L", J, J), ("gamma_V_L", 1, J),
                           ("b_L", 1, HEADS), ("lambda_L_logit", 1, 1)])
            if count in (34, 40, 53):
                shapes.append(("order_gate_L", 1, 6))
        if selective:
            shapes.extend([("b_demand", 1, 1), ("W_demand", 16, hidden), ("b_demand_hidden", 1, 16),
                           ("w_demand", 1, 19), ("w_coherence", 1, 12), ("b_coherence", 1, 1)])
        b1_count = len(shapes)
        if prospective:
            shapes.extend([("W_ret", 128, 4*hidden), ("W_Q_0", J, hidden), ("gamma_Q_0", 1, J),
                           ("W_g_0", 8, hidden), ("b_g_0", 1, 8), ("sink_key_0", 8, 64),
                           ("sink_bias_0", 1, 8), ("W_rho_0", 8, hidden), ("b_rho_0", 1, 8),
                           ("U_K_0_down", 16, 3*hidden), ("U_K_0_up", J, 16),
                           ("gamma_K_0", 1, J), ("b_K_0", 1, J)])
        offset = 4096
        for i, (name, r, c) in enumerate(shapes):
            spec = struct.unpack_from("<24sIIQQ", header, 128 + 48*i if i < b1_count else 2112 + 48*(i-b1_count))
            _check(spec == (name.encode().ljust(24, b"\0"), r, c, offset, 4 * r * c),
                   f"invalid .epca descriptor {name}")
            offset += 4 * r * c
        _check(os.fstat(file.fileno()).st_size == offset, "invalid .epca payload length")
        weights = {}
        for name, r, c in shapes:
            values = np.fromfile(file, dtype="<f4", count=r * c).reshape(r, c)
            _check(np.isfinite(values).all(), f"nonfinite {name}")
            weights[name] = torch.from_numpy(values).to(device)
        for old, new in aliases.items():
            weights[old] = weights[new]
    meta = dict(multi=multi, layers=layers, rho_cap=cap, think_open=opening, think_close=closing,
                hidden=hidden, vocab=vocab, site_dim=e, special=special, tap=tap,
                donor_base=donor_base, target_base=target_base, lut_tag=lut_tag,
                table_tag=table_tag, alpha=alpha, tau=tau, ramp=ramp, prompt_bank=bool(flags))
    meta.update(version=version, order_gate=count in (34, 40, 53),
                format="epca-ecphoric-v32-f32-le-row-major" if v32 else header[:8].decode())
    if selective:
        meta.update(format="epca-selective-v33-f32-le-row-major", d_v=value_width,
                    fact_gate_threshold=threshold, fact_gate_power=power)
    if prospective:
        k, rho, threshold, n, rank, digest = struct.unpack_from("<IffII32s", header, 2056)
        _check(k in (8, 16, 32) and 0 <= rho <= .25 and math.isfinite(threshold)
               and 0 < n <= 32768 and rank == 128, "invalid prospective manifest")
        cues = path.with_name("cues.bin")
        _check(cues.stat().st_size == 16 + 528*n, "bad cues.bin length")
        raw = cues.read_bytes()
        _check(raw[:16] == struct.pack("<8sII", b"EPCART40", n, rank)
               and hashlib.sha256(raw).digest() == digest, "bad cues.bin header or SHA-256")
        grams = np.frombuffer(raw, "<u4", 4*n, 16).reshape(n, 4)
        embeddings = np.frombuffer(raw, "<f4", n*rank, 16+16*n).reshape(n, rank)
        _check((grams < donor_base).all() and len(np.unique(grams, axis=0)) == n
               and np.isfinite(embeddings).all(), "invalid cue data")
        weights["cue_grams"] = grams.astype(np.uint64)
        weights["E_cue"] = torch.from_numpy(embeddings.copy()).to(device)
        meta.update(format="epca-prospective-v40-f32-le-row-major", prospective_k=k, rho_0_cap=rho,
                    tau_cue=threshold, cue_count=n, retriever_rank=rank, cues_sha256=digest.hex())
    return meta, weights


def _prime(n: int) -> bool:
    return n >= 2 and all(n % i for i in range(2, math.isqrt(n) + 1))


class _Tables:
    """Keep the full donor file mapped on CPU. Gather only the selected rows."""

    def __init__(self, path: Path, lut_path: Path, meta: dict):
        with path.open("rb") as file:
            header = file.read(4096)
        _check(len(header) == 4096 and header[:8] == b"EPCAEGM1"
               and _tag(header) == meta["table_tag"], "incompatible .egm header")
        version, size, sites, heads, width, group, base, pad, l0, l1 = struct.unpack_from(
            "<10I", header, 8
        )
        _check((version, size, sites, heads, group, base) ==
               (1, 4096, 2, 24, 32, meta["donor_base"]) and width * 24 == meta["site_dim"]
               and pad < base and l0 != l1, "invalid donor layout")
        self.pad = pad
        self.width = width
        self.mult = np.frombuffer(header, dtype="<u8", count=8, offset=48).reshape(2, 4)
        self.primes = np.frombuffer(header, dtype="<u4", count=48, offset=112).astype(np.uint64)
        _check(np.all(self.primes[1:] > self.primes[:-1]) and
               all(_prime(int(p)) for p in self.primes) and np.all(self.mult % 2 == 1),
               "invalid prime heads or multipliers")
        self.primes = self.primes.reshape(2, 24)
        self.first = np.cumsum(self.primes, axis=1) - self.primes
        offsets = struct.unpack_from("<4Q", header, 304)
        self.planes = []
        end = 4096
        for i in range(4):
            rows = int(self.primes[i % 2].sum())
            cols = width if i < 2 else width // 32
            _check(offsets[i] == end and end + rows * cols <= path.stat().st_size,
                   "invalid table offsets")
            self.planes.append(np.memmap(path, dtype=np.uint8, mode="r",
                                         offset=end, shape=(rows, cols)))
            end += rows * cols
        _check(path.stat().st_size == end, "trailing .egm bytes")
        _check(0 < lut_path.stat().st_size <= 16 * meta["vocab"], "invalid LUT length")
        raw = lut_path.read_bytes()
        _check(len(raw) % 16 == 0 and _tag(raw) == meta["lut_tag"], "incompatible LUT")
        lut = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 16)
        self.count = lut[:, 0]
        _check(np.all(((self.count == 0) & (lut[:, 1] == 2)) |
                      ((self.count >= 1) & (self.count <= 4) & (lut[:, 1] == 1))),
               "invalid LUT flags")
        lanes = lut[:, 4:].astype(np.uint32).reshape(-1, 4, 3)
        self.ids = lanes[:, :, 0] | (lanes[:, :, 1] << 8) | (lanes[:, :, 2] << 16)
        _check(np.all(self.ids < base), "canonical ID outside donor vocabulary")
        bits = np.arange(256)
        exp = (bits >> 3) & 15
        mant = (bits & 7) + np.where(exp, 8, 0)
        self.fp8 = np.ldexp(np.where(bits & 128, -mant, mant).astype(np.float32),
                            np.maximum(1, exp) - 10)

    def suffixes(self, tokens: list[int], previous: tuple[int, ...], parents=None):
        suffix = previous
        result = np.empty((len(tokens), 4), dtype=np.uint64)
        keep = np.zeros(len(tokens), dtype=bool)
        for i, token in enumerate(tokens):
            if parents is not None:
                p = parents[i]
                suffix = previous if p == -1 else tuple(result[p])
            n = int(self.count[token]) if 0 <= token < len(self.count) else 0
            if n:
                suffix = (tuple(self.ids[token, :n][::-1]) + suffix)[:4]
                keep[i] = True
            else:
                suffix = (self.pad,) * 4
            result[i] = suffix
        return result, keep, suffix

    def gather(self, site: int, suffix: np.ndarray, keep: np.ndarray, shuffle: bool):
        # All hash arithmetic is unsigned. The column order is 2x8, 3x8, 4x8.
        partial = np.bitwise_xor.accumulate(suffix * self.mult[site], axis=1)
        hashes = np.repeat(partial[:, 1:], 8, axis=1)
        sizes = self.primes[site]
        rows = hashes % sizes
        if shuffle:
            order = np.repeat(np.arange(1, 4, dtype=np.uint64), 8)
            rows = (rows + 1 + (0x9E3779B9 * order) % (sizes - 1)) % sizes
        rows = (rows + self.first[site])[keep].astype(np.int64)
        raw = self.planes[site][rows]
        scales = self.planes[site + 2][rows]
        _check(not np.any((raw & 127) == 127) and not np.any(scales == 255),
               "nonfinite table row")
        values = np.zeros((len(keep), 24, self.width), dtype=np.float32)
        expanded = np.repeat(scales.astype(np.int16) - 127, 32, axis=2)
        values[keep] = np.ldexp(self.fp8[raw], expanded)
        _check(np.isfinite(values).all(), "overflow in table row")
        return torch.from_numpy(values.reshape(len(keep), -1))


def _tokens(ids: Tensor | Iterable[int]) -> list[int]:
    if isinstance(ids, Tensor):
        _check(ids.ndim == 1 or (ids.ndim == 2 and ids.shape[0] == 1), "expected one unpadded request")
        ids = ids.reshape(-1).tolist()
    result = list(ids)
    _check(result and all(isinstance(x, (int, np.integer)) for x in result), "expected integral token IDs")
    return result


def _tap(entry: Tensor, count: int, hidden: int) -> Tensor:
    _check(isinstance(entry, Tensor) and entry.ndim >= 2 and
           entry.shape[-1] in (hidden, 4 * hidden), "unsupported layer input")
    x = entry.detach()
    if x.numel() == count * hidden:
        return x.reshape(count, hidden).float().clone()
    _check(x.numel() == count * 4 * hidden, "expected one or four streams per token")
    return x.reshape(count, 4, hidden).float().mean(dim=1)


def _layer(model: nn.Module, index: int) -> nn.Module:
    for path in ("model.layers", "layers", "transformer.h", "language_model.model.layers",
                 "model.language_model.layers"):
        try:
            layers = model.get_submodule(path)
        except AttributeError:
            continue
        if 0 <= index < len(layers):
            return layers[index]
    raise ValueError(f"cannot locate layer {index}, supply tap_module explicitly")


def _rms(x: Tensor, gamma: Tensor) -> Tensor:
    x = x.reshape(-1, HEADS, WIDTH)
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS) * gamma.view(HEADS, WIDTH)


@dataclass(frozen=True)
class Prefix:
    owner: object
    namespace: str
    ids: tuple[int, ...]
    keys: Tensor
    values: Tensor
    live: Tensor
    taps: Tensor | None = None


class ThinkSelector:
    """Keep the latest 24 entries and favor longer canonical suffixes elsewhere."""

    def __init__(self, pad, first, every):
        self.pad, self.first, self.every = pad, first, every
        self.seen = set()
        self.prefix = None
        self.pending = []
        self.published = ()
        self.thinking = False
        self.committed = 0

    def branch(self):
        state = copy.copy(self)
        state.pending = self.pending.copy()
        if self.prefix is None:
            state.prefix, state.seen = self.seen, set()
        else:
            state.seen = self.seen.copy()
        return state

    def advance(self, token, gram, live, pos, meta, prompt):
        if prompt and live:
            self.seen.add(gram)
        refresh = False
        if token == meta["think_open"]:
            self.thinking = True
            self.committed = 0
        elif self.thinking and token == meta["think_close"]:
            self.thinking = False
            refresh = True
        elif self.thinking and not prompt:
            order = gram.index(self.pad) if self.pad in gram else 4
            if (live and order >= 2 and gram not in self.seen
                    and (self.prefix is None or gram not in self.prefix)):
                self.seen.add(gram)
                # Same eviction key as CUDA. The oldest row loses an exact tie.
                self.pending.insert(0, (order, max(gram[:order]), pos))
                if len(self.pending) > 64:
                    victim = min(range(24, len(self.pending)), key=self.pending.__getitem__)
                    self.pending.pop(victim)
            self.committed += 1
            elapsed = self.committed - self.first
            refresh = self.first and (elapsed == 0 or
                                      (elapsed > 0 and self.every and elapsed % self.every == 0))
        if refresh:
            self.published = tuple(item[2] for item in self.pending)
        return self.thinking, self.published


class EPCA:
    """File-backed inference state for one sequence. The backbone is frozen."""

    def __init__(self, weights, egm, lut, *, device="cpu", alpha=None, shuffle=False,
                 tau_margin=None, delta_margin=None, prompt_bank=None, shards=1,
                 rho_cap=None, first_refresh=64, refresh_every=128, think_scale=.75,
                 answer_scale=1., think_tau=None, think_rho_cap=None, local_scale=.5,
                 continuation_enabled=False, prospective_k=None, prospective_rho=None):
        self.device = torch.device(device)
        self.meta, self.w = _weights(Path(weights), self.device)
        self.k0, self.rho0 = 0, 0.
        if self.meta["version"] == 40:
            def override(name, value, default):
                return value if value is not None else os.getenv(name, os.getenv("HY41_" + name, default))

            k = float(override("EPCA_PROSPECTIVE_K", prospective_k, self.meta["prospective_k"]))
            self.rho0 = float(override("EPCA_PROSPECTIVE_RHO", prospective_rho, self.meta["rho_0_cap"]))
            _check(k.is_integer() and 0 <= k <= 32 and 0 <= self.rho0 <= .25, "invalid prospective override")
            self.k0 = int(k)
            self.cue_ids = {tuple(g): i for i, g in enumerate(self.w["cue_grams"])}
        self.tables = _Tables(Path(egm), Path(lut), self.meta)
        self.hidden = self.meta["hidden"]
        self.special = self.meta["special"]
        self.tau = self.meta["tau"] if tau_margin is None else float(tau_margin)
        self.ramp = self.meta["ramp"] if delta_margin is None else float(delta_margin)
        self.prompt_bank = self.meta["prompt_bank"] if prompt_bank is None else bool(prompt_bank)
        _check(math.isfinite(self.tau) and math.isfinite(self.ramp) and self.tau > 0 and self.ramp > 0,
               "invalid margin profile")
        _check(shards in (1, 2, 4, 8), "expected 1, 2, 4 or 8 shards")
        self.multi = self.meta["multi"]
        _check(type(continuation_enabled) is bool, "invalid continuation setting")
        self.continuation_enabled = continuation_enabled
        self.local_scale = .5
        self.cap = self.meta["rho_cap"]
        if rho_cap is not None:
            override = float(rho_cap)
            _check(0 <= override <= 1, "invalid rho_cap")
            self.cap = struct.unpack("<f", struct.pack("<f", override))[0]
        self.think_cap = self.cap / 2 if think_rho_cap is None else min(float(think_rho_cap), self.cap)
        self.first, self.every = first_refresh, refresh_every
        self.think_scale, self.answer_scale, self.think_tau = think_scale, answer_scale, think_tau
        _check(0 <= self.cap <= self.meta["rho_cap"] and 0 <= self.think_cap <= self.cap
               and all(isinstance(t, int) and t >= 0 for t in (self.first, self.every))
               and all(math.isfinite(t) and t >= 0 for t in (think_scale, answer_scale))
               and (think_tau is None or (math.isfinite(think_tau) and think_tau > 0))
               and (not self.multi or self.prompt_bank), "invalid phase settings")
        self._head = None
        self.shards = shards
        self._owner = object()
        self.reset(alpha=self.meta["alpha"] if alpha is None else alpha, shuffle=shuffle, local_scale=local_scale)

    @property
    def namespace(self) -> str:
        """Use this class alongside the engine's own model and KV prefix identity."""
        return "base" if self.alpha == 0 else "shuffled" if self.shuffle else "real"

    def reset(self, *, alpha=None, shuffle=None, prefix: Prefix | None = None, reuse=None,
              prompt_len=None, local_scale=None):
        if local_scale is not None:
            _check(type(local_scale) in (int, float) and math.isfinite(local_scale) and local_scale >= 0,
                   "invalid local scale")
            self.local_scale = float(local_scale)
        self._staged = None
        self._parents = None
        self._tokens = []
        self.frozen_read_limit = 0
        if alpha is not None:
            _check(math.isfinite(alpha) and alpha >= 0, "invalid alpha")
            self.alpha = float(alpha)
        if shuffle is not None:
            self.shuffle = bool(shuffle)
        _check(prompt_len is None or (isinstance(prompt_len, int) and prompt_len >= 0),
               "invalid prompt length")
        self.prompt_len = prompt_len or 0
        self.selector = ThinkSelector(self.tables.pad, self.first, self.every) if self.cap else None
        self.b0, self.boundary = None, 0
        self.tap_history = (torch.empty((0, 3, self.hidden), device=self.device)
                            if self.k0 and self.rho0 else None)
        self.history = []
        self.ids = []
        self.last = (self.tables.pad,) * 4
        self.length = 0
        self.decoding = False
        self.keys = torch.empty((0, HEADS, WIDTH), device=self.device)
        self.values = torch.empty_like(self.keys)
        self.live = torch.empty(0, dtype=torch.bool, device=self.device)
        if prefix is None:
            return
        _check(prefix.owner is self._owner and prefix.namespace == self.namespace and self.alpha > 0,
               "incompatible prefix cache class or checkpoint")
        n = len(prefix.ids) if reuse is None else reuse
        _check(0 <= n <= len(prefix.ids), "invalid prefix length")
        if self.tap_history is not None:
            _check(prefix.taps is not None and len(prefix.taps) >= n, "missing prefix tap history")
            self.tap_history = prefix.taps[:n].clone()
        self.ids = list(prefix.ids[:n])
        self.length = self.frozen_read_limit = n
        self._tokens = self.ids.copy()
        self.keys = prefix.keys[:n].clone()
        self.values = prefix.values[:n].clone()
        self.live = prefix.live[:n].clone()
        suffix, live, self.last = self.tables.suffixes(self.ids if self.cap else self.ids[-4:], self.last)
        if self.cap:
            self._advance(self.ids, suffix, live, True)

    @property
    def committed_tokens(self):
        return self._staged[0] if self._staged else self.length

    @property
    def bank_materialized_tokens(self):
        return len(self.ids)

    def flush_continuation(self):
        """Expose accepted rows to future snapshots without changing this turn's read limit."""
        _check(self._staged is None, "commit candidates before flushing")
        if self.continuation_enabled and self.alpha:
            self.ids.extend(self._tokens[len(self.ids):])

    def snapshot(self) -> Prefix:
        _check(self._staged is None, "commit candidates before caching")
        _check(self.alpha > 0 and len(self.ids) > 0, "no active prefix")
        n = len(self.ids)
        return Prefix(self._owner, self.namespace, tuple(self.ids),
                      self.keys[:n].clone(), self.values[:n].clone(), self.live[:n].clone(),
                      None if self.tap_history is None else self.tap_history[:n].clone())

    def _project(self, x: Tensor, name: str) -> Tensor:
        weight = self.w[name]
        if self.shards == 1:
            return F.linear(x, weight)
        pairs = zip(x.chunk(self.shards, dim=1), weight.chunk(self.shards, dim=1))
        return sum(F.linear(block, part) for block, part in pairs)

    def _advance(self, tokens, suffixes, live, prompt):
        for token, suffix, keep in zip(tokens, suffixes, live):
            self.history.append(self.selector.advance(token, tuple(map(int, suffix)), keep,
                                                      len(self.history), self.meta, prompt))

    def needs_taps(self, tokens, decode):
        return self.alpha and (not decode or not self.prompt_bank or self.continuation_enabled or
                               (self.cap and (self.selector.thinking or self.meta["think_open"] in tokens)))

    @torch.no_grad()
    def append(self, ids: Tensor | Iterable[int], tap: Tensor | None, *, decode=False) -> None:
        _check(self._staged is None, "commit staged candidates first")
        self._append(_tokens(ids), tap, decode)

    @torch.no_grad()
    def stage(self, ids, tap=None, *, parents=None):
        """Verify a linear chunk or tree. Query slots are consecutive absolute indices."""
        _check(self._staged is None and self.prompt_bank, "expected a frozen bank and no pending step")
        tokens = _tokens(ids)
        if parents is None:
            parents = list(range(-1, len(tokens) - 1))
        else:
            parents = _tokens(parents)
        _check(len(parents) == len(tokens) and all(-1 <= p < i for i, p in enumerate(parents)),
               "invalid candidate parents")
        start = self.length
        saved = self.last, self.decoding
        self._append(tokens, tap, True, parents)
        self._parents = parents
        self._staged = (start, saved)

    @torch.no_grad()
    def commit(self, accepted, path=None):
        """Keep one root-to-node path, or roll back with commit(0)."""
        _check(self._staged is not None and type(accepted) is int and 0 <= accepted <= len(self._parents),
               "invalid accepted count")
        path = list(range(accepted)) if path is None else list(path)
        _check(len(path) == accepted and all(isinstance(p, int) and 0 <= p < len(self._parents)
               and self._parents[p] == (-1 if i == 0 else path[i-1]) for i, p in enumerate(path)),
               "expected one accepted branch")
        start, (previous, decoding) = self._staged
        tokens = [self._tokens[start + p] for p in path]
        self._tokens[start:] = tokens
        if len(self.keys) > start:
            idx = torch.tensor(path, device=self.device, dtype=torch.long) + start
            if self.tap_history is not None and len(self.tap_history) > start:
                self.tap_history = torch.cat((self.tap_history[:start], self.tap_history[idx]))
            for name in ("keys", "values", "live"):
                data = getattr(self, name)
                setattr(self, name, torch.cat((data[:start], data[idx])))
        if self.alpha and (self.cap or self.continuation_enabled):
            suffixes, live, self.last = self.tables.suffixes(tokens, previous)
        if self.cap and self.alpha:
            del self.history[start:]
            self._advance(tokens, suffixes, live, False)
        self.length = start + accepted
        self.decoding = decoding or bool(accepted)
        self._parents = self._staged = None

    def _append(self, tokens, tap, decode, parents=None):
        _check(all(0 <= x < self.meta["vocab"] for x in tokens), "ID outside target vocabulary")
        _check(decode or not self.decoding, "reset before prefill of a new turn")
        capture = self.needs_taps(tokens, decode)
        if capture or (self.cap and self.alpha):
            suffixes, live, last = self.tables.suffixes(tokens, self.last, parents)
        if capture:
            if self.multi:
                _check(tap is not None and len(tap) == 3, "expected three tap planes")
                entries = [_tap(t, len(tokens), self.hidden).to(self.device) for t in tap]
                if self.tap_history is not None and (not decode or self.continuation_enabled):
                    self.tap_history = torch.cat((self.tap_history, torch.stack(entries, 1)))
            else:
                entry = _tap(tap, len(tokens), self.hidden).to(self.device)
        self._tokens.extend(tokens)
        if self.cap and self.alpha:
            if parents is None:
                self._advance(tokens, suffixes, live, not decode)
            else:
                states = []
                for i, p in enumerate(parents):
                    state = (self.selector if p < 0 else states[p]).branch()
                    states.append(state)
                    self.history.append(state.advance(tokens[i], tuple(map(int, suffixes[i])), live[i],
                                                      self.length + i, self.meta, False))
            self.last = last
        if not capture:
            self.length += len(tokens)
            self.decoding = decode
            return
        w = self.w
        keys, values = [self.keys], [self.values]
        for start in range(0, len(tokens), 256):
            part = slice(start, start + 256)
            if self.multi:
                key = w["b_K"]
                for i, plane in enumerate(entries):
                    x = plane[part]
                    unit = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)
                    key = key + F.linear(unit, w[f"U_K_tap_{i}"])
            else:
                key = F.linear(entry[part], w["U_K"]) + w["b_K"]
            v = []
            for site in (0, 1):
                e = self.tables.gather(site, suffixes[part], live[part], self.shuffle).to(self.device)
                key = key + self._project(e, f"W_K{site}")
                v.append(self._project(e, f"F{site}"))
            val = torch.cat(v, dim=-1)
            val = val + F.linear(F.silu(F.linear(val, w["W_V1"])), w["W_V2"])
            keys.append(_rms(key, w["gamma_K"]))
            values.append(val.reshape(-1, HEADS, WIDTH))
        if decode and self.cap and self.keys.shape[0] < self.length:
            # A new block can follow uncaptured answer tokens.
            gap = self.length - len(self.keys)
            self.live = F.pad(self.live, (0, gap))
            for parts in (keys, values):
                parts.insert(1, parts[0].new_zeros((gap, HEADS, WIDTH)))
        self.keys = torch.cat(keys, 0)
        self.values = torch.cat(values, 0)
        self.live = torch.cat([self.live, torch.from_numpy(live).to(self.device)])
        if not decode or not self.prompt_bank:
            self.ids.extend(tokens)
            self.frozen_read_limit = len(self.ids)
        self.last = last
        self.length += len(tokens)
        self.decoding = decode

    def _ancestry(self, pos):
        start = self.committed_tokens
        if self._parents is None or pos < start:
            return pos - 1
        return start + self._parents[pos - start]

    def _local(self, q, positions, features=False):
        # Reconstruct at most four tokens per selected predictor, including t.
        # No K/V, donor embeddings or local state are carried to the next step.
        grams, keep, lengths = [], [], []
        for pos in positions.tolist():
            tokens = []
            while pos >= 0 and len(tokens) < 4:
                tokens.append(self._tokens[pos])
                pos = self._ancestry(pos)
            _, live, gram = self.tables.suffixes(tokens[::-1], (self.tables.pad,) * 4)
            if features:
                length = 0
                for token in tokens:
                    count = int(self.tables.count[token]) if 0 <= token < len(self.tables.count) else 0
                    if not count:
                        break
                    length += count
                lengths.append(min(length, 4))
            grams.append(gram)
            keep.append(live[-1])
        grams = np.asarray(grams, dtype=np.uint64)
        keep = np.asarray(keep, dtype=bool)
        w = self.w
        order = w.get("order_gate_L")
        keys, values = [], []
        for s in (0, 1):
            e = self.tables.gather(s, grams, keep, self.shuffle).to(self.device)
            if order is not None:
                gains = order.view(2, 3)[s].sigmoid()
                e = (e.view(len(e), 3, -1) * gains[:, None]).flatten(1)
            keys.append(self._project(e, f"W_K{s}"))
            values.append(self._project(e, f"F{s}"))
        k = _rms(keys[0] + keys[1], w["gamma_K_L"])
        v = _rms(F.linear(torch.cat(values, -1), w["W_V_L"]), w["gamma_V_L"])
        gate = torch.sigmoid((q * k).sum(-1) * .125 + w["b_L"])
        gate.masked_fill_(~torch.as_tensor(keep, device=self.device)[:, None], 0)
        if features:
            return v * gate[..., None], gate, gate.new_tensor(lengths)
        return v * (self.local_scale * w["lambda_L_logit"].sigmoid() * gate)[..., None]

    def _read_reason(self, x, pos):
        thinking, rows = self.history[pos]
        cap = self.think_cap if thinking else self.cap
        if not rows or not cap:
            return None
        w = self.w
        q = _rms(F.linear(x, w["W_Q_R"]), w["gamma_Q_R"])
        idx = torch.tensor(rows, device=self.device)
        scores = torch.einsum("nhd,mhd->nhm", q, self.keys[idx]) * .125
        buckets = [min(7, i.bit_length()) for i in range(len(rows))]
        scores += w["pos_bias_R"][:, buckets]
        sink = (q * w["sink_key_R"]).sum(-1) * .125 + w["sink_bias_R"]
        prob = torch.softmax(torch.cat((sink.unsqueeze(-1), scores), -1), -1)
        val = torch.einsum("nhm,mhd->nhd", prob[:, :, 1:], self.values[idx])
        gate = torch.sigmoid(F.linear(x, w["W_g_R"]) + w["b_g_R"])
        trust = cap * torch.sigmoid(F.linear(x, w["W_rho"]) + w["b_rho"])
        return val * (gate * trust).unsqueeze(-1)

    def _demand(self, x, top):
        w = self.w
        norm = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)
        hidden = F.silu(F.linear(norm, w["W_demand"], w["b_demand_hidden"][0]))
        features = torch.cat((hidden, top[:, :1] - top[:, 1:], top), -1)
        return F.linear(features, w["w_demand"], w["b_demand"][0]).sigmoid().flatten()

    def _build_cues(self, hidden, positions):
        end = self.prompt_len or self.frozen_read_limit
        if self.tap_history is None or self.boundary == end or len(self.tap_history) < end:
            return
        last = (positions == end - 1).nonzero(as_tuple=True)[0]
        if not len(last):
            return
        self.boundary, self.b0 = end, None
        w = self.w
        taps = self.tap_history[max(0, end-64):end].float().mean(0)
        psi = torch.cat((taps.flatten(), hidden[last[0]].to(self.device, torch.float32)))
        projection = F.linear(psi, w["W_ret"])
        # Use the same four adjacent coordinates per warp lane and XOR reduction.
        a = w["E_cue"].reshape(-1, 32, 4)
        b = projection.view(32, 4)
        z = torch.zeros_like(a[:, :, 0])
        for j in range(4):
            z = torch.addcmul(z, a[:, :, j], b[:, j])
        for stride in (16, 8, 4, 2, 1):
            z = z[:, :stride] + z[:, stride:]
        scores = z[:, 0]
        suffix, _, _ = self.tables.suffixes(self.ids[:end], (self.tables.pad,)*4)
        seen = set()
        length = 0
        for token, gram in zip(self.ids, suffix):
            n = int(self.tables.count[token]) if token < len(self.tables.count) else 0
            length = min(4, length+n) if n else 0
            for order in range(2, length+1):
                idx = self.cue_ids.get(tuple(gram[:order]) + (self.tables.pad,)*(4-order))
                if idx is not None:
                    seen.add(idx)
        if seen:
            scores[list(seen)] = -torch.inf
        ids = torch.argsort(scores, descending=True, stable=True)[:self.k0]
        ids = ids[scores[ids] >= self.meta["tau_cue"]].tolist()
        if not ids:
            return
        ctx = sum(F.linear(taps[i], w[f"U_K_tap_{i}"]) for i in range(3))
        ctx += F.linear(F.linear(taps.flatten(), w["U_K_0_down"]), w["U_K_0_up"])
        grams = w["cue_grams"][ids]
        live = np.ones(len(ids), dtype=bool)
        key, values = ctx + w["b_K_0"], []
        for site in (0, 1):
            x = self.tables.gather(site, grams, live, self.shuffle).to(self.device)
            key = key + self._project(x, f"W_K{site}")
            values.append(self._project(x, f"F{site}"))
        v = torch.cat(values, -1)
        v = v + F.linear(F.silu(F.linear(v, w["W_V1"])), w["W_V2"])
        self.b0 = (_rms(key, w["gamma_K_0"]), v.reshape(-1, HEADS, WIDTH))

    def _read_cues(self, x, positions):
        w = self.w
        keys, values = self.b0
        q = _rms(F.linear(x, w["W_Q_0"]), w["gamma_Q_0"])
        scores = torch.einsum("nhd,mhd->nhm", q, keys) * .125
        sink = (q * w["sink_key_0"]).sum(-1) * .125 + w["sink_bias_0"]
        prob = torch.softmax(torch.cat((sink[..., None], scores), -1), -1)[..., 1:]
        gate = torch.sigmoid(F.linear(x, w["W_g_0"]) + w["b_g_0"])
        trust = self.rho0 * torch.sigmoid(F.linear(x, w["W_rho_0"]) + w["b_rho_0"])
        active = positions >= self.boundary-1
        return (torch.einsum("nhm,mhd->nhd", prob, values)
                * (gate * trust * active[:, None])[..., None]).flatten(1)

    def _coherence(self, q, positions, prompt, mix, reasoning, demand):
        w = self.w
        if self.local_scale:
            local, gate, lengths = self._local(q, positions, features=True)
        else:
            local = torch.zeros_like(mix)
            gate = mix.new_zeros((len(mix), HEADS))
            lengths = mix.new_zeros(len(mix))
        trusted = mix - prompt

        def energy(x):
            return x.square().mean((1, 2))

        def cosine(a, b):
            return F.cosine_similarity(a.flatten(1), b.flatten(1))

        avg, e = gate.mean(1), energy(mix)
        relevance = avg + (1 - avg) * (e / (e + .04))
        features = torch.stack(((lengths > 0).float(), lengths / 4, reasoning,
                                energy(prompt).log1p(), energy(trusted).log1p(), energy(local).log1p(),
                                cosine(prompt, trusted), cosine(prompt, local), cosine(trusted, local),
                                avg, gate.square().mean(1), relevance), 1)
        coherence = F.linear(features, w["w_coherence"], w["b_coherence"][0]).sigmoid().flatten()
        prob = demand * coherence
        gain = torch.where(prob >= self.meta["fact_gate_threshold"],
                           prob.pow(self.meta["fact_gate_power"]) * relevance, 0.)
        return (mix + self.local_scale * w["lambda_L_logit"].sigmoid() * local).flatten(1), gain

    def _mix(self, x: Tensor, positions: Tensor, demand=None):
        w = self.w
        q = _rms(F.linear(x, w["W_Q"]), w["gamma_Q"])
        limit = self.frozen_read_limit
        if self.multi and self.prompt_len:
            limit = min(limit, self.prompt_len)
        scores = torch.einsum("nhd,mhd->nhm", q, self.keys[:limit]) * 0.125
        cols = torch.arange(limit, device=self.device)
        logical = positions
        if self._parents is not None:
            depth = []
            for p in self._parents:
                depth.append(self.committed_tokens if p < 0 else depth[p] + 1)
            logical = positions.new_tensor([depth[i - self.committed_tokens]
                                            if i >= self.committed_tokens else i for i in positions.tolist()])
        dist = logical[:, None] - cols[None, :]
        boundaries = torch.tensor([1, 2, 4, 8, 16, 32, 64], device=self.device)
        rel = dist
        if self.multi and self.prompt_len:
            rel = (self.prompt_len - 1 - cols).clamp_min(0)[None, :]
        buckets = torch.bucketize(rel, boundaries, right=True)
        scores = scores + w["dist_bias"][:, buckets].permute(1, 0, 2)
        minimum = (torch.arange(HEADS, device=self.device) < 4).long() * 2
        allowed = (dist[:, None, :] >= minimum[None, :, None]) & self.live[None, None, :limit]
        scores.masked_fill_(~allowed, -torch.inf)
        sink = (q * w["sink_key"]).sum(-1) * 0.125 + w["sink_bias"]
        prob = torch.softmax(torch.cat((sink.unsqueeze(-1), scores), dim=-1), dim=-1)
        attended = torch.einsum("nhm,mhd->nhd", prob[:, :, 1:], self.values[:limit])
        gate = torch.sigmoid(F.linear(x, w["W_g"]) + w["b_g"])
        mix = attended * gate[..., None]
        if demand is not None:
            prompt, reasoning = mix.clone(), mix.new_zeros(len(mix))
        if self.cap:
            for i, pos in enumerate(positions.tolist()):
                reason = self._read_reason(x[i:i+1], pos)
                if reason is not None:
                    mix[i:i+1] += reason
                    if demand is not None:
                        reasoning[i] = 1
        if demand is not None:
            read, gain = self._coherence(q, positions, prompt, mix, reasoning, demand)
            if self.b0 is not None:
                read = read + self._read_cues(x, positions)
            return read, gain
        if self.meta["version"] == 32 and self.local_scale:
            mix += self._local(q, positions)
        return mix.flatten(1)

    def _delta(self, x, positions):
        return F.linear(self._mix(x, positions), self.w["W_out"])

    @torch.no_grad()
    def prepare(self, weight):
        if self.multi and weight is not self._head:
            with torch.amp.autocast(device_type=self.device.type, enabled=False):
                head = weight[:self.meta["vocab"]].to(self.device, torch.float32)
                self.w["W_corr"] = head @ self.w["W_out"]
            self._head = weight

    @torch.no_grad()
    def correct(self, hidden: Tensor, base: Tensor, weight: Tensor, positions=None) -> Tensor:
        """Fuse pre-sampling logits. Closed rows and special columns are never written."""
        if self.alpha == 0 or not self.ids:
            return base
        _check(base.device == hidden.device == weight.device and weight.is_floating_point(),
               "a co-located floating-point unembedding is required")
        _check(weight.ndim == 2 and weight.shape[1] == self.hidden
               and base.shape[-1] == self.meta["vocab"] and weight.shape[0] >= base.shape[-1],
               "expected full-vocabulary logits and unembedding")
        x = hidden.reshape(-1, self.hidden)
        logits = base.reshape(-1, base.shape[-1])
        n = len(x)
        _check(n == len(logits) and n <= self.length, "query/position mismatch")
        if positions is None:
            positions = torch.arange(self.length - n, self.length, device=self.device)
        else:
            positions = torch.as_tensor(positions, dtype=torch.long, device=self.device).reshape(-1)
            _check(len(positions) == n and bool(((positions >= 0) & (positions < self.length)).all()),
                   "invalid absolute query positions")
        self._build_cues(x, positions)
        result = None
        for start in range(0, n, 128):
            z = logits[start:start + 128].float()
            top = z.topk(2, dim=-1).values
            margin = top[:, 0] - top[:, 1]
            # argmax has the same lower-ID tie break as the CUDA reduction.
            scale, tau = self.alpha, self.tau
            if self.cap:
                phase = [self.history[i][0] for i in positions[start:start+128].tolist()]
                scale = self.alpha * z.new_tensor([self.think_scale if t else self.answer_scale for t in phase])
                tau = z.new_tensor([(self.think_tau or self.tau) if t else self.tau for t in phase])
            active = (z.argmax(-1) < self.special) & (margin < tau) & (scale > 0)
            if not bool(active.any()):
                continue
            index = active.nonzero(as_tuple=True)[0]
            g = (scale * ((tau - margin) / self.ramp).clamp(0, 1))[index]
            rows = index + start
            selected = x[rows].to(self.device, torch.float32)
            pos = positions[rows.to(self.device)]
            if self.meta["version"] >= 33:
                demand = self._demand(selected, top[index].to(self.device))
                first = demand >= self.meta["fact_gate_threshold"]
                if not first.any():
                    continue
                mix, gain = self._mix(selected[first], pos[first], demand[first])
                keep = gain > 0
                if not keep.any():
                    continue
                accepted = first.nonzero(as_tuple=True)[0][keep].to(g.device)
                index, rows = index[accepted], rows[accepted]
                self.prepare(weight)
                dz = F.linear(mix[keep], self.w["W_corr"][:self.special])
                dz = dz.to(weight.device) * (g[accepted] * gain[keep].to(g.device))[:, None]
            elif self.multi:
                self.prepare(weight)
                dz = F.linear(self._mix(selected, pos), self.w["W_corr"][:self.special])
                dz = dz.to(weight.device) * g[:, None]
            else:
                dh = self._delta(selected, pos).to(weight.device) * g[:, None]
                dz = F.linear(dh.to(weight.dtype), weight[:self.special])
            if result is None:
                result = logits.clone()
            result[rows, :self.special] = (z[index, :self.special] + dz.float()).to(base.dtype)
        return base if result is None else result.view_as(base)


def _hidden(args, kwargs):
    # Many worker layers take integer positions before the hidden state.
    for name in ("hidden_states", "input", "x"):
        if isinstance(kwargs.get(name), Tensor):
            return kwargs[name]
    for value in args:
        if isinstance(value, Tensor) and value.is_floating_point():
            return value
    raise ValueError("no hidden tensor in module inputs")


class Adapter:
    """Reversible eager hooks. No parameter is replaced or modified."""

    def __init__(self, model: nn.Module, memory: EPCA, *, tap_module=None,
                 head_module=None, tap_input=None, vllm=False):
        self.model = model
        self.memory = memory
        self._tap_input = _hidden if tap_input is None else tap_input
        self._pending = self._entry = None
        self._removed = False
        self.taps = ([_layer(model, i) for i in memory.meta["layers"]] if tap_module is None
                     else list(tap_module) if memory.multi else [tap_module])
        _check(len(self.taps) == len(memory.meta["layers"]) == len(set(self.taps)),
               "supply one distinct module per tap")
        head = model.lm_head if head_module is None else head_module
        weight = getattr(head, "weight", None)
        _check(isinstance(weight, Tensor) and weight.is_floating_point() and weight.ndim == 2
               and weight.shape[0] >= memory.meta["vocab"] and weight.shape[1] == memory.hidden,
               "a dense, unsharded lm_head.weight matching the manifest is required")
        # Eager vLLM workers can bypass lm_head.forward and call a logits
        # processor. Interpose at that boundary using the same pre-hook.
        self._reuse = 0
        self._owner = model if vllm else head
        self._name = "compute_logits" if vllm else "forward"
        self._original = getattr(self._owner, self._name)
        self._overridden = self._name in vars(self._owner)
        _check(not hasattr(self._owner, "_epca_attached"), "adapter already attached")
        self._receiver = nn.Module() if vllm else head

        def project(*args, **kwargs):
            base = self._original(*args, **kwargs)
            if base is None or self.memory.alpha == 0:
                return base
            _check(isinstance(base, Tensor), "expected a dense logit tensor")
            hidden, positions = _hidden(args, kwargs), self._positions
            # Some workers prune hidden states inside compute_logits. Match
            # their exact selection, including non-consecutive query rows.
            if vllm and hidden.numel() // self.memory.hidden != base.numel() // base.shape[-1]:
                metadata = kwargs.get("sampling_metadata", args[1] if len(args) > 1 else None)
                if positions is None:
                    indices = getattr(metadata, "selected_token_indices", None)
                    _check(indices is not None, "supply absolute positions for pruned worker logits")
                    positions = torch.as_tensor(indices, device=hidden.device) + self._start
                indices = torch.as_tensor(positions, dtype=torch.long, device=hidden.device) - self._start
                hidden = hidden.reshape(-1, self.memory.hidden).index_select(0, indices.flatten())
            return self.memory.correct(hidden, base, head.weight, positions)

        if vllm:
            self._receiver.forward = project
        memory.prepare(weight)
        self._tap_hooks = [tap.register_forward_pre_hook(self._capture, with_kwargs=True) for tap in self.taps]
        self._pre_hook = self._receiver.register_forward_pre_hook(self._before, with_kwargs=True)
        setattr(self._owner, self._name, self._receiver.__call__ if vllm else project)
        self._owner._epca_attached = True

    def _capture(self, module, args, kwargs):
        if self.memory.alpha == 0:
            return
        _check(self._pending is not None, "call adapter.feed(input_ids) before the backbone")
        tokens, decode, _, _ = self._pending
        if self.memory.needs_taps(tokens, decode):
            entry = _tap(self._tap_input(args, kwargs), len(tokens), self.memory.hidden)
            if self.memory.multi:
                if self._entry is None:
                    self._entry = [None] * 3
                self._entry[self.taps.index(module)] = entry
            else:
                self._entry = entry

    def _before(self, module, args, kwargs):
        if self.memory.alpha == 0:
            self._pending = self._entry = None
            return
        _check(self._pending is not None, "missing token IDs at the output projection")
        tokens, decode, self._positions, parents = self._pending
        self._start = self.memory.length
        if self._reuse:
            # Transformers replays the prompt for its own KV cache. Only
            # append the uncached tail to the independently restored bank.
            tokens = tokens[self._reuse:]
            if self.memory.multi:
                self._entry = [x[self._reuse:] for x in self._entry]
            else:
                self._entry = self._entry[self._reuse:]
            self._reuse = 0
        if parents is None:
            self.memory.append(tokens, self._entry, decode=decode)
        else:
            self.memory.stage(tokens, self._entry, parents=parents)
        self._pending = self._entry = None

    def feed(self, input_ids, *, decode=False, positions=None, parents=None):
        """Bind only tokens in the next forward. positions are absolute query indices."""
        _check(not self._removed and self._pending is None, "adapter removed or previous step unfinished")
        _check(parents is None or decode, "speculative parents require decode")
        self._pending = (_tokens(input_ids), decode, positions, parents)

    def commit(self, accepted, path=None):
        if self.memory.alpha:
            self.memory.commit(accepted, path)

    def flush_continuation(self):
        _check(self._pending is None, "finish the current step before flushing")
        self.memory.flush_continuation()

    def finish_prefill(self):
        """Commit a prefill chunk for which the worker skips compute_logits."""
        _check(self._pending is not None and not self._pending[1], "no pending prefill")
        self._before(None, (), {})

    def __call__(self, input_ids: Tensor, *, decode=False, positions=None, parents=None, **kwargs):
        self.feed(input_ids, decode=decode, positions=positions, parents=parents)
        return self.model(input_ids=input_ids, **kwargs)

    @torch.inference_mode()
    def generate(self, input_ids: Tensor, *, epca_prefix=None, **kwargs):
        """Start a fresh single-sequence Transformers generation with KV caching.

        Bind the actual token slice chosen by prepare_inputs_for_generation,
        including when the backbone computes logits only at the final position.
        """
        _check(not self._removed and self._name == "forward", "expected an attached Transformers model")
        _check(input_ids.ndim == 2 and input_ids.shape[0] == 1 and kwargs.get("use_cache", True)
               and kwargs.get("num_beams", 1) == 1 and kwargs.get("num_return_sequences", 1) == 1
               and kwargs.get("past_key_values") is None, "expected one fresh, cached sequence")
        reuse = 0
        if epca_prefix is not None and epca_prefix.namespace == self.memory.namespace:
            for a, b in zip(epca_prefix.ids, input_ids[0, :-1].tolist()):
                if a != b:
                    break
                reuse += 1
        self.reset(prompt_len=input_ids.shape[1], prefix=epca_prefix if reuse else None, reuse=reuse)
        self._reuse = reuse
        kwargs["use_cache"] = True
        prepare = self.model.prepare_inputs_for_generation
        overridden = "prepare_inputs_for_generation" in vars(self.model)
        first = True

        @wraps(prepare)
        def bind(*args, **options):
            nonlocal first
            inputs = prepare(*args, **options)
            tokens = inputs.get("input_ids")
            _check(tokens is not None, "generation requires input_ids at every step")
            self.feed(tokens, decode=not first)
            first = False
            return inputs

        self.model.prepare_inputs_for_generation = bind
        try:
            return self.model.generate(input_ids=input_ids, **kwargs)
        finally:
            if overridden:
                self.model.prepare_inputs_for_generation = prepare
            else:
                delattr(self.model, "prepare_inputs_for_generation")

    def snapshot(self) -> Prefix:
        _check(self._pending is None, "finish the current step before caching")
        return self.memory.snapshot()

    def reset(self, **kwargs):
        self._pending = self._entry = None
        self._reuse = 0
        self.memory.reset(**kwargs)

    def remove(self):
        if not self._removed:
            for hook in self._tap_hooks:
                hook.remove()
            self._pre_hook.remove()
            if self._overridden:
                setattr(self._owner, self._name, self._original)
            else:
                delattr(self._owner, self._name)
            if self._receiver is not self._owner:
                # The worker proxy holds a closure over this adapter. Break
                # the cycle immediately so Windows can release mapped files.
                delattr(self._receiver, "forward")
            delattr(self._owner, "_epca_attached")
            self._removed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.remove()


def attach(model: nn.Module, weights, egm, lut, *, tap_module=None, head_module=None,
           tap_input=None, device=None, vllm=False, **settings) -> Adapter:
    """Attach to an eager model. A custom tap_input(args, kwargs) must be read-only."""
    head = model.lm_head if head_module is None else head_module
    memory = EPCA(weights, egm, lut, device=device or head.weight.device, **settings)
    return Adapter(model, memory, tap_module=tap_module, head_module=head,
                   tap_input=tap_input, vllm=vllm)


def attach_vllm(model: nn.Module, weights, egm, lut, **kwargs) -> Adapter:
    """Attach inside an eager worker, before the engine invokes compute_logits."""
    return attach(model, weights, egm, lut, vllm=True, **kwargs)


def _frame(model, tokenizer, layer, case, hidden, stream):
    split = {"train": 0, "val": 1, "cal": 2}[case["split"]]
    ids = case.get("input_ids")
    if ids is None:
        ids = tokenizer.encode(case["text"], add_special_tokens=False)
    ids = _tokens(ids)
    n = len(ids) - 1
    _check(1 <= n <= 4096, "each document must have 2..4097 tokens")
    prompt = case.get("prompt_len", 0)
    _check(0 <= prompt <= n + 1, "invalid prompt length")
    weights = np.asarray(case.get("weights", [1.0] * n), dtype="<f4")
    _check(weights.shape == (n,) and np.isfinite(weights).all() and np.all(weights >= 0),
           "invalid predictor weights")
    states = {}

    layers = list(layer) if isinstance(layer, (tuple, list)) else [layer]

    def capture(module, args, kwargs):
        states[module] = _tap(_hidden(args, kwargs), n, hidden).cpu()

    def final(module, args, kwargs):
        x = _hidden(args, kwargs)
        _check(x.numel() == n * hidden, "expected final state at each predictor")
        states["final"] = x.detach().reshape(n, hidden).float().cpu().clone()

    handles = [m.register_forward_pre_hook(capture, with_kwargs=True) for m in layers]
    head_handle = model.lm_head.register_forward_pre_hook(final, with_kwargs=True)
    try:
        device = model.get_input_embeddings().weight.device
        with torch.inference_mode():
            model(input_ids=torch.tensor([ids[:-1]], device=device), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
        head_handle.remove()
    stream.write(struct.pack("<3I", split, len(ids), prompt))
    stream.write(np.asarray(ids, dtype="<u4").tobytes())
    stream.write(weights.tobytes())
    for key in [*layers, "final"]:
        stream.write(states[key].numpy().astype("<f4", copy=False).tobytes())


def _dump(args, stream):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    options = dict(local_files_only=True, trust_remote_code=args.trust_remote_code)
    tokenizer = AutoTokenizer.from_pretrained(args.target_model, **options)
    options["device_map"] = args.device
    model = AutoModelForCausalLM.from_pretrained(args.target_model, torch_dtype="auto", **options)
    model.eval()
    indices = list(map(int, args.tap_layers.split(","))) if args.tap_layers else [args.tap_layer]
    _check(len(indices) in (1, 3) and indices == sorted(set(indices)), "invalid layer indices")
    layer = [_layer(model, i) for i in indices]
    with open(args.corpus, encoding="utf-8-sig") as file:
        for line in file:
            if line.strip():
                _frame(model, tokenizer, layer, json.loads(line), args.hidden, stream)


def main():
    parser = argparse.ArgumentParser(description="Binary state capture for engram-graft dump")
    parser.add_argument("command", choices=["dump"])
    parser.add_argument("--target-model", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--tap-layers")
    parser.add_argument("--tap-layer", type=int, default=13)
    parser.add_argument("--hidden", type=int, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    # Keep stdout binary even if an upstream model prints loading messages.
    stream = sys.stdout.buffer
    with contextlib.redirect_stdout(sys.stderr):
        _dump(args, stream)


if __name__ == "__main__":
    main()
