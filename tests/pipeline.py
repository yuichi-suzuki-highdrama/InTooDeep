"""End-to-end small-checkpoint test. Run after cargo build --release and the CUDA build.

Generates every weight locally in a temporary directory. Requires NumPy and
PyTorch. The file format writer here is independent of the Rust extractor.
"""
from contextlib import contextmanager
import hashlib
import gc
import io
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import vllm_epca_hook as hook  # noqa: E402
from serve_epca import Chat  # noqa: E402

EXT = ".exe" if os.name == "nt" else ""
CLI = ROOT / "target" / "release" / ("in-too-deep" + EXT)
TRAINER = ROOT / "cuda" / ("epca_train" + EXT)
CUDA_TEST = ROOT / "cuda" / ("test_epca" + EXT)
H, D, E = 48, 32, 24 * 32
SPECIAL = 28
RNG = np.random.default_rng(42)


@contextmanager
def scratch():
    # Inherit the workspace permissions so child processes can open the files.
    path = ROOT / "work" / ("pipeline-" + uuid.uuid4().hex)
    path.mkdir(parents=True)
    try:
        yield path
    finally:
        # Mock wrappers and module hooks can form cycles holding table
        # mappings. Windows requires all views released before unlinking.
        gc.collect()
        shutil.rmtree(path)


def run(*args, reject=False):
    command = [str(CLI), *map(str, args)]
    env = {k: v for k, v in os.environ.items() if k.upper() != "EPCA_API_KEY"}
    env["NO_PROXY"] = "127.0.0.1"
    result = subprocess.run(command, cwd=ROOT, capture_output=True, encoding="utf-8",
                            errors="replace", env=env)
    if reject:
        assert result.returncode != 0, command
        return result.stderr
    if result.returncode:
        raise RuntimeError(f"{command}\n{result.stdout}\n{result.stderr}")
    return json.loads(result.stdout)


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf8")


def safetensors(path, tensors):
    offsets = 0
    info, payload = {}, []
    for key, (dtype, matrix) in tensors.items():
        raw = matrix.tobytes()
        info[key] = {"dtype": dtype, "shape": list(matrix.shape),
                     "data_offsets": [offsets, offsets + len(raw)]}
        offsets += len(raw)
        payload.append(raw)
    header = json.dumps(info, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"".join(payload))


def bf16(values):
    return "BF16", (values.astype("<f4").view("<u4") >> 16).astype("<u2")


def tokenizer(path, tokens):
    added = [dict(id=i, content=t, special=True, normalized=False, lstrip=False,
                  rstrip=False, single_word=False) for i, t in enumerate(tokens[:3])]
    write_json(path / "tokenizer.json", {
        "version": "1.0", "added_tokens": added, "model": {
            "type": "BPE", "vocab": {s: i for i, s in enumerate(tokens)},
            "merges": [["a", "b"]] if "ab" in tokens else [], "byte_fallback": True,
        }
    })


def fp8(shape):
    signs = RNG.integers(0, 2, shape, dtype=np.uint8) * 128
    magnitude = RNG.integers(37, 57, shape, dtype=np.uint8)
    return "F8_E4M3", signs | magnitude


def files(root, *, single=False):
    target, donor = root / "target", root / "donor"
    target.mkdir()
    donor.mkdir()
    common = ["<start>", "<end>", "<pad>", *"abcdefghijklmnopqrstuvwxyz"]
    target_vocab = common + ["ab", "abcd", "<0xE3>", "A", "π"]
    donor_vocab = common[:3] + common[3:][::-1] + ["π"]
    tokenizer(target, target_vocab)
    tokenizer(donor, donor_vocab)
    head = RNG.normal(0, 0.14, (len(target_vocab), H)).astype("<f4")
    head[SPECIAL:] *= 0.2
    if single:
        write_json(target / "config.json", {"tie_word_embeddings": True})
        head = head.astype("<f2").astype("<f4")
    safetensors(target / "model.safetensors", {
        ("model.embed_tokens.weight" if single else "lm_head.weight"):
            (("F16", head.astype("<f2")) if single else ("F32", head)),
        "model.layers.1.engram_layer.lookup_table": ("I32", np.arange(len(target_vocab), dtype="<i4") % 29),
    })
    primes = [n for n in range(17, 400) if all(n % d for d in range(2, math.isqrt(n) + 1))][:48]
    counts = [sum(primes[:24]), sum(primes[24:])]
    write_json(donor / "config.json", {"text_config": {
        "engram_vocab_size": 17, "engram_num_embeddings": counts,
        "engram_layer_ids": [1, 14], "engram_compressed_vocab_size": len(donor_vocab)
    }})
    index, combined = {}, {}
    for i, layer in enumerate((1, 14)):
        prefix = f"layers.{layer}.engram."
        tensors = {
            prefix + "embed.weight": fp8((counts[i], 32)),
            prefix + "embed.scale": ("F8_E8M0", RNG.integers(124, 128, (counts[i], 1), dtype=np.uint8)),
            prefix + "wkv.weight": fp8((5 * D, E)),
            prefix + "wkv.scale": ("U8", RNG.integers(121, 124, (5, E // 32), dtype=np.uint8)),
            prefix + "q_weight": bf16(RNG.normal(1, .05, (4, D))),
            prefix + "k_weight": bf16(RNG.normal(1, .05, (4, D))),
        }
        if i == 0:
            tensors["head.weight"] = bf16(RNG.normal(0, 0.12, (len(donor_vocab), D)))
        if single:
            # Alternative donor layout: standalone W_V, dense FP16 and model prefix.
            del tensors[prefix + "wkv.weight"], tensors[prefix + "wkv.scale"]
            tensors[prefix + "W_V.weight"] = "F16", RNG.normal(0, .02, (D, E)).astype("<f2")
            combined.update({"model." + key: value for key, value in tensors.items()})
            continue
        name = f"model-0000{i+1}-of-00002.safetensors"
        safetensors(donor / name, tensors)
        index.update({key: name for key in tensors})
    if single:
        safetensors(donor / "model.safetensors", combined)
    else:
        write_json(donor / "model.safetensors.index.json", {"weight_map": index})
    return target, donor, head


class PositionLayer(nn.Module):
    def forward(self, positions, hidden_states):
        assert not positions.is_floating_point()
        return hidden_states


class ToyModel(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.layers = nn.ModuleList([nn.Identity()])
        self.embedding = nn.Embedding(weight.shape[0], H)
        self.lm_head = nn.Linear(H, weight.shape[0], bias=False)
        with torch.no_grad():
            self.lm_head.weight.copy_(torch.from_numpy(weight))

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids, use_cache=False):
        return self.lm_head(self.layers[0](self.embedding(input_ids)))

    def compute_logits(self, hidden_states, sampling_metadata=None):
        # Exercise the worker path which bypasses lm_head.forward.
        if sampling_metadata is not None:
            hidden_states = hidden_states.index_select(0, sampling_metadata.selected_token_indices)
        return F.linear(hidden_states, self.lm_head.weight)


def corpus(root, model):
    val = None
    with (root / "states.jsonl").open("w", encoding="utf8") as file:
        for i, length in enumerate([17, 23, 14, 29]):
            tokens = RNG.integers(3, 27, length).tolist()
            tokens[:4] = [0, 30, 31, 29]
            ids = torch.tensor([tokens[:-1]])
            final = model.embedding(ids).detach().squeeze(0)
            doc = dict(input_ids=tokens, split="val" if i == 3 else "train",
                       prompt_len=9 if i in (1, 3) else 0, tap=final.tolist(), final_h=final.tolist(),
                       weights=[0.0 if j % 5 == 0 else 1.0 for j in range(length - 1)])
            file.write(json.dumps(doc) + "\n")
            val = doc
    # Verify the Python -> Rust binary capture protocol independently of
    # Transformers installation or any downloaded model code.
    frame = io.BytesIO()
    hook._frame(model, None, model.layers[0], val, H, frame)
    raw = frame.getvalue()
    n = len(val["input_ids"]) - 1
    assert struct.unpack_from("<3I", raw) == (1, n + 1, 9)
    planes = np.frombuffer(raw, dtype="<f4", offset=12 + 4 * (2 * n + 1)).reshape(2, n, H)
    np.testing.assert_array_equal(planes[0], val["tap"])
    np.testing.assert_array_equal(planes[1], val["final_h"])
    return val


def check_cuda_regressions():
    output = subprocess.check_output([CUDA_TEST, "--regressions"], cwd=ROOT, text=True)
    assert "PASS invalid set_plan rejection" in output and "PASS 64-bit prefill" in output
    line = next(line for line in output.splitlines() if line.startswith("EVICTION "))
    retained = tuple(map(int, line.split()[1:]))
    selector = hook.ThinkSelector(2, 64, 128)
    meta = dict(think_open=80, think_close=81)
    selector.advance(80, (), False, 0, meta, False)
    for i in range(1, 97):
        gram = (i + 2, 201 if i == 1 else 200, 2, 2)
        selector.advance(7, gram, True, i, meta, False)
    selector.advance(81, (), False, 97, meta, False)
    assert retained == selector.published == (*range(96, 33, -1), 1)
    print("PASS 64-bit stride, invalid set_plan rejection and CUDA/Python 96-entry eviction parity")


def check_report(paths, model, doc, report):
    ids = doc["input_ids"][:-1]
    cutoff = doc["prompt_len"] or len(ids)
    x = torch.tensor(doc["final_h"])
    y = torch.tensor(doc["input_ids"][1:])
    head = model.lm_head.weight.detach()
    base = F.linear(x, head)
    reader = hook.EPCA(*paths)
    worst = 0.0
    changes = []
    for shuffle, key in [(False, "nll"), (True, "shuffled_nll")]:
        reader.reset(alpha=1, shuffle=shuffle, prompt_len=doc["prompt_len"])
        def taps(part):
            return [torch.tensor(plane)[part] for plane in doc["taps"]] if reader.multi else x[part]
        reader.append(ids[:cutoff], taps(slice(None, cutoff)))
        if cutoff < len(ids):
            reader.append(ids[cutoff:], taps(slice(cutoff, None)) if reader.cap else None, decode=True)
        if reader.cap and cutoff < len(ids):
            assert reader.selector.published and not reader.selector.thinking
        assert len(reader.ids) == cutoff and reader.length == len(ids)
        for row in report["grid"]:
            reader.alpha = row["alpha"]
            reader.tau = row["tau_margin"]
            z = reader.correct(x, base, head)
            diff = abs(F.cross_entropy(z, y).item() - row[key])
            worst = max(worst, diff)
            assert diff < 3e-5, (row, key, diff)
            assert int((z.argmax(-1) == y).sum()) == row["shuffled_hits" if shuffle else "hits"]
            if row["alpha"] == 1 and abs(row["tau_margin"] - 2.4) < 0.0001:
                changes.append(z - base)
    assert torch.count_nonzero(changes[0]) and not torch.equal(changes[0], changes[1])
    assert torch.count_nonzero(changes[0][:, SPECIAL:]) == 0
    print(f"PASS {len(report['grid'])} CUDA grid points x 2 arms vs PyTorch, max NLL error {worst:.3g}")


@torch.no_grad()
def check_hooks(paths, model, doc, device):
    model = model.to(device)
    ids = torch.tensor([doc["input_ids"][:-1]], device=device)
    before = {name: p.clone() for name, p in model.named_parameters()}
    base = model(ids)
    with hook.attach(model, *paths, alpha=0) as adapter:
        assert torch.equal(adapter(ids), base)
        adapter.reset(alpha=1)
        daily = adapter(ids)
        assert not torch.equal(base, daily)
        assert torch.equal(base[..., SPECIAL:], daily[..., SPECIAL:])
        snap = adapter.snapshot()
        adapter.reset(prefix=snap, reuse=8, alpha=hook.RECALL_BOOST)
        reused = adapter(ids[:, 8:])
        adapter.reset(alpha=hook.RECALL_BOOST)
        boost = adapter(ids)
        torch.testing.assert_close(reused, boost[:, 8:], rtol=3e-5, atol=1e-5)
        torch.testing.assert_close(boost - base, (daily - base) * hook.RECALL_BOOST,
                                   rtol=4e-4, atol=3e-6)
        adapter.reset(alpha=1, prefix=snap)
        step = adapter(ids[:, :1], decode=True)
        assert step.shape[1] == 1 and adapter.snapshot().ids == snap.ids
        for profile in (dict(alpha=0), dict(alpha=1, shuffle=True)):
            try:
                adapter.reset(prefix=snap, **profile)
            except ValueError:
                pass
            else:
                raise AssertionError("control shared the real bank")
        adapter.reset(alpha=1, shuffle=True)
        assert not torch.equal(adapter(ids), daily)
        assert len(model.layers[0]._forward_pre_hooks) == 1
        assert len(model.lm_head._forward_pre_hooks) == 1
    assert torch.equal(model(ids), base)
    assert not model.layers[0]._forward_pre_hooks and not model.lm_head._forward_pre_hooks
    with hook.attach_vllm(model, *paths, alpha=1, shards=4) as worker:
        worker.feed(ids)
        hidden = model.layers[0](model.embedding(ids))
        result = model.compute_logits(hidden)
        torch.testing.assert_close(result, daily, rtol=3e-5, atol=1e-5)
    positions = torch.arange(ids.numel(), device=device)
    layer = PositionLayer()
    # A worker may omit logits entirely on all but its last prefill chunk
    # and then select only some of that chunk's hidden rows for sampling.
    with hook.attach_vllm(model, *paths, tap_module=layer, shards=8) as worker:
        worker.feed(ids[0, :8])
        layer(positions[:8], model.embedding(ids[0, :8]))
        worker.finish_prefill()
        worker.feed(ids[0, 8:])
        hidden = layer(positions[8:], hidden_states=model.embedding(ids[0, 8:]))
        selection = torch.tensor([0, 3, hidden.shape[0] - 1], device=device)
        selected = model.compute_logits(hidden, SimpleNamespace(selected_token_indices=selection))
        torch.testing.assert_close(selected, daily[0, selection + 8], rtol=3e-5, atol=1e-5)
        assert worker.snapshot().ids == tuple(ids[0].tolist())
    assert not layer._forward_pre_hooks
    for name, p in model.named_parameters():
        assert torch.equal(p, before[name]), name
    assert torch.equal(model.compute_logits(model.embedding(ids)), base)
    print(f"PASS {device} forward hooks, control isolation, prefix reuse, worker projection, removal")


@torch.no_grad()
def check_inplace(paths, model, doc):
    ids = torch.tensor([doc["input_ids"][:-1]])
    raw = model.embedding(ids)
    assert (raw < 0).any()
    layer = nn.ReLU(inplace=True)
    original = model.layers[0]
    model.layers[0] = layer
    try:
        frame = io.BytesIO()
        hook._frame(model, None, layer, doc, H, frame)
        n = ids.numel()
        states = np.frombuffer(frame.getvalue(), "<f4", offset=12 + 4 * (2 * n + 1)).reshape(2, n, H)
        np.testing.assert_array_equal(states[0], raw[0].numpy())
        np.testing.assert_array_equal(states[1], raw[0].relu().numpy())
        reader = hook.EPCA(*paths, alpha=1)
        reader.append(ids, raw)
        with hook.attach(model, *paths, alpha=1) as adapter:
            adapter(ids)
            torch.testing.assert_close(adapter.memory.keys, reader.keys)
        assert not layer._forward_pre_hooks
    finally:
        model.layers[0] = original
    print("PASS in-place ReLU preserves original input in sequence capture and inference")


@torch.no_grad()
def check_causal_prefix(paths, net, ids):
    with hook.attach(net, *paths, alpha=1) as adapter:
        def forward(n, boundary):
            adapter.reset(prompt_len=boundary)
            return adapter(torch.tensor([ids[:n]]))[:, :6]

        short = forward(6, 0)
        long = forward(len(ids) - 1, 0)
        torch.testing.assert_close(short, long, atol=1e-6, rtol=1e-5)
        assert not torch.allclose(short, forward(6, 6), atol=1e-6, rtol=1e-5)
    print("PASS prompt_len=0 prefix invariance and explicit prompt-end bias")


def pipeline_v31(root, model, target, tables, bridge):
    cache = root / "multi"
    source = root / "three.jsonl"
    model.cpu()
    docs = []
    for line in (root / "states.jsonl").read_text().splitlines():
        doc = json.loads(line)
        ids = doc["input_ids"]
        ids[5], ids[-4] = 28, 29
        doc["prompt_len"] = 6
        x = model.embedding(torch.tensor(ids[:-1])).detach()
        doc.pop("tap")
        doc.update(taps=[x.tolist(), (x + .1).tolist(), (-x).tolist()], final_h=x.tolist())
        docs.append(doc)
    source.write_text("".join(json.dumps(d) + "\n" for d in docs))
    frame = io.BytesIO()
    # Run three distinct modules during capture and both attachment modes.
    class Multi(ToyModel):
        def forward(self, input_ids, use_cache=False):
            return self.lm_head(self.layers(self.embedding(input_ids)))

        config = SimpleNamespace()
        generation_config = SimpleNamespace(eos_token_id=1)

        def prepare_inputs_for_generation(self, ids):
            return {"input_ids": ids}

        def generate(self, input_ids, max_new_tokens, **kwargs):
            step = input_ids
            for _ in range(max_new_tokens):
                scores = self(**self.prepare_inputs_for_generation(step))
                step = scores[:, -1].argmax(-1, keepdim=True)
                input_ids = torch.cat((input_ids, step), dim=1)
            return input_ids

    net = Multi(model.lm_head.weight.detach().numpy())
    net.layers = nn.Sequential(nn.Identity(), nn.Identity(), nn.Identity())
    net.embedding = model.embedding
    hook._frame(net, None, list(net.layers), doc, H, frame)
    n = len(ids) - 1
    planes = np.frombuffer(frame.getvalue(), dtype="<f4", offset=12+4*(2*n+1)).reshape(4, n, H)
    for plane in planes:
        np.testing.assert_array_equal(plane, doc["final_h"])
    dump = ("dump", "--states", "--arch", "v31", "--tap-layers", "0,1,2", "--target-model", target,
            "--bridge", bridge, "--donor-engram", tables, "--special-base", SPECIAL)
    assert run(*dump, "--corpus", source, "--out-dir", cache)["format"] == "EPCASEQ3"
    raw = (cache / "val" / "sequences.bin").read_bytes()
    dump32 = tuple("v32" if arg == "v31" else arg for arg in dump)
    run(*dump32, "--corpus", source, "--out-dir", root / "multi32")
    assert (root / "multi32/val/sequences.bin").read_bytes() == raw
    assert raw[:8] == b"EPCASEQ3" and struct.unpack_from("<II", raw, 32) == (0, 1 | (2 << 16))
    np.testing.assert_array_equal(np.frombuffer(raw, "<f4", offset=64+4*(2*n+1)).reshape(4,n,H),
                                  [*doc["taps"], doc["final_h"]])
    out = root / "v31.epca"
    fit = ("train", "--cache", cache, "--exe", TRAINER, "--epochs", 1, "--bridge", bridge, "--out", out)
    assert "architecture" in run(*fit, "--arch", "v21", reject=True)
    assert "tap layers" in run(*fit, "--tap-layers", "0,1,3", reject=True)
    report_file = root / "v31.json"
    paths = out, tables / "donor.egm", bridge / "target_to_donor_lut.bin"
    for cap in (0, .7):
        result = run(*fit, "--arch", "v31", "--rho-cap", cap, "--think-open", 28, "--think-close", 29,
                     "--margin-weight", .4, "--margin-target", .75)
        assert result["format"] == "EPCAW031" and result["tensors"] == (28 if cap else 19)
        run("calibrate", "--cache", cache, "--weights", out, "--exe", TRAINER, "--report", report_file,
            "--out", root / "v31-calibrated.epca")
        check_report(paths, net, doc, json.loads(report_file.read_text()))
        prompt, generated = torch.tensor([ids[:6]]), torch.tensor([ids[6:-1]])
        base = net(prompt)
        cfg = dict(first_refresh=3, refresh_every=4, think_scale=.6, answer_scale=1.1)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            adapter = hook.attach(net, *paths, rho_cap=cap, **cfg)
        with adapter:
            assert adapter.memory.cap == adapter.memory.meta["rho_cap"]
            corr = adapter.memory.w["W_corr"]
            assert corr.dtype == torch.float32 and not corr.requires_grad
            torch.testing.assert_close(corr, net.lm_head.weight @ adapter.memory.w["W_out"], rtol=0, atol=0)
            daily = adapter(prompt)
            assert daily.dtype == torch.float32
            assert not torch.equal(daily, base)
            snap = adapter.snapshot()
            chunk = adapter(generated, decode=True)
            assert adapter.snapshot().ids == snap.ids
            adapter.reset(prefix=snap)
            serial = torch.cat([adapter(t, decode=True) for t in generated.split(1, 1)], 1)
            torch.testing.assert_close(chunk, serial, atol=1e-5, rtol=3e-5)
            if cap:
                assert not adapter.memory.history[7][1] and adapter.memory.history[8][1]
        with hook.attach_vllm(net, *paths, **cfg) as worker:
            worker.feed(prompt)
            actual = net.compute_logits(net.layers(net.embedding(prompt)))
            torch.testing.assert_close(actual, daily)
        assert all(not layer._forward_pre_hooks for layer in net.layers)
        if cap:
            # Check other decimal caps that round down in a serialized manifest.
            payload = bytearray(out.read_bytes())
            for value in (.9, .01):
                struct.pack_into("<f", payload, 116, value)
                variant = root / "cap.epca"
                variant.write_bytes(payload)
                reader = hook.EPCA(variant, *paths[1:], rho_cap=value)
                assert reader.cap == reader.meta["rho_cap"]
            try:
                hook.EPCA(*paths, rho_cap=cap + .001)
            except ValueError:
                pass
            else:
                raise AssertionError("above-manifest cap accepted")
            print("PASS rho_cap overrides 0.7, 0.9, 0.01 and BF16 attachment followed by FP32 inference")
            with hook.attach(net, *paths, rho_cap=0) as muted:
                muted(prompt)
                muted(generated, decode=True)
                assert muted.memory.selector is None and len(muted.memory.keys) == 6
        else:
            # Amplify the positional signal for both Python and CUDA calibration
            # even if one epoch of training barely changed the learned bias.
            payload = bytearray(out.read_bytes())
            name, rows, cols, offset, _ = struct.unpack_from("<24sIIQQ", payload, 128 + 9 * 48)
            assert (name.rstrip(b"\0"), rows, cols) == (b"pos_bias_P", 8, 8)
            struct.pack_into("<64f", payload, offset, *(list(range(8)) * 8))
            biased = root / "biased.epca"
            biased.write_bytes(payload)
            biased_paths = biased, *paths[1:]
            check_causal_prefix(biased_paths, net, ids)
            causal = dict(doc, prompt_len=0)
            source.write_text("".join(json.dumps(d) + "\n" for d in [*docs[:-1], causal]))
            run(*dump, "--corpus", source, "--out-dir", root / "causal")
            run("calibrate", "--cache", root / "causal", "--weights", biased, "--exe", TRAINER,
                "--report", report_file, "--out", root / "causal.epca")
            check_report(biased_paths, net, causal, json.loads(report_file.read_text()))
    pipeline_v32(root, net, doc, fit[:-1] + (root / "v32.epca",), cache,
                 (root / "v32.epca", *paths[1:]))
    pipeline_v33(root, net, docs, dump, fit, cache, paths[1:])
    print("PASS v3.1 three-plane capture, training, both banks, phase refresh, hooks and cache validation")


def assemble_cases(root, net, docs, dump, cache):
    source = root / "extra"
    state = root / "extra.jsonl"
    held = docs[-1]

    def sample(ids):
        x = net.embedding(torch.tensor(ids[:-1])).detach().tolist()
        return dict(input_ids=ids, taps=[x, x, x], final_h=x, weights=[1.] * (len(ids)-1),
                    split="train", prompt_len=4)

    args = ["assemble-fit", "--locked-prefix", cache, "--target-tokens", 500,
            "--max-shard-tokens", 32, "--seed", 714, "--think-open", 28, "--think-close", 29]
    for j, key in enumerate(("source", "cot-source", "negative-source")):
        prefix = source / str(j)
        extra = sample([5+j, 6, 7, 8, 28, 10, 29, 11, 12, 13])
        overlap = sample(held["input_ids"][:16] + [9])
        state.write_text("".join(json.dumps(d) + "\n" for d in (docs[0], extra, extra, overlap, held)))
        run(*dump, "--corpus", state, "--out-dir", prefix)
        args.extend(("--" + key, prefix))
    shards = root / "shards"
    audit = run(*args, "--out-dir", shards)
    assert json.loads((shards / "fit_audit.json").read_text()) == audit
    assert audit["docs"] == 3 and audit["tokens"] == 30
    assert audit["exact_overlap"] == audit["cal_val_span_overlap"] == 0
    for scan in audit["sources"]:
        assert scan["locked_exact"] == scan["duplicate"] == scan["held_out_span"] == 1
    assert run(*args, "--out-dir", root / "replay") == audit
    flags = []
    for shard in audit["shards"]:
        path = shards / shard["name"]
        data = (path / "sequences.bin").read_bytes()
        assert data == (root / "replay" / path.name / "sequences.bin").read_bytes()
        weights = np.frombuffer(data, "<f4", count=9, offset=64+40)
        assert np.all(weights == (0 if shard["bucket"] == "negative" else 1))
        flags.extend((shard["option"], path))
    print("PASS deterministic general, CoT and negative Fit shards, duplicate and held-out span exclusion")
    return flags


@torch.no_grad()
def pipeline_v40(root, train, cache, prior, tables, forward, cuda, prompt):
    folder = root / "epca_v40_prospective"
    cue = folder / "cues.bin"
    model = folder / "adapter.epca"
    report = folder / "experiment.json"
    work = root / "inventory"
    common = ("--out-dir", work)
    extract = ("extract-cues", "--prefix", cache, "--lut", tables[1],
               "--max-cues", 64, "--min-doc-freq", 1, *common)
    count = run(*extract)["cue_count"]
    meta = (work / "cues_meta.bin").read_bytes()
    assert 8 <= count <= 64 and meta[:8] == b"EPCAMET1"
    # A later source's validation document must also lock primary Fit.
    data = (cache / "sequences.bin").read_bytes()
    n = struct.unpack_from("<I", data, 56)[0]
    end = 64 + 4*(2*n - 1 + 4*(n-1)*H)
    extra = root / "overlap"
    (extra / "val").mkdir(parents=True)
    (extra / "sequences.bin").write_bytes(data)
    (extra / "val/sequences.bin").write_bytes(data[:end])
    run(*extract, "--fit-prefix", extra)
    assert meta != (work / "cues_meta.bin").read_bytes()
    run(*extract)
    assert meta == (work / "cues_meta.bin").read_bytes()
    for rank in range(8):
        run("project-shard", "--rank", rank, "--tables", tables[0], "--import-v33", prior, *common)
        assert (work / f"cue_shard_r{rank}.bin").read_bytes()[:8] == b"EPCASHD1"
    inventory = Path(run("merge-shards", *common)["file"])
    raw = inventory.read_bytes()
    assert raw[:8] == b"EPCACUE1" and len(raw) == 88+8212*count
    projected = np.frombuffer(raw, "<f4", offset=88+20*count).reshape(2, count, 1024)
    assert np.isfinite(projected).all() and np.any(projected[0] != projected[1])
    stage = run(*train, "--stage0-ceilings", "--import-v33", prior, "--report", root / "stage0.json")
    a = stage["val"]["A_b1_frozen"]
    for key in ("veto_oracle", "amplitude_oracle", "pathway_oracle"):
        assert stage["val"][key]["hits"] >= a["hits"]
    args = (*train, "--arm", "v40", "--import-v33", prior, "--cue-inventory", inventory,
            "--prospective-k", 8, "--tau-cue", -100., "--out", model, "--report", report)
    result = run(*args)
    val = json.loads(report.read_text())["val"]
    assert list(val) == ["A_b1_frozen", "B_prime_oracle_cue_nodonor", "C_oracle_cue_real_donor",
                         "D_noisy_cue_real_donor", "E_v40_learned_real_donor", "F_v40_learned_shuf_b0"]
    assert val["A_b1_frozen"] == a and val["B_prime_oracle_cue_nodonor"]["nll"] == a["nll"]
    for key, arm in val.items():
        assert arm["tokens"] == a["tokens"] and math.isfinite(arm["nll"])
        assert 0 <= arm["vs_base"]["doc_p"] <= 1
        if key[0] != "A":
            assert 0 <= arm["vs_A_b1_frozen"]["p"] <= 1
    assert "vs_B_prime" in val["C_oracle_cue_real_donor"]
    assert "vs_shuffled" in val["E_v40_learned_real_donor"]
    grid = result["cal"]["grid"]
    np.testing.assert_array_equal(np.float32([x["rho_0_cap"] for x in grid]),
                                  np.float32([0, .0625, .125, .2, .25]))
    for row in grid:
        assert row["feasible"] == (row["E_delta_hits"] >= 0 and row["D_delta_hits"] >= 0
                                   and row["D_delta_nll"] <= 0)
    chosen = max((x for x in grid if x["feasible"]), key=lambda x: x["E_gain"])
    assert np.float32(result["rho_0_cap"]) == np.float32(chosen["rho_0_cap"])
    assert result["cue_count"] == count and result["retriever_rank"] == 128
    raw = cue.read_bytes()
    assert raw[:8] == b"EPCART40" and hashlib.sha256(raw).hexdigest() == result["cues_sha256"]
    assert result["format"] == "epca-prospective-v40-f32-le-row-major"
    frozen = forward(hook.EPCA(prior, *tables))
    for rho in ("0", ".25"):
        with patch.dict(os.environ, EPCA_PROSPECTIVE_RHO=rho, EPCA_PROSPECTIVE_K="8"):
            reader = hook.EPCA(model, *tables)
            expected = forward(reader)
            actual = cuda(model)
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=2e-5)
            assert torch.equal(expected[:prompt-1], frozen[:prompt-1])
            if rho == "0":
                assert reader.b0 is None and torch.equal(expected, frozen)
            else:
                assert reader.b0 is not None and not torch.equal(expected, frozen)
    cue.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with np.testing.assert_raises_regex(ValueError, "SHA-256"):
        hook.EPCA(model, *tables)
    assert "SHA-256" in run("calibrate", "--cache", cache, "--weights", model, reject=True)
    cue.write_bytes(raw)
    print("PASS v4.0 inventory, ceilings, six arms, CUDA/PyTorch parity and SHA-256")


@torch.no_grad()
def pipeline_v33(root, net, docs, dump, fit, cache, tables):
    dump = tuple("v33" if arg == "v31" else arg for arg in dump)
    flags = assemble_cases(root, net, docs, dump, cache)
    out, prior = root / "v33.epca", root / "v32.epca"
    train = fit[:-2]
    selective = (*train, "--arm", "v33", "--gate-epochs", 1)
    fit = (*selective, "--out", out)
    doc = docs[-1]
    ids, p = doc["input_ids"][:-1], doc["prompt_len"]
    taps = [torch.tensor(a) for a in doc["taps"]]
    x, head = torch.tensor(doc["final_h"]), net.lm_head.weight
    base = F.linear(x, head)

    def forward(reader, shuffle=False):
        reader.reset(prompt_len=p, shuffle=shuffle)
        reader.append(ids[:p], [a[:p] for a in taps])
        reader.append(ids[p:], [a[p:] for a in taps] if reader.cap else None, decode=True)
        return reader.correct(x, base, head)

    def cuda(path, *mode):
        raw = root / "selective.bin"
        subprocess.run([CUDA_TEST, "--forward", path, *tables, cache / "val/sequences.bin",
                        cache / "target_head.bin", raw, *mode], check=True)
        return torch.from_numpy(np.fromfile(raw, "<f4")).view_as(base)

    assert "threshold" in run(*fit, "--fact-gate-threshold", "NaN", reject=True)
    assert "import-v32" in run(*fit, "--freeze-reader", reject=True)
    assert "requires" in run(*train, "--out", out, "--arch", "v32", "--gate-supervision", "utility", reject=True)
    run(*fit, "--gate-supervision", "metadata", "--joint", "--think-open", 28, "--think-close", 29, *flags)
    for frozen in (False, True):
        extra = (("--import-v32", prior, "--freeze-reader", "--d-v", 256) if frozen
                 else ("--think-open", 28, "--think-close", 29, *flags))
        result = run(*fit, "--gate-supervision", "utility", *extra)
        reader = hook.EPCA(out, *tables)
        assert result["format"] == reader.meta["format"] == "epca-selective-v33-f32-le-row-major"
        assert result["tensors"] == 39 + frozen and result["freeze_reader"] == frozen
        assert result["d_v"] == reader.meta["d_v"] == (256 if frozen else 512)
        assert result["fact_gate_power"] == 1 and result["fact_gate_threshold"] == 0
        if frozen:
            old = prior.read_bytes()
            assert out.read_bytes()[4096:len(old)] == old[4096:]
        baseline = cuda(out, "--base")
        for shuffle in (False, True):
            actual = cuda(out, *(("--shuffle",) if shuffle else ()))
            expected = forward(reader, shuffle)
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=2e-5)
            assert not torch.equal(actual, baseline)
            assert torch.equal(actual[:, SPECIAL:], baseline[:, SPECIAL:])
        data = bytearray(out.read_bytes())
        struct.pack_into("<fI", data, 2048, 1., 2)
        closed = root / "closed.epca"
        closed.write_bytes(data)
        muted = hook.EPCA(closed, *tables)
        with patch.object(muted, "_mix", side_effect=AssertionError("demand did not skip reader")):
            for shuffle in (False, True):
                assert torch.equal(forward(muted, shuffle).view(torch.int32), base.view(torch.int32))
                assert torch.equal(cuda(closed, *(("--shuffle",) if shuffle else ())).view(torch.int32),
                                   baseline.view(torch.int32))
        print(f"PASS v3.3 utility, frozen={frozen}, real/shuffled CUDA vs PyTorch and bitwise abstention")

    pipeline_v40(root, train, cache, out, tables, forward, cuda, p)

    # Expanding the residual MLP must not change the imported reader's function.
    wide = root / "wide.epca"
    run(*selective, "--out", wide, "--import-v32", prior, "--freeze-reader",
        "--gate-supervision", "utility")
    expanded = hook.EPCA(wide, *tables)
    assert expanded.meta["d_v"] == 512
    assert torch.equal(expanded.w["W_V1"][:256], reader.w["W_V1"])
    assert torch.equal(expanded.w["W_V2"][:, :256], reader.w["W_V2"])
    assert not expanded.w["W_V2"][:, 256:].any()
    for name, tensor in hook.EPCA(prior, *tables).w.items():
        if name not in ("W_V1", "W_V2"):
            assert torch.equal(expanded.w[name], tensor), name

    report, tuned = root / "v33.json", root / "tuned.epca"
    args = ("calibrate", "--cache", cache, "--exe", TRAINER, "--report", report, "--out", tuned)
    run(*args, "--weights", out)
    grid = json.loads(report.read_text())
    assert len(grid["grid"]) == 1872
    calibrated = hook.EPCA(tuned, *tables)
    for key in ("fact_gate_threshold", "fact_gate_power"):
        assert np.float32(grid[key]) == calibrated.meta[key]
    assert tuned.read_bytes()[4096:] == out.read_bytes()[4096:]
    for shuffle in (False, True):
        expected = forward(calibrated, shuffle)
        actual = cuda(tuned, *(("--shuffle",) if shuffle else ()))
        torch.testing.assert_close(expected, actual, atol=1e-5, rtol=2e-5)
        if shuffle:
            assert not ((base.argmax(-1) == torch.tensor(doc["input_ids"][1:])) &
                        (actual.argmax(-1) != base.argmax(-1))).any()
    struct.pack_into("<I", data, 2052, 3)
    closed.write_bytes(data)
    assert "selective" in run(*args, "--weights", closed, reject=True)
    with np.testing.assert_raises(ValueError):
        hook.EPCA(closed, *tables)
    print("PASS v3.3 calibration, shuffle retention and malformed manifest rejection")


@torch.no_grad()
def pipeline_v32(root, net, doc, fit, cache, paths):
    out, egm, lut = paths
    head = net.lm_head.weight
    ids, p = doc["input_ids"][:-1], doc["prompt_len"]
    x = torch.tensor(doc["final_h"])
    base = F.linear(x, head)
    taps = [torch.tensor(plane) for plane in doc["taps"]]

    def planes(index):
        return [t[index] for t in taps]

    def forward(reader):
        reader.reset(prompt_len=p)
        reader.append(ids[:p], planes(slice(p)))
        reader.append(ids[p:], planes(slice(p, None)) if reader.cap else None, decode=True)
        return reader.correct(x, base, head)

    assert "importance" in run(*fit, "--arch", "v32", "--error-importance", "NaN", reject=True)
    for order in (False, True):
        cap = .7 if order else 0
        flag = "--order-gate" if order else "--no-order-gate"
        result = run(*fit, "--arch", "v32", flag, "--rho-cap", cap, "--think-open", 28,
                     "--think-close", 29, "--error-importance", 2.5)
        reader = hook.EPCA(*paths)
        assert result["format"] == reader.meta["format"] == "epca-ecphoric-v32-f32-le-row-major"
        assert result["tensors"] == 33 + order and reader.meta["order_gate"] == order
        report = root / "v32.json"
        calibrated = root / "v32-calibrated.epca"
        run("calibrate", "--cache", cache, "--weights", out, "--exe", TRAINER, "--report", report,
            "--out", calibrated)
        assert calibrated.read_bytes()[128:] == out.read_bytes()[128:]
        check_report(paths, net, doc, json.loads(report.read_text()))
        raw = root / "logits.bin"
        subprocess.run([CUDA_TEST, "--forward", out, egm, lut, cache / "val/sequences.bin",
                        cache / "target_head.bin", raw], check=True)
        cuda = torch.from_numpy(np.fromfile(raw, "<f4")).view_as(base)
        actual = forward(reader)
        torch.testing.assert_close(cuda, actual, atol=1e-5, rtol=2e-5)

        # Strip just the local descriptors and payload, retaining identical P+R tensors.
        data = bytearray(out.read_bytes())
        end = struct.unpack_from("<Q", data, 128 + 28 * 48 + 32)[0]
        struct.pack_into("<8sIII", data, 0, b"EPCAW031", 31, 4096, 28)
        data[128 + 28*48:4096] = bytes(4096 - 128 - 28*48)
        prior = root / "prior.epca"
        prior.write_bytes(data[:end])
        disabled = hook.EPCA(*paths, local_scale=0)
        legacy = forward(hook.EPCA(prior, egm, lut))
        with patch.object(disabled, "_local", side_effect=AssertionError("unexpected local lookup")):
            assert torch.equal(forward(disabled).view(torch.int32), legacy.view(torch.int32))
        assert not torch.equal(actual, legacy)
        if not cap:
            with patch.object(disabled.tables, "gather", side_effect=AssertionError("unexpected gather")):
                disabled.append([7], None, decode=True)
                disabled.correct(x[:1], base[:1], head)

        # An ordinary prompt ending in a live token must use its own suffix,
        # before any decode token is available. Include a barrier and two siblings.
        prompt = [6, 7, 8, 9]
        tree = [10, 11, 12, 13, 14]
        parents, path = [-1, -1, 0, 1, 3], [1, 3, 4]
        prefix = len(prompt)
        zeros = torch.zeros_like(base)
        reader.reset(prompt_len=prefix)
        reader.append(prompt, planes(slice(prefix)))
        saved = reader.snapshot()
        with patch.object(reader.tables, "gather", wraps=reader.tables.gather) as gather:
            reader.correct(x[3:4], zeros[:1], head)
            expected, live, _ = reader.tables.suffixes(prompt, (reader.tables.pad,) * 4)
            assert live[-1] and gather.call_count == 2
            for call in gather.call_args_list:
                np.testing.assert_array_equal(call.args[1], expected[-1:])
        reader.stage([31])
        assert not reader._local(torch.ones(1, 8, 64), torch.tensor([prefix])).any()
        reader.commit(0)
        reader.stage(tree, parents=parents)
        branch = reader.correct(x[4:9], zeros[:5], head)
        reader.commit(0)
        assert reader.snapshot().ids == tuple(prompt)
        selected = [i + prefix for i in path]
        accepted = [tree[i] for i in path]
        reader.stage(accepted)
        linear = reader.correct(x[selected], zeros[:3], head)
        torch.testing.assert_close(branch[path], linear, atol=1e-5, rtol=2e-5)
        reader.commit(3)
        reader.reset(prefix=saved, prompt_len=prefix)
        for i in path:
            reader.append([tree[i]], None, decode=True)
            serial = reader.correct(x[[prefix+i]], zeros[:1], head)
            torch.testing.assert_close(branch[[i]], serial, atol=1e-5, rtol=2e-5)

        reuse = hook.EPCA(*paths, continuation_enabled=True)
        reuse.reset(prompt_len=prefix)
        reuse.append(prompt, planes(slice(prefix)))
        reuse.stage(tree, planes(slice(4, 9)), parents=parents)
        assert torch.equal(branch, reuse.correct(x[4:9], zeros[:5], head))
        reuse.commit(len(path), path)
        assert reuse.frozen_read_limit == reuse.bank_materialized_tokens == prefix
        before = reuse.correct(x[selected], zeros[:3], head)
        reuse.flush_continuation()
        assert reuse.frozen_read_limit == prefix and reuse.bank_materialized_tokens == reuse.committed_tokens
        assert torch.equal(before, reuse.correct(x[selected], zeros[:3], head))
        bank = reuse.snapshot()
        assert bank.ids == tuple(prompt + accepted)
        reuse.reset(prefix=bank, prompt_len=8)
        reuse.append([15], planes([9]))
        reader.reset(prompt_len=8)
        reader.append(prompt + accepted + [15], planes([0, 1, 2, 3, *selected, 9]))
        torch.testing.assert_close(reuse.correct(x[[9]], zeros[:1], head),
                                   reader.correct(x[[9]], zeros[:1], head), atol=1e-5, rtol=2e-5)
        print(f"PASS v3.2 {flag} roundtrip, zero scale, tree, continuation and CUDA/PyTorch logits")


    # Exercise server controls and matching-prefix replay without external model files.
    tokenizer = SimpleNamespace(apply_chat_template=lambda messages, **kw: messages[0]["content"],
                                encode=lambda text, **kw: list(map(int, text.split())),
                                decode=lambda tokens, **kw: " ".join(map(str, tokens)))
    with hook.attach(net, *paths, continuation_enabled=True) as adapter:
        chat = Chat(tokenizer, adapter)
        request = dict(messages=[dict(role="user", content="6 7 8 9")], max_tokens=3)
        chat(dict(request, ds_engram_local_scale=0))
        assert adapter.memory.local_scale == 0 and len(chat.prefix.ids) == 6
        request["messages"][0]["content"] = " ".join(map(str, (*chat.prefix.ids, 10, 11)))
        with patch.object(adapter.memory, "_append", wraps=adapter.memory._append) as append:
            cached = chat(request)
            assert append.call_args_list[0].args[0] == [10, 11]
        assert adapter.memory.local_scale == .5
        chat.prefix = None
        assert chat(request) == cached
    print("PASS server scale override, committed-prefix replay and fresh-prefill parity")


def host_inventory(root):
    """Run with --host-check. No fitted model, CUDA libraries or GPU required."""
    target, donor, _ = files(root)
    tables, bridge, cache = root / "tables", root / "bridge", root / "cache"
    run("extract", "--donor-safetensors", donor, "--out-dir", tables)
    run("bridge", "--donor-model", donor, "--target-model", target, "--out-dir", bridge)
    lut = bridge / "target_to_donor_lut.bin"
    source = root / "split.jsonl"

    def record(ids, split):
        x = [[0.] * H] * (len(ids)-1)
        return dict(input_ids=ids, taps=[x]*3, final_h=x, weights=[1.] * len(x), split=split)

    fit = [record([3, 4, 5, 6, i], "train") for i in (7, 8)]
    locked = [record([9, 10, 11, 12], "cal"), record([13, 14, 15, 16] * 4, "val")]
    contaminated = [record(locked[0]["input_ids"], "train"),
                    record(locked[1]["input_ids"] + [17], "train")]
    dump = ("dump", "--states", "--arm", "v40", "--tap-layers", "0,1,2", "--target-model", target,
            "--bridge", bridge, "--donor-engram", tables, "--special-base", SPECIAL,
            "--corpus", source, "--out-dir", cache)
    out = root / "cues"
    meta = out / "cues_meta.bin"
    extract = ("extract-cues", "--cache", cache, "--lut", lut, "--out-dir", out, "--min-doc-freq", 1)
    for additions in ([], contaminated):
        source.write_text("".join(json.dumps(x)+"\n" for x in fit+additions+locked))
        assert run(*dump)["cal"] == 1
        n = run(*extract)["cue_count"]
        if not additions:
            clean = meta.read_bytes()
        assert meta.read_bytes() == clean
    rows = np.frombuffer(clean, "<u4", offset=88).reshape(n, 5)
    assert set(rows[:, 4]) == {1, 2}
    scores = rows[:, 4] * (rows[:, :4].max(1) + (rows[:, :4] != 2).sum(1)*16384)
    assert (scores[:-1] >= scores[1:]).all()
    rank_file = root / "rank.bin"
    weights = RNG.normal(0, .01, (2, 768, 96)).astype("<f4")
    weights.tofile(rank_file)
    merge = ("merge-shards", "--out-dir", out)
    assert run(*merge, reject=True)
    for rank in range(8):
        run("project-shard", "--rank", rank, "--tables", tables, "--rank-file", rank_file, "--out-dir", out)
    data = Path(run(*merge)["file"]).read_bytes()
    packed = np.frombuffer(data, "<f4", offset=88+20*n).reshape(2, n, 1024)
    assert np.isfinite(packed).all() and np.any(packed[0] != packed[1])
    shard = out / "cue_shard_r4.bin"
    bad = bytearray(shard.read_bytes())
    bad[88] ^= 1
    shard.write_bytes(bad)
    assert "mismatched" in run(*merge, reject=True)
    print("PASS host Fit/Cal/Val isolation, specificity, DF, raw rank files and merge validation")


def pipeline(root, *, single=False):
    target, donor, head = files(root, single=single)
    model = ToyModel(head).eval()
    doc = corpus(root, model)
    tables, bridge, cache = root / "tables", root / "bridge", root / "cache"
    out = root / "model.epca"
    source = donor / "model.safetensors" if single else donor
    run("extract", "--donor-safetensors", source, "--out-dir", tables)
    bridge_args = ("bridge", "--donor-model", donor, "--target-model", target, "--out-dir", bridge)
    info = run(*bridge_args)
    assert info["target_base"] == 29 and info["donor_base"] == 30 and info["native_lookup"]
    assert "canonical base" in run(*bridge_args, "--target-base", "30", reject=True)
    lut = bridge / "target_to_donor_lut.bin"
    data = lut.read_bytes()
    assert data == (bridge / "hy41_to_ds1214_lut.bin").read_bytes()
    assert data[16 * 30:16 * 30 + 2] == bytes((4, 1))
    assert data[16 * 31:16 * 31 + 2] == bytes((0, 2))
    assert (bridge / "anchors.bin").read_bytes()[:8] == b"EPCAANC1"
    dump = ("dump", "--states", "--target-model", target, "--bridge", bridge,
            "--donor-engram", tables, "--out-dir", cache, "--tap-layer", 0, "--special-base", SPECIAL)
    run(*dump, "--corpus", root / "states.jsonl")
    shards = 8 if single else 2
    fit = ("train", "--cache", cache, "--bridge", bridge, "--epochs", 2,
           "--shards", shards, "--out", out)
    meta = run(*fit, "--exe", TRAINER)
    assert meta["tensors"] == 17 and meta["shards"] == shards
    report_file = root / "grid.json"
    calibrated = root / "calibrated.epca"
    args = ("calibrate", "--exe", TRAINER, "--cache", cache / "val",
            "--max-loss-rate", .002, "--report", report_file, "--out", calibrated)
    if single:
        args += ("--shards", 4)
    result = run(*args, "--weights", out)
    report = json.loads(report_file.read_text())
    assert len(report["grid"]) == 64 and result["calibration"]["tokens"] == len(doc["weights"])
    paths = (out, tables / "donor.egm", lut)
    chosen = hook.EPCA(calibrated, *paths[1:])
    assert math.isclose(chosen.alpha, report["alpha"], abs_tol=1e-6)
    assert math.isclose(chosen.tau, report["tau_margin"], abs_tol=1e-6)
    layout = "single, standalone FP16 W_V, tied head" if single else "indexed, fused FP8 W_KV"
    print(f"PASS {layout} -> LUT/anchors -> sequence cache -> train -> calibrate")
    check_report(paths, model, doc, report)
    if single:
        return
    # The quick start uses the default executable path and a report-only sweep.
    default = run("calibrate", "--cache", cache / "val", "--weights", out, "--max-loss-rate", .002)
    assert Path(default["calibration"]["report"]).read_bytes() == report_file.read_bytes()
    check_inplace(paths, model, doc)
    check_hooks(paths, model, doc, "cpu")
    if torch.cuda.is_available():
        check_hooks(paths, model, doc, "cuda")
    bad = root / "invalid.epca"
    raw = bytearray(out.read_bytes())
    raw[160] ^= 1
    bad.write_bytes(raw)
    assert "tensor" in run(*args, "--weights", bad, reject=True)
    try:
        hook.EPCA(bad, *paths[1:])
    except ValueError as error:
        assert "descriptor" in str(error)
    else:
        raise AssertionError("malformed checkpoint accepted")
    print("PASS cross-language descriptor validation")
    previous = out.read_bytes()
    assert "CUDA trainer failed" in run(*fit, "--exe", CLI, reject=True)
    assert "overwrite" in run("calibrate", "--cache", cache / "val", "--weights", out,
                              "--out", out, "--exe", TRAINER, reject=True)
    assert out.read_bytes() == previous and not list(root.rglob("*.part"))
    print("PASS failed training and invalid calibration preserve previous weights")
    pipeline_v31(root, model, target, tables, bridge)
    # A partial re-dump must not mix fresh target weights with old states.
    cached = {file: file.read_bytes() for file in cache.rglob("*") if file.is_file()}
    safetensors(target / "model.safetensors", {"lm_head.weight": ("F32", head * 2)})
    write_json(root / "val_only.jsonl", doc)
    assert "both train and val" in run(*dump, "--corpus", root / "val_only.jsonl", reject=True)
    assert all(path.read_bytes() == data for path, data in cached.items())
    assert not list(root.rglob("*.part"))
    print("PASS interrupted dump preserves the previous sequence cache")


if __name__ == "__main__":
    torch.manual_seed(10)
    torch.set_num_threads(1)
    if sys.argv[1:] == ["--host-check"]:
        with scratch() as temp:
            host_inventory(temp)
        sys.exit(0)
    check_cuda_regressions()
    with scratch() as temp:
        pipeline(temp)
    with scratch() as temp:
        pipeline(temp, single=True)
