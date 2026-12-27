"""Offline Transformers integration test with a randomly initialized, tiny Llama."""
import json
import struct
import sys
from http.client import HTTPConnection
from threading import Thread

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from pipeline import H, ROOT, SPECIAL, TRAINER, files, hook, run, scratch
from serve_epca import Chat, server


def model_files(target, path):
    tok = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer.from_file(str(target / "tokenizer.json")),
        bos_token="<start>", eos_token="<end>", pad_token="<pad>",
    )
    tok.chat_template = ("{% for message in messages %}{{ message['content'] }}"
                         "{% endfor %}{% if add_generation_prompt %}a{% endif %}")
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=len(tok), hidden_size=H, intermediate_size=96,
        num_attention_heads=4, num_key_value_heads=4, num_hidden_layers=3,
        bos_token_id=0, eos_token_id=1, pad_token_id=2, tie_word_embeddings=False,
    )).eval()
    model.save_pretrained(path)
    tok.save_pretrained(path)
    return model, tok


@torch.inference_mode()
def check_capture(cache, model, tokenizer, document):
    raw = (cache / "sequences.bin").read_bytes()
    size, prompt = struct.unpack_from("<II", raw, 56)
    ids = tokenizer.encode(document["text"], add_special_tokens=False)
    assert size == len(ids) and prompt == 0
    assert struct.unpack_from(f"<{size}I", raw, 64) == tuple(ids)
    offset = 64 + 4 * (size + size - 1)
    planes = np.frombuffer(raw, dtype="<f4", offset=offset).reshape(2, size - 1, H)
    out = model(input_ids=torch.tensor([ids[:-1]]), use_cache=False, output_hidden_states=True)
    np.testing.assert_array_equal(planes[0], out.hidden_states[0][0].numpy())
    np.testing.assert_allclose(planes[1], out.hidden_states[-1][0].numpy(), atol=2e-6, rtol=1e-5)
    print("PASS Transformers state capture matches layer entry and pre-head states")


def check_http(root, tokenizer, adapter):
    suite = root / "cases.jsonl"
    suite.write_text(json.dumps({"id": "a", "prompt": "graph", "expected": "tree"}), encoding="utf8")
    with server(Chat(tokenizer, adapter), port=0) as endpoint:
        thread = Thread(target=endpoint.serve_forever, daemon=True)
        thread.start()
        try:
            port = endpoint.server_port
            client = HTTPConnection("127.0.0.1", port, timeout=10)
            client.request("POST", "/v1/chat/completions",
                           json.dumps({"ds_engram": False, "ds_engram_alpha": 1}))
            response = client.getresponse()
            assert response.status == 400 and b"donor controls" in response.read()
            client.close()
            results = []
            for arm, strength in (("base", 0), ("shuffled", 1), ("real", 1)):
                path = root / (arm + ".json")
                extra = ["--shuffle"] if arm == "shuffled" else []
                run("eval", "--suite", suite, "--url", f"http://127.0.0.1:{port}",
                    "--alpha", strength, "--max-tokens", 3, "--out", path, *extra)
                assert adapter.memory.namespace == arm
                results.append(path)
            comparison = run("compare", *results)
            for arm in ("base", "shuffled", "epca"):
                stats = comparison[arm]
                assert stats["total"] == stats["completed"] + stats["truncated"] == 1
                assert 0 < stats["completion_tokens"]["total"] <= 3
        finally:
            endpoint.shutdown()
            thread.join()
    print("PASS three-arm CLI evaluation through the local Transformers endpoint")


def smoke(root):
    fixture, donor, _ = files(root)
    target, tables, bridge = root / "llama", root / "tables", root / "bridge"
    model, tok = model_files(fixture, target)
    cache, out = root / "cache", root / "llama.epca"
    run("extract", "--donor-safetensors", donor, "--out-dir", tables)
    run("bridge", "--donor-model", donor, "--target-model", target, "--out-dir", bridge)
    docs = [{"split": "train", "text": "binarysearchtree"},
            {"split": "val", "text": "quicksort"}]
    corpus = root / "text.jsonl"
    corpus.write_text("".join(json.dumps(d) + "\n" for d in docs), encoding="utf8")
    run("dump", "--target-model", target, "--bridge", bridge, "--donor-engram", tables,
        "--corpus", corpus, "--out-dir", cache, "--tap-layer", 0, "--special-base", SPECIAL,
        "--hook", ROOT / "scripts/vllm_epca_hook.py", "--python", sys.executable, "--device", "cpu")
    check_capture(cache, model, tok, docs[0])
    run("train", "--exe", TRAINER, "--cache", cache, "--bridge", bridge, "--epochs", 1,
        "--out", out)
    paths = (out, tables / "donor.egm", bridge / "target_to_donor_lut.bin")
    ids = torch.tensor([tok.encode("sort", add_special_tokens=False)])
    options = dict(min_new_tokens=3, max_new_tokens=3, do_sample=False)
    expected = model.generate(input_ids=ids, **options)
    with hook.attach(model, *paths, alpha=0) as adapter:
        assert torch.equal(adapter.generate(ids, **options), expected)
        for shuffle in (True, False):
            adapter.reset(alpha=1, shuffle=shuffle)
            generated = adapter.generate(ids, **options)
            assert generated.shape == expected.shape
            assert adapter.snapshot().ids == tuple(ids[0].tolist())
            assert adapter.memory.length == ids.shape[1] + 2
            assert "prepare_inputs_for_generation" not in vars(model)
        with torch.inference_mode():
            adapter.reset(alpha=1, shuffle=False)
            prefix = adapter(ids[:, :2], use_cache=True)
            snap = adapter.snapshot()
            adapter.reset(alpha=hook.RECALL_BOOST, prefix=snap)
            resumed = adapter(ids[:, 2:], use_cache=True, past_key_values=prefix.past_key_values)
            adapter.reset(alpha=hook.RECALL_BOOST)
            fresh = adapter(ids, use_cache=True)
            torch.testing.assert_close(resumed.logits, fresh.logits[:, 2:], atol=2e-6, rtol=1e-5)
            print("PASS daily to boost with a shared Transformers KV prefix and bank")
    assert torch.equal(model.generate(input_ids=ids, **options), expected)
    print("PASS Transformers generate, prompt freeze, disabled parity and hook removal")
    with hook.attach(model, *paths) as adapter:
        check_http(root, tok, adapter)

    multi = root / "three"
    run("dump", "--target-model", target, "--bridge", bridge, "--donor-engram", tables,
        "--corpus", corpus, "--out-dir", multi, "--arch", "v31", "--tap-layers", "0,1,2",
        "--special-base", SPECIAL, "--hook", ROOT / "scripts/vllm_epca_hook.py",
        "--python", sys.executable, "--device", "cpu")
    raw = (multi / "sequences.bin").read_bytes()
    n = struct.unpack_from("<I", raw, 56)[0] - 1
    planes = np.frombuffer(raw, "<f4", offset=64+4*(2*n+1)).reshape(4,n,H)
    with torch.inference_mode():
        tokens = torch.tensor([tok.encode(docs[0]["text"], add_special_tokens=False)[:-1]])
        states = model(input_ids=tokens, use_cache=False, output_hidden_states=True).hidden_states
        for plane, state in zip(planes, states, strict=True):
            np.testing.assert_allclose(plane, state[0].numpy(), atol=2e-6, rtol=1e-5)
    run("train", "--exe", TRAINER, "--cache", multi, "--bridge", bridge, "--epochs", 1,
        "--out", multi / "model.epca")
    with hook.attach(model, multi / "model.epca", *paths[1:]) as adapter:
        assert adapter.generate(ids, **options).shape == expected.shape
        assert adapter.memory.meta["layers"] == (0, 1, 2)
    print("PASS Transformers v3.1 layer entry capture and generation")


if __name__ == "__main__":
    torch.manual_seed(123)
    torch.set_num_threads(1)
    with scratch() as temp:
        smoke(temp)
