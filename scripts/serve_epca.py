"""Single-request, loopback-only Transformers endpoint for engram-graft eval.

This intentionally implements just the non-streaming greedy chat subset.
Each request starts with fresh backbone KV. Optional EPCA reuse is single-user.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

import torch

from vllm_epca_hook import attach


def controls(request, default_alpha):
    enabled = request.get("ds_engram", True)
    shuffle = request.get("ds_engram_shuffle", False)
    alpha = request.get("ds_engram_alpha", default_alpha if enabled else 0)
    if (type(enabled) is not bool or type(shuffle) is not bool
            or type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha < 0
            or (not enabled and alpha > 0) or (shuffle and alpha == 0)):
        raise ValueError("incompatible donor controls")
    return float(alpha), shuffle


class Chat:
    def __init__(self, tokenizer, adapter, name="default"):
        self.tokenizer, self.adapter, self.name = tokenizer, adapter, name
        self.default_alpha = adapter.memory.meta["alpha"]
        self.local_scale = adapter.memory.local_scale
        self.prefix = None

    @torch.inference_mode()
    def __call__(self, request):
        if not isinstance(request, dict) or request.get("model", self.name) != self.name:
            raise ValueError("expected an object with the served model ID")
        if (request.get("stream") or request.get("n", 1) != 1 or request.get("temperature", 0) != 0
                or request.get("top_p", 1) != 1 or request.get("tools") or request.get("stop")):
            raise ValueError("only single greedy non-streaming text completions are supported")
        alpha, shuffle = controls(request, self.default_alpha)
        limit, messages = request.get("max_tokens", 4096), request.get("messages")
        if type(limit) is not int or not 1 <= limit <= 131072:
            raise ValueError("invalid max_tokens")
        if (not isinstance(messages, list) or not messages
                or any(not isinstance(m, dict) or not isinstance(m.get("role"), str)
                       or not isinstance(m.get("content"), str) for m in messages)):
            raise ValueError("messages must contain text")
        effort = request.get("reasoning_effort")
        extra = {} if effort is None else {"reasoning_effort": effort, "enable_thinking": effort != "none"}
        tok, model = self.tokenizer, self.adapter.model
        prompt = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **extra)
        ids = tok.encode(prompt, add_special_tokens=False)
        config = getattr(model.config, "text_config", model.config)
        context = getattr(config, "max_position_embeddings", None)
        if not ids or (context and len(ids) + limit > context):
            raise ValueError("empty prompt or request exceeds model context")
        x = torch.tensor([ids], device=model.get_input_embeddings().weight.device)
        scale = request.get("ds_engram_local_scale", request.get("local_scale", self.local_scale))
        self.adapter.reset(alpha=alpha, shuffle=shuffle, local_scale=scale)
        output = self.adapter.generate(x, epca_prefix=self.prefix, attention_mask=torch.ones_like(x), do_sample=False,
                                       num_beams=1, max_new_tokens=limit, return_dict_in_generate=False)
        if self.adapter.memory.continuation_enabled and alpha:
            self.adapter.flush_continuation()
            self.prefix = self.adapter.snapshot()
        tokens = output[0, len(ids):].tolist()
        eos = model.generation_config.eos_token_id
        stop = bool(tokens) and tokens[-1] in (eos if isinstance(eos, list) else [eos])
        text = tok.decode(tokens[:-1] if stop else tokens, skip_special_tokens=False,
                          clean_up_tokenization_spaces=False)
        if prompt.rstrip().endswith("<think>") and not text.lstrip().startswith("<think>"):
            text = "<think>" + text
        choice = {"index": 0, "message": {"role": "assistant", "content": text},
                  "finish_reason": "stop" if stop or len(tokens) < limit else "length"}
        usage = {"prompt_tokens": len(ids), "completion_tokens": len(tokens),
                 "total_tokens": len(ids) + len(tokens)}
        return {"object": "chat.completion", "model": self.name, "choices": [choice], "usage": usage}


def server(chat, port=8000):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, data):
            encoded = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self.reply(404, {"error": "unknown endpoint"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1024 * 1024:
                    raise ValueError("request size must be 1 byte to 1 MiB")
                result = self.server.chat(json.loads(self.rfile.read(length)))
            except (TypeError, ValueError, OverflowError) as err:
                return self.reply(400, {"error": str(err)})
            except Exception as err:
                print(f"generation failed ({type(err).__name__})", file=sys.stderr)
                return self.reply(500, {"error": "generation failed"})
            self.reply(200, result)

    endpoint = HTTPServer(("127.0.0.1", port), Handler)
    endpoint.chat = chat
    return endpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("target-model", "weights", "egm", "lut"):
        parser.add_argument("--" + path, required=True)
    parser.add_argument("--model", default="default", help="served model ID")
    parser.add_argument("--local-scale", type=float, default=.5)
    parser.add_argument("--continuation-enabled", action="store_true",
                        help="reuse the last matching EPCA prefix (single user only)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    options = dict(local_files_only=True, trust_remote_code=args.trust_remote_code)
    tokenizer = AutoTokenizer.from_pretrained(args.target_model, **options)
    if not tokenizer.chat_template:
        parser.error("expected a tokenizer with a chat template")
    model = AutoModelForCausalLM.from_pretrained(
        args.target_model, torch_dtype="auto", device_map=args.device, **options
    ).eval()
    with attach(model, args.weights, args.egm, args.lut, local_scale=args.local_scale,
                continuation_enabled=args.continuation_enabled) as adapter:
        with server(Chat(tokenizer, adapter, args.model), args.port) as endpoint:
            print(f"Listening at http://127.0.0.1:{endpoint.server_port}/v1", flush=True)
            try:
                endpoint.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
