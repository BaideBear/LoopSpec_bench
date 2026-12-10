"""Timing boundaries for first committed token and the remaining completion."""
import json
import time


class FirstTokenSampler:
    def __init__(self, sampler, started):
        self.sampler = sampler
        self.started = started
        self.ttft_seconds = None

    def __getattr__(self, name):
        return getattr(self.sampler, name)

    def __call__(self, *args, **kwargs):
        token = self.sampler(*args, **kwargs)
        # The upstream greedy sampler returns a Python int via .item(), so the
        # selected first token has crossed the GPU/host boundary here.
        if self.ttft_seconds is None:
            self.ttft_seconds = time.perf_counter() - self.started
        return token


def latency_fields(seconds, ttft, tokens, scope):
    if ttft is None or not 0 <= ttft <= seconds:
        raise ValueError(f"Invalid first-token timing: {ttft}, total={seconds}")
    return {"request_seconds": seconds, "ttft_seconds": ttft,
            "tpot_seconds": (seconds - ttft) / (tokens - 1) if tokens > 1 else None,
            "latency_scope": scope,
            "latency_definition": "TTFT=start to first committed token; TPOT=(complete request-TTFT)/(per-sequence output tokens-1)"}


def receive_stream(response, started, expected_tokens):
    """Read SGLang SSE output IDs, accepting cumulative or incremental chunks."""
    tokens, ttft, events, last = [], None, 0, None
    for raw in response:
        line = raw.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        event = json.loads(payload)
        if "error" in event:
            raise RuntimeError(event["error"])
        ids = event.get("output_ids")
        if ids is None:
            raise ValueError("Streaming response lacks output_ids; TTFT cannot be verified")
        count = event.get("meta_info", {}).get("completion_tokens", len(ids))
        if len(ids) == count:
            if tokens and ids[:len(tokens)] != tokens:
                raise ValueError("Committed streaming prefix changed")
            tokens = list(ids)
        elif count == len(tokens) + len(ids):
            tokens.extend(ids)
        else:
            raise ValueError("Streaming output count is inconsistent")
        events += 1
        if tokens and ttft is None:
            ttft = time.perf_counter() - started
        last = event
    seconds = time.perf_counter() - started
    if len(tokens) != expected_tokens:
        raise ValueError(f"Streaming output budget differs: {len(tokens)} != {expected_tokens}")
    if expected_tokens > 1 and events <= 1:
        raise ValueError("Only a final chunk was received; no independently observable TTFT")
    return {"output_ids": tokens, "meta_info": (last or {}).get("meta_info", {}),
            "stream_events": events, **latency_fields(seconds, ttft, len(tokens), "client_streaming")}
