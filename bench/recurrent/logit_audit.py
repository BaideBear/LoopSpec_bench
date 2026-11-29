"""Untimed target logit and sampling audits for shared SGLang executors."""
from bench.common import digest


class TargetLogitAudit:
    """Associate each target readout with the token path actually visible in KV."""

    def begin(self):
        self.tokens = {}
        self.events = []

    def write(self, slots, tokens):
        self.tokens.update(zip(slots, tokens, strict=True))

    def record(self, request_ids, paths, logits, *, samples=None):
        self.record_prefixes(request_ids, ([self.tokens[slot] for slot in path] for path in paths),
                             logits, samples=samples)

    def record_prefixes(self, request_ids, prefixes, logits, *, samples=None):
        best = logits.argmax(dim=-1).tolist()
        ids = logits.float().argsort(descending=True, stable=True)[:, :4]
        candidates = ids.tolist()
        values = logits.gather(1, ids).float().tolist()
        if samples is None:
            samples = [None] * len(best)
        for request, prefix, token, top_ids, top_values, sample in zip(
            request_ids, prefixes, best, candidates, values, samples, strict=True,
        ):
            event = dict(request_id=request, prefix_tokens=len(prefix), prefix_sha256=digest(prefix),
                         argmax=token, top=list(zip(top_ids, top_values, strict=True)))
            if sample is not None:
                event["sample"] = sample
            self.events.append(event)


def sampled_divergences(requests, ar_tokens, spec_tokens, indices, ar_events, spec_events):
    """Find evidence for the first disagreement, excluding other branch prefixes."""
    output = []
    for request, ar, spec, index in zip(requests, ar_tokens, spec_tokens, indices, strict=True):
        if index is None:
            continue
        prefix_hash = digest((*request.prompt, *ar[:index]))
        draw = request.sampling.draw(index)
        evidence = {}
        for name, events, token in (("ar", ar_events, ar[index]), ("loopfill", spec_events, spec[index])):
            matches = [event for event in events
                       if event["request_id"] == request.request_id and event["prefix_sha256"] == prefix_hash]
            evidence[name] = dict(emitted=token, readouts=matches, emitted_with_expected_draw=any(
                sample["token"] == token and sample["uniform"] == draw.uniform
                and sample["temperature"] == draw.temperature
                for event in matches if (sample := event.get("sample")) is not None
            ))
        output.append(dict(request_id=request.request_id, index=index, prefix_sha256=prefix_hash,
                           expected_draw=dict(temperature=draw.temperature, uniform=draw.uniform), **evidence))
    return output
