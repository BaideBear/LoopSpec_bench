"""Clairvoyant chunk sizes for one long prompt. Only for the offline control."""


def oracle_chunks(verify, prompt, front_room, deep_room, relax):
    # Minimize one of the two caps at the fixed other cap. One prompt
    # sequence needs a positive width in every round in this benchmark.
    if relax not in {"front", "deep"} or not verify or prompt < len(verify):
        raise ValueError("invalid geometry")
    if relax == "front" and sum(deep_room - x for x in verify) < prompt:
        return None
    if relax == "deep" and front_room * len(verify) < prompt:
        return None
    low, high = 1, prompt + max(verify)

    def room(t):
        f, d = (t, deep_room) if relax == "front" else (front_room, t)
        return [min(f, d - v) for v in verify]

    if min(room(high)) < 1:
        return None
    while low < high:
        cap = (low + high) // 2
        widths = room(cap)
        if min(widths) >= 1 and sum(widths) >= prompt:
            high = cap
        else:
            low = cap + 1
    widths = room(low)
    # Equalize when several plans share this minimum cap.
    while sum(widths) > prompt:
        i = max(range(len(widths)), key=widths.__getitem__)
        widths[i] -= 1
    assert min(widths) > 0 and sum(widths) == prompt
    return widths
