"""Common position-indexed Huginn initialization for reproducible comparisons."""
def state_bank(capacity, dimension, std, scale, seed, device, dtype):
    import torch
    generator = torch.Generator(device=device).manual_seed(seed)
    bank = torch.empty((1, capacity, dimension), device=device, dtype=torch.float32)
    if std > 0:
        torch.nn.init.trunc_normal_(bank, mean=0, std=std, a=-3 * std, b=3 * std,
                                   generator=generator)
        bank.mul_(scale)
    else:
        bank.zero_()
    return bank.to(dtype)
