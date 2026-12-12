"""Single-sequence KV storage for full-attention Transformers decoders."""

import torch
from transformers.cache_utils import Cache, DynamicLayer


class Buffer:
    """A growable tensor of shape (batch, head, time, channel)."""

    def __init__(self, compact: bool):
        self.compact = compact
        self.data = None
        self.scales = None

    def write(self, x, start, capacity):
        dtype = x.dtype
        # A high generation limit should not preallocate the whole window for a short turn.
        used = start + x.size(-2)
        if self.data is None or self.data.size(-2) < used:
            capacity = min(capacity, max(512, used, start * 2))
            shape = (*x.shape[:-2], capacity, x.size(-1))
            storage = x.new_empty(shape, dtype=torch.int8 if self.compact else x.dtype)
            if start:
                storage[..., :start, :].copy_(self.data[..., :start, :])
            self.data = storage
            if self.compact:
                scales = x.new_empty((*shape[:-1], 1), dtype=torch.float32)
                if start:
                    scales[..., :start, :].copy_(self.scales[..., :start, :])
                self.scales = scales

        end = start + x.size(-2)
        if self.compact:
            # One scale per head and token. Compute in FP32 even for very small FP16 keys.
            xf = x.float()
            scale = xf.abs().amax(-1, keepdim=True).clamp_min_(1e-12).div_(127)
            self.scales[..., start:end, :].copy_(scale)
            x = (xf / scale).round_().clamp_(-127, 127)
        self.data[..., start:end, :].copy_(x)
        used = self.data[..., :end, :]
        if self.compact:
            # Materialize only the active layer for SDPA, never a second model-wide cache.
            return (used * self.scales[..., :end, :]).to(dtype=dtype)
        return used

    @property
    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in (self.data, self.scales) if t is not None)


class Layer(DynamicLayer):
    """Expose live views to attention while retaining capacity across decoding steps."""

    def __init__(self, compact):
        super().__init__()
        self.k, self.v = Buffer(compact), Buffer(compact)
        self.length = self.capacity = 0

    def get_seq_length(self):
        return self.length

    def crop(self, max_length):
        if max_length < 0:
            max_length += self.length
        self.length = min(self.length, max(0, max_length))

    def reset(self):
        self.length = 0

    def update(self, key_states, value_states, cache_kwargs=None):
        stop = self.length + key_states.size(-2)
        if stop > self.capacity:
            raise ValueError("KV capacity exceeded")
        k = self.k.write(key_states, self.length, self.capacity)
        v = self.v.write(value_states, self.length, self.capacity)
        self.length = stop
        self.is_initialized = True
        return k, v


class SessionCache(Cache):
    def __init__(self, depth: int, compact: bool):
        super().__init__(layers=[Layer(compact) for _ in range(depth)])
        self.tokens = []

    def prepare(self, prompt: list[int], capacity: int) -> int:
        # Replay the final prompt token for its logits, including on an exact match.
        keep = 0
        for old, new in zip(self.tokens, prompt[:-1]):
            if old != new:
                break
            keep += 1
        for layer in self.layers:
            layer.crop(keep)
            layer.capacity = capacity
        self.tokens = prompt[:keep]
        return keep

    @property
    def nbytes(self):
        return sum(layer.k.nbytes + layer.v.nbytes for layer in self.layers)
