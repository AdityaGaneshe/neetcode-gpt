import torch
import torch.nn as nn
from typing import Tuple, Optional


class KVCache:
    def __init__(self):
        self.cache_k: Optional[torch.Tensor] = None  # (batch, seq_len, model_dim)
        self.cache_v: Optional[torch.Tensor] = None

    def update(self, new_k: torch.Tensor, new_v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # First call: initialize the cache with the given tensors
        if self.cache_k is None:
            self.cache_k = new_k
            self.cache_v = new_v
        else:
            # Append along the sequence dimension (dim=1)
            self.cache_k = torch.cat([self.cache_k, new_k], dim=1)
            self.cache_v = torch.cat([self.cache_v, new_v], dim=1)
        return self.cache_k, self.cache_v

    def clear(self):
        self.cache_k = None
        self.cache_v = None


class CachedAttention(nn.Module):
    def __init__(self, model_dim: int):
        super().__init__()
        torch.manual_seed(0)
        self.model_dim = model_dim
        self.q_proj = nn.Linear(model_dim, model_dim, bias=False)
        self.k_proj = nn.Linear(model_dim, model_dim, bias=False)
        self.v_proj = nn.Linear(model_dim, model_dim, bias=False)

    def forward(self, x: torch.Tensor, kv_cache: Optional[KVCache] = None) -> Tuple[torch.Tensor, KVCache]:
        # 1. Project x into Q, K, V
        q = self.q_proj(x)   # (batch, new_len, d)
        k = self.k_proj(x)   # (batch, new_len, d)
        v = self.v_proj(x)   # (batch, new_len, d)

        # 2. Create a new cache if none was given
        if kv_cache is None:
            kv_cache = KVCache()

        # Number of tokens already cached BEFORE this update
        past_len = 0 if kv_cache.cache_k is None else kv_cache.cache_k.size(1)

        # 3. Update the cache; get full K, V
        full_k, full_v = kv_cache.update(k, v)   # (batch, total_len, d)

        new_len = q.size(1)
        total_len = full_k.size(1)

        # 4. Scaled dot-product attention against the full cache
        scores = q @ full_k.transpose(-2, -1) / (self.model_dim ** 0.5)  # (batch, new_len, total_len)

        # 5. Causal mask offset by past_len:
        # query i (absolute position past_len + i) may attend to key j iff j <= past_len + i
        q_pos = torch.arange(new_len, device=x.device).unsqueeze(1) + past_len   # (new_len, 1)
        k_pos = torch.arange(total_len, device=x.device).unsqueeze(0)            # (1, total_len)
        mask = k_pos > q_pos                                                     # True = blocked
        scores = scores.masked_fill(mask, float('-inf'))

        weights = torch.softmax(scores, dim=-1)
        output = weights @ full_v   # (batch, new_len, d)

        # 6. Return rounded output and the cache
        return torch.round(output * 10000) / 10000, kv_cache