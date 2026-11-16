import torch
import torch.nn as nn
import torch.nn.functional as F

# The GPT model is provided for you. It returns raw logits (not probabilities).
# You only need to implement the training loop below.

class Solution:
    def train(self, model: nn.Module, data: torch.Tensor, epochs: int, context_length: int, batch_size: int, lr: float) -> float:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        final_loss = None

        for epoch in range(epochs):
            # 1. Seed for reproducible batch sampling
            torch.manual_seed(epoch)

            # 2. Sample random start indices
            ix = torch.randint(0, len(data) - context_length, (batch_size,))

            # 3. Build inputs X and targets Y (Y = X shifted right by 1)
            X = torch.stack([data[i : i + context_length] for i in ix])
            Y = torch.stack([data[i + 1 : i + context_length + 1] for i in ix])

            # 4. Forward pass: (B, T, C)
            logits = model(X)

            # 5. Reshape for cross-entropy
            B, T, C = logits.shape
            logits_flat = logits.view(B * T, C)
            targets_flat = Y.view(B * T)

            # 6. Compute loss
            loss = F.cross_entropy(logits_flat, targets_flat)

            # 7. Backprop and update
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            final_loss = loss.item()

        return round(final_loss, 4)