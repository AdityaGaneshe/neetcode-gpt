import torch
import torch.nn as nn
from torchtyping import TensorType

class Solution:
    def generate(self, model, new_chars: int, context: TensorType[int], context_length: int, int_to_char: dict) -> str:
        # 1. Crop context to context_length if it exceeds it: context[:, -context_length:]
        # 2. Run model(context) -> take last position's logits -> apply softmax(dim=-1)
        # 3. Sample next token with torch.multinomial(probs, 1, generator=generator)
        # 4. Append sampled token to context with torch.cat
        # 5. Map token to character using int_to_char and accumulate result
        # Do not alter the fixed code below — it ensures reproducible test output.

        generator = torch.manual_seed(0)
        initial_state = generator.get_state()
        result = []
        for i in range(new_chars):

            # Crop context to the last context_length tokens
            context_cropped = context[:, -context_length:]

            # Forward pass -> logits of shape (1, seq_len, vocab_size)
            logits = model(context_cropped)

            # Take the last position's logits and convert to probabilities
            last_logits = logits[:, -1, :]
            probs = torch.softmax(last_logits, dim=-1)

            # Sample the next token (generator passed for reproducibility)
            next_token = torch.multinomial(probs, 1, generator=generator)

            generator.set_state(initial_state)

            # Append sampled token to context
            context = torch.cat((context, next_token), dim=1)

            # Map token id to character and accumulate
            result.append(int_to_char[next_token.item()])

        return "".join(result)