"""Architecture used for the TinyStories checkpoint."""

MODEL_CONFIG = {
    "d_model": 512,
    "num_heads": 16,
    "d_ff": 1344,
    "theta": 10_000.0,
    "vocab_size": 10_000,
    "context_length": 256,
    "num_layers": 4,
}
