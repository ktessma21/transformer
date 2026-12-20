"""Train the TinyStories transformer with the assignment's starting settings."""

import sys
from pathlib import Path

from scripts import loading_together
from scripts.model_config import MODEL_CONFIG
from .decoder import load_pkl, stream_text
from src.Tokenizer import Tokenizer
from argparse import ArgumentParser

import torch

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


TOKEN_BUDGET = 327_680_000
BATCH_SIZE = 8
CONTEXT_LENGTH = MODEL_CONFIG["context_length"]
TRAINING_STEPS = TOKEN_BUDGET // (BATCH_SIZE * CONTEXT_LENGTH)


def train_llm():
    model_args = []
    for name, value in MODEL_CONFIG.items():
        model_args.extend(["--" + name.replace("_", "-"), str(value)])
    loading_together.main([
        *model_args,
        "--batch-size", str(BATCH_SIZE),
        "--num-iterations", str(TRAINING_STEPS),
        "--device", "mps",
        "--log-src", "logs/tinystories.jsonl",
        *sys.argv[1:],
    ])

def run_llm(prompt: str, max_token: int = 100, temp: float = 1.0, p_val: float = 0.85):
    parser = ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    args = parser.parse_args()

    vocab = load_pkl(DATA_DIR / "vocab.pkl")
    merges = load_pkl(DATA_DIR / "merges.pkl")

    tokenizer = Tokenizer(vocab, merges, ["<|endoftext|>"])

    device = (
        "cuda" if torch.cuda.is_available() else
        "mps" if torch.backends.mps.is_available() else
        "cpu"
    )

    input_ids = torch.tensor([tokenizer.encode(prompt)], device=device)

    print("Decoding...")

    # if you have more batches then they can't be streamed to the same output window. 
    metrics = {}
    for i, result in stream_text(
        args, max_token=max_token, temp=temp, p_val=p_val, input_ids=input_ids, metrics=metrics
    ):
        print(result, end="", flush=True)

    print()
    print(f"TTFT = {metrics['ttft_seconds']:.6f} s")
    tokens_per_second = metrics["tokens_per_second"]
    if tokens_per_second is None:
        print("TPS = unavailable (no steps after the first token)")
    else:
        print(f"TPS = {tokens_per_second:.2f} tokens/s")



def main():
    prompt = "there is a lion and a fox in the forest. but they are very sad. No roaring"
    run_llm(prompt)



if __name__ == "__main__":
    main()
