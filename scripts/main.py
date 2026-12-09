"""Train the TinyStories transformer with the assignment's starting settings."""

import sys
from pathlib import Path

from scripts import loading_together
from .decoder import decode_stream, load_pkl
from src.bpe import Tokenizer
from argparse import ArgumentParser

import torch

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


TOKEN_BUDGET = 327_680_000
BATCH_SIZE = 8
CONTEXT_LENGTH = 256
TRAINING_STEPS = TOKEN_BUDGET // (BATCH_SIZE * CONTEXT_LENGTH)


def train_llm():
    loading_together.main([
        "--batch-size", str(BATCH_SIZE),
        "--context-length", str(CONTEXT_LENGTH),
        "--num-iterations", str(TRAINING_STEPS),
        "--vocab-size", "10000",
        "--d-model", "512",
        "--d-ff", "1344",
        "--theta", "10000",
        "--num-layers", "4",
        "--num-heads", "16",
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

    input_ids = torch.tensor([tokenizer.encode(prompt)])

    print("Decoding...")

    # if you have more batches then they can't be streamed to the same output window. 
    metrics = {}
    for i, result in decode_stream(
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
    prompt = "I am so sorry I don't want this to happen to you."
    run_llm(prompt)



if __name__ == "__main__":
    main()
