"""Train the TinyStories transformer with the assignment's starting settings."""

import sys
from contextlib import ExitStack
from pathlib import Path

from scripts import loading_together
from scripts.model_config import MODEL_CONFIG
from src.decoder import load_pkl, stream_text
from src.Tokenizer import Tokenizer
from argparse import ArgumentParser

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]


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

def run_llm(max_token: int = 100, temp: float = 1.0, p_val: float = 0.85):
    parser = ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--max_prompts", type=int, default=0)
    parser.add_argument("--device", type=str)
    args = parser.parse_args()

    vocab = load_pkl(ROOT_DIR / "data" / "vocab.pkl")
    merges = load_pkl(ROOT_DIR / "data" / "merges.pkl")

    tokenizer = Tokenizer(vocab, merges, ["<|endoftext|>"])

    device = (
        args.device if args.device else
        "cuda" if torch.cuda.is_available() else
        "mps" if torch.backends.mps.is_available() else
        "cpu"
    )

    prompts = sorted((ROOT_DIR / "prompts").glob("*.txt"))[:args.max_prompts if args.max_prompts > 0 else None]
    if not prompts:
        raise ValueError("Add a .txt file to prompts/")
    encoded = [tokenizer.encode(path.read_text(encoding="utf-8")) for path in prompts]
    length = max(map(len, encoded))
    pad_id = tokenizer.token_to_id[b"<|endoftext|>"]
    input_ids = torch.tensor(
        [[pad_id] * (length - len(ids)) + ids for ids in encoded], device=device
    )

    print("Running two warm-ups, then benchmarking... on device:", device)
    metrics = {}
    with ExitStack() as stack:
        outputs = [
            stack.enter_context((ROOT_DIR / "outputs" / f"out_{i}.txt").open("w", encoding="utf-8"))
            for i in range(len(prompts))
        ]
        for i, result in stream_text(
            args, max_token=max_token, temp=temp, p_val=p_val, input_ids=input_ids, metrics=metrics
        ):
            outputs[i].write(result)
            outputs[i].flush()

    print(f"TTFT = {metrics['ttft_seconds']:.6f} s")
    tokens_per_second = metrics["tokens_per_second"]
    if tokens_per_second is None:
        print("Aggregate and per-sequence TPS unavailable (no decode steps)")
    else:
        print(f"Aggregate TPS = {tokens_per_second:.2f} tokens/s")
        rates = [rate for rate in metrics["per_sequence_tps"] if rate is not None]
        if rates:
            print(f"Mean per-sequence TPS = {sum(rates) / len(rates):.2f} tokens/s")
        else:
            print("Mean per-sequence TPS unavailable (all prompts finished at prefill)")



def main():
    run_llm()


if __name__ == "__main__":
    main()
