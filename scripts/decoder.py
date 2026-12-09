"""Load the model, data, and training components together."""

import torch
import pickle

from pathlib import Path
from time import perf_counter

from src.bpe import Tokenizer
from src import Transformer_LM
from src.softmax import softmax
from src.data import load_checkpoint


def load_pkl(file_src: Path):
    if not file_src.is_file():
        raise FileNotFoundError()

    with file_src.open(mode="rb") as f:
        return pickle.load(f)


DATA_DIR = Path(__file__).resolve().parents[1] / "data"

vocab = load_pkl(DATA_DIR / "vocab.pkl")
merges = load_pkl(DATA_DIR / "merges.pkl")
tokenizer = Tokenizer(vocab, merges, ["<|endoftext|>"])
stop_token_id = tokenizer.encode("<|endoftext|>")[0]

def top_p(x: torch.Tensor, p, dim = -1):
    # kept_ids = torch.Tensor()
    sorted_probs, sorted_ids = x.sort(dim=dim, descending=True)
    cumulative = sorted_probs.cumsum(dim=-1)
    remove = torch.cat([
        torch.zeros_like(cumulative[..., :1], dtype=torch.bool),
        cumulative[..., :-1] >= p,
    ], dim=-1)

    kept_probs = sorted_probs.masked_fill(remove, 0.0)
    # kept_probs = kept_probs / kept_probs.sum(dim = -1, keepdim = True)
    index = torch.multinomial(kept_probs, num_samples=1)

    return sorted_ids.gather(dim=1, index=index).squeeze(-1)


def generator(
    args,
    *,
    max_token: int,
    temp: float,
    p_val: float,
    input_ids: torch.Tensor,  # [batch_size, sequence_length]
    metrics: dict | None = None,
):
    # For now let's define context length here
    context_length = 256
    model = Transformer_LM(
        d_model=512,
        num_heads=16,
        d_ff=1344,
        theta=10_000.0,
        vocab_size=10_000,
        context_length=context_length,  # 256, already defined above
        num_layers=4,
    )
    _ = load_checkpoint(
        args.model_path, 
        model, 
        map_location="cpu", 
        weights_only=True
    )
    model.eval()
    finished = torch.zeros(input_ids.size(0), dtype=torch.bool, device=input_ids.device) 

    first_step_started = perf_counter()
    prompt = input_ids[:, -context_length:] # max should be [batch_size, context_length]
    pred = model(prompt) # [batch_size, sequence_length, vocab_size]
    # here we need to choose which exact vocab_size is our choice. 

    pred = pred[:, -1, :] # [batch_size, vocab_size]
    pred = softmax(pred, dim = -1, T = temp)
    pred = top_p(pred, p_val)

    pred = pred.masked_fill(finished, stop_token_id)
    finished |= pred.eq(stop_token_id)
    input_ids = torch.cat([input_ids, pred[:, None]], dim=1)
    if metrics is not None:
        metrics["ttft_seconds"] = perf_counter() - first_step_started
    yield pred

    decode_seconds = 0.0
    generated_tokens = 0

    for i in range(max_token - 1):
        step_started = perf_counter()
        # here fix the input size for the context length problem. 
        prompt = input_ids[:, -context_length:] # max should be [batch_size, context_length]
        pred = model(prompt) # [batch_size, sequence_length, vocab_size]
        # here we need to choose which exact vocab_size is our choice. 

        pred = pred[:, -1, :] # [batch_size, vocab_size]
        pred = softmax(pred, dim = -1, T = temp)
        pred = top_p(pred, p_val)

        pred = pred.masked_fill(finished, stop_token_id)
        finished |= pred.eq(stop_token_id)
        input_ids = torch.cat([input_ids, pred[:, None]], dim=1)
        if metrics is not None:
            decode_seconds += perf_counter() - step_started
            generated_tokens += (pred != stop_token_id).sum().item()
        yield pred

        if finished.all():
            break

    if metrics is not None:
        metrics["tokens_per_second"] = (
            generated_tokens / decode_seconds if decode_seconds else None
        )

def decode_stream(args,
                    *,
                    max_token: int,
                    temp: float,
                    p_val: float,
                    input_ids: torch.Tensor,
                    metrics: dict | None = None):

    buffers = [bytearray() for _ in range(input_ids.shape[0])]

    for pred in generator(
        args, 
        max_token=max_token, 
        temp=temp, 
        p_val=p_val, 
        input_ids=input_ids,
        metrics=metrics,
    ):

        for i, token_id in enumerate(pred.tolist()):
            if token_id == stop_token_id:
                continue 

            buffers[i].extend(tokenizer.vocab[token_id])

            # here do the tokenizer.decode()
            try:
                res = buffers[i].decode("utf-8")
            except UnicodeDecodeError as error:
                if error.reason == "unexpected end of data":
                    continue
                raise

            buffers[i].clear()
            yield i, res
        # shrink the buffer. 
    
