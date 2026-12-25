"""Load the model, data, and training components together."""

import torch
import pickle

from pathlib import Path
from time import perf_counter

from src.Tokenizer import Tokenizer
from src import Transformer_LM
from src.softmax import softmax
from src.data import load_checkpoint
from scripts.model_config import MODEL_CONFIG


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


def synchronized_time(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def prefill(model, input_ids, context_length, temp, p_val, finished, past_kv, metrics=None):
    if metrics is not None:
        first_step_started = synchronized_time(input_ids.device)
    prompt = input_ids[:, -context_length:]
    logits = model(prompt, past_kv)[:, -1, :]
    pred = top_p(softmax(logits, dim=-1, T=temp), p_val)
    pred = pred.masked_fill(finished, stop_token_id)
    finished |= pred.eq(stop_token_id)
    input_ids = torch.cat([input_ids, pred[:, None]], dim=1)
    if metrics is not None:
        metrics["ttft_seconds"] = synchronized_time(input_ids.device) - first_step_started
    return pred, input_ids


def decode(model, input_ids, context_length, temp, p_val, finished, steps, past_kv, metrics=None):
    decode_seconds = 0.0
    if metrics is not None:
        counts = [0] * input_ids.size(0)
        active_seconds = [0.0] * input_ids.size(0)
        done = finished.tolist()

    for _ in range(steps):
        if metrics is not None:
            step_started = synchronized_time(input_ids.device)
        prompt = input_ids[:, -1:]
        logits = model(prompt, past_kv)[:, -1, :]
        pred = top_p(softmax(logits, dim=-1, T=temp), p_val)
        pred = pred.masked_fill(finished, stop_token_id)
        finished |= pred.eq(stop_token_id)
        input_ids = torch.cat([input_ids, pred[:, None]], dim=1)
        if metrics is not None:
            elapsed = synchronized_time(input_ids.device) - step_started
            decode_seconds += elapsed
            for i, token in enumerate(pred.tolist()):
                if not done[i]:
                    active_seconds[i] += elapsed
                    done[i] = token == stop_token_id
                    if not done[i]:
                        counts[i] += 1
        yield pred

        if finished.all():
            break

    if metrics is not None:
        metrics["tokens_per_second"] = (
            sum(counts) / decode_seconds if decode_seconds else None
        )
        metrics["per_sequence_tps"] = [
            count / seconds if seconds else None
            for count, seconds in zip(counts, active_seconds)
        ]


@torch.inference_mode()
def generator(
    args,
    *,
    max_token: int,
    temp: float,
    p_val: float,
    input_ids: torch.Tensor,  # [batch_size, sequence_length]
    metrics: dict | None = None,
):
    context_length = MODEL_CONFIG["context_length"]
    model = Transformer_LM(**MODEL_CONFIG)
    _ = load_checkpoint(
        args.model_path, 
        model, 
        map_location="cpu", 
        weights_only=True
    )
    model.eval()
    model.to(input_ids.device)
    def run(input_ids, metrics):
        finished = torch.zeros(input_ids.size(0), dtype=torch.bool, device=input_ids.device)

        past_kv = []
        for _ in range(MODEL_CONFIG["num_layers"]):
            shape = (input_ids.shape[0], context_length, MODEL_CONFIG["d_model"])
            past_kv.append((torch.empty(shape, device=input_ids.device), torch.empty(shape, device=input_ids.device), 0)) # (past_K, past_V, cache_len)

        pred, input_ids = prefill(
            model, input_ids, context_length, temp, p_val, finished, past_kv, metrics
        )
        yield pred

        yield from decode(
            model, input_ids, context_length, temp, p_val, finished, max_token - 1, past_kv, metrics
        )

    if metrics is not None:
        for _ in range(2):
            for _ in run(input_ids, None):
                pass

    yield from run(input_ids, metrics)


def stream_text(args,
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
    
