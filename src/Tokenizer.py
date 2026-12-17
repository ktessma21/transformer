from heapq import heappush, heappop
from itertools import pairwise # note that this could actually be done via zip(), but zip takes two args arr, arr[1:] - they are copies of each other. needs O(N) extra memory

import regex as re

from .config import PAT

# this is a good paper. https://dl.acm.org/doi/pdf/10.1145/3808330

class Tokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        self.vocab = dict(vocab)
        for token in special_tokens or []:
            encoded = token.encode("utf-8")
            if encoded not in self.vocab.values():
                self.vocab[max(self.vocab, default=-1) + 1] = encoded
        vocab = self.vocab
        self.token_to_id = {token: token_id for token_id, token in vocab.items()}
        self.merge_rank = {
                        pair: rank
                        for rank, pair in enumerate(merges)
                    }
        self.special_tokens = sorted(special_tokens or [], key=len, reverse=True)

        self.special_pattern = (
            re.compile(
                "(" + "|".join(re.escape(token) for token in self.special_tokens) + ")"
            )
            if self.special_tokens else None
        )


   

    # Change it to Text first approach. 
    
    def encode(self, text: str) -> list[int]:
        pieces = (
            self.special_pattern.split(text)
            if self.special_pattern else [text]
        )

        token_ids = []

        for piece in pieces:
            if not piece:
                continue

            if piece in self.special_tokens:
                token_ids.append(self.token_to_id[piece.encode("utf-8")])
                continue

            for pretoken in re.findall(PAT, piece):
                token_ids.extend(self.encode_pretoken(pretoken))

        return token_ids


    def encode_pretoken(self, pretoken: str) -> list[int]:
        sequence: list[bytes | None] = [
            bytes([b]) for b in pretoken.encode("utf-8")
        ]
        n = len(sequence)

        if n == 0:
            return []

        prev_idx = [i - 1 for i in range(n)]
        next_idx = [i + 1 for i in range(n)]
        next_idx[-1] = -1

        heap: list[tuple[int, int]] = []

        for i, (left, right) in enumerate(pairwise(sequence)):
            if left is None or right is None:
                continue

            rank = self.merge_rank.get((left, right))
            if rank is not None:
                heappush(heap, (rank, i))

        while heap:
            rank, i = heappop(heap)
            j = next_idx[i]

            if j == -1:
                continue

            left_token = sequence[i]
            right_token = sequence[j]

            if left_token is None or right_token is None:
                continue

            if self.merge_rank.get((left_token, right_token)) != rank:
                continue

            merged_token = left_token + right_token
            sequence[i] = merged_token
            sequence[j] = None

            k = next_idx[j]
            next_idx[i] = k

            if k != -1:
                prev_idx[k] = i

            left = prev_idx[i]

            if left != -1:
                left_token = sequence[left]

                if left_token is not None:
                    new_rank = self.merge_rank.get(
                        (left_token, merged_token)
                    )
                    if new_rank is not None:
                        heappush(heap, (new_rank, left))

            right = next_idx[i]

            if right != -1:
                right_token = sequence[right]

                if right_token is not None:
                    new_rank = self.merge_rank.get(
                        (merged_token, right_token)
                    )
                    if new_rank is not None:
                        heappush(heap, (new_rank, i))

        token_ids = []
        i = 0

        while i != -1:
            token = sequence[i]

            if token is not None:
                token_ids.append(self.token_to_id[token])

            i = next_idx[i]

        return token_ids


   
    def encode_iterable(self, iterable):
        buffer = ""
        max_len = max((len(s) for s in self.special_tokens), default=0)

        for chunk in iterable:
            buffer += chunk

            # Reserve enough characters for a split special token.
            limit = max(0, len(buffer) - max_len + 1)

            # Find special tokens in the full buffer.
            matches = (
                list(self.special_pattern.finditer(buffer))
                if self.special_pattern else []
            )

            # Never cut through a recognized special token.
            for match in matches:
                if match.start() < limit < match.end():
                    limit = match.start()
                    break

            # Keep the last ordinary pretoken unfinished.
            pretokens = list(re.finditer(PAT, buffer[:limit]))

            if not pretokens:
                continue

            safe_end = pretokens[-1].start()

            if safe_end > 0:
                yield from self.encode(buffer[:safe_end])
                buffer = buffer[safe_end:]

        if buffer:
            yield from self.encode(buffer)



    
    def decode(self, token_ids):
        # Reject unknown token IDs.
        if any(i not in self.vocab for i in token_ids):
            raise ValueError("Unknown token ID")

        return b"".join(self.vocab[i] for i in token_ids).decode(
                    "utf-8", errors="replace"
                )
