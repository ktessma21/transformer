from collections import Counter, defaultdict
import regex as re
from pathlib import Path
from time import perf_counter
import os

from .config import PAT



#############################################################
# 1. Select the most frequent adjacent pair
#############################################################   
def find_max_pair_token(pair_to_frequencies):
    return max(
        pair_to_frequencies,
        key=lambda pair: (pair_to_frequencies[pair], pair), # first frequency, then lexographical ordering
        default=None,
    )

#############################################################
# 2. Remove affected sequences and subtract their pair counts
#############################################################
# Example: Removing both copies of (b"a", b"a", b"a") subtracts all four matches.
def remove_old(sequences, pair_to_sequences, pair_to_frequencies, affected_sequences):

    for sequence, freq in affected_sequences.items():

        for pair in zip(sequence, sequence[1:]):
            pair_to_frequencies[pair] -= freq
            pair_to_sequences[pair].discard(sequence)

            if pair_to_frequencies[pair] == 0:
                del pair_to_frequencies[pair]

            if not pair_to_sequences[pair]:
                del pair_to_sequences[pair]

        del sequences[sequence]

#############################################################
# 3. Merge matching neighbors and count the resulting sequences
#############################################################
# Example: Merging left to right turns (b"a", b"a", b"a") into (b"aa", b"a"), still counted twice.
def build_new(merged_pair, affected_sequences, sequences):
    new_sequences = Counter()

    for sequence, freq in affected_sequences.items():
        new_sequence = []
        i = 0

        while i < len(sequence):
            if (
                i + 1 < len(sequence)
                and (sequence[i], sequence[i + 1]) == merged_pair
            ):
                new_sequence.append(sequence[i] + sequence[i + 1])
                i += 2
            else:
                new_sequence.append(sequence[i])
                i += 1

        new_sequences[tuple(new_sequence)] += freq

    sequences.update(new_sequences)
    return new_sequences


#############################################################
# 4. Index adjacent pairs in the replacement sequences
#############################################################
# Example: The two replacement sequences contribute 2 to the frequency of (b"aa", b"a").
def add_new_pairs(new_sequences, pair_to_sequences, pair_to_frequencies):
    for sequence, freq in new_sequences.items():
        for pair in zip(sequence, sequence[1:]):
            pair_to_sequences[pair].add(sequence)
            pair_to_frequencies[pair] += freq

            
    
            
#############################################################
# 5. Update the sequence and pair counts for one merge
#############################################################
# Example: After this merge, the pair counts change from {(b"a", b"a"): 4} to {(b"aa", b"a"): 2}.
# remove old, build new and add new  
def update_pair_state(
    merged_pair, sequences, pair_to_sequences, pair_to_frequencies
):
    affected_sequences = {
        sequence: sequences[sequence]
        for sequence in pair_to_sequences[merged_pair]
    }

    # 1. Remove old sequences and their pair contributions.
    remove_old(
       sequences, pair_to_sequences, pair_to_frequencies, affected_sequences
    )

    # 2. Build replacement sequences, preserving their frequencies.
    new_sequences = build_new(
        merged_pair, affected_sequences, sequences
    )

    # 3. Register the new neighboring pairs and their frequencies.
    add_new_pairs(
        new_sequences, pair_to_sequences, pair_to_frequencies
    )

#############################################################
# function used for parallel processing. it will be used in the pretokenization step. 
#############################################################
def count_chunk(chunk):
    counts = Counter()
    for text in chunk:
        counts.update(re.findall(PAT, text))
    return counts

def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str] | None = None,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:

    #############################################################
    # 1. Read the training corpus
    #############################################################
    start = perf_counter()
    path = Path(input_path)

    if path.is_file():
        corpus = path.read_text(encoding="utf-8")
    else:
        raise FileNotFoundError(f"File not found: {path}")
    
    reading_time = perf_counter() - start
    print(f"Reading time:  {reading_time:.3f} seconds")

    #############################################################
    # 2. Split the corpus at special tokens
    #############################################################
    step_start = perf_counter()
    special_tokens = sorted(special_tokens or [], key=len, reverse=True)

    if special_tokens:
        special_pattern = re.compile(
            "|".join(re.escape(token) for token in special_tokens)
        )
        pieces = special_pattern.split(corpus)
    else:
        pieces = [corpus]

    split_time = perf_counter() - step_start
    print(f"Split time:  {split_time:.3f} seconds")

    #############################################################
    # 3. Count pretokens and convert them to byte sequences
    #############################################################
    step_start = perf_counter()

    # parallel processing causes high startup and IPC overhead. overhead is larger for smaller chunks.
    # For small files, this is not worth it. 

    from multiprocessing import Pool
    
    cpu_count = getattr(os, "process_cpu_count", os.cpu_count)
    num_workers = min(cpu_count() or 1, len(pieces))

    # we want to use round-robin here because this would balance the distribution of work 
    # given from our analysis that there is 2 to 5,000 chars in the pieces. 
    # Min: 2 | Max: 5,499

    chunks = [pieces[i::num_workers] for i in range(num_workers)]
    with Pool(processes=num_workers) as pool:
        pretoken_counts = Counter()
        for counts in pool.map(count_chunk, chunks):
            pretoken_counts.update(counts)

    # pretoken_counts = Counter()
    # for piece in pieces:
    #     pretoken_counts.update(re.findall(PAT, piece))
  
    sequences = Counter(
        {
            tuple(bytes([byte]) for byte in text.encode("utf-8")): count 
            # Split UTF-8 text into individual byte tokens; one character may span multiple bytes.            
            for text, count in pretoken_counts.items()
        }
    )

    pretokenization_time = perf_counter() - step_start
    print(f"pretokenization time:  {pretokenization_time:.3f} seconds")

    #############################################################
    # 4. Initialize the byte vocabulary and add special tokens
    #############################################################
    step_start = perf_counter()
    vocab = {bytes([byte]): byte for byte in range(256)}
    vocab.update({
        token.encode("utf-8"): idx 
        for idx, token in enumerate(special_tokens, start=256)
    })
    # special_tokens must not contain duplicates to keep the ID contingous.
    init_vocab_time = perf_counter() - step_start
    print(f"init_vocab_time:  {init_vocab_time:.3f} seconds")

    #############################################################
    # 5. Index adjacent pairs and count their occurrences
    #############################################################
    # create two mapping. 
    # 1. adjacent pair to sequences that contain them. 
    # 2. adjacent pair to their frequencies. 
    step_start = perf_counter()

    pair_to_sequences = defaultdict(set)
    pair_to_frequencies = defaultdict(int)

    for tokens, freq in sequences.items():
        for pair in zip(tokens, tokens[1:]):
            pair_to_sequences[pair].add(tokens)
            pair_to_frequencies[pair] += freq

    pair_to_seq_time = perf_counter() - step_start
    print(f"pair_to_seq_time:  {pair_to_seq_time:.3f} seconds")

    #############################################################
    # 6. Learn merges by repeatedly combining the most frequent pair
    #############################################################
    merges = []
    finding_seconds = 0.0
    merging_seconds = 0.0
    training_start = perf_counter()

    while len(vocab) < vocab_size:
        start = perf_counter()
        pair = find_max_pair_token(pair_to_frequencies)
        finding_seconds += perf_counter() - start
        if pair is None:
            break

        start = perf_counter()
        merges.append(pair)
        vocab[pair[0] + pair[1]] = len(vocab)
        update_pair_state(pair, sequences, pair_to_sequences, pair_to_frequencies)
        merging_seconds += perf_counter() - start

    #############################################################
    # 7. Report merge timings and return the vocabulary and merges
    #############################################################
    total_seconds = perf_counter() - training_start
    print(f"Finding pairs:    {finding_seconds:.3f} seconds")
    print(f"Applying merges:  {merging_seconds:.3f} seconds")
    print(f"Total merge loop: {total_seconds:.3f} seconds")

    return {token_id: token for token, token_id in vocab.items()}, merges


# need to give attention what if we have 
        #       sequence = [b"a", b"a", b"a"]
        #       merge = (b"a", b"a")
        # then do you go with [b"aa", b"a"] vs [b"a", b"aa"]. actually simply apply your learned merges in their original order.
        # usually left to right scan. 


# my tokenizer should basically do the same thing as the training 


# def encode(self, text):
#         special_tokens = sorted(self.special_tokens or [], key=len, reverse=True)

#         # 1. Split text while preserving special tokens.
#         if special_tokens:
#             pattern = re.compile(
#                 "(" + "|".join(re.escape(token) for token in special_tokens) + ")"
#             )
#             pieces = pattern.split(text)
#         else:
#             pieces = [text]

#         token_ids = []

#         for piece in pieces:
#             if not piece:
#                 continue

#             # 2. Special tokens already have IDs.
#             if piece in special_tokens:
#                 token_ids.append(self.token_to_id[piece.encode("utf-8")])
#                 continue

#             # 3. Pretokenize using the same regex as training.
#             for pretoken in re.findall(PAT, piece):

#                 # 4. Start with individual UTF-8 byte tokens.
#                 sequence = [bytes([b]) for b in pretoken.encode("utf-8")]

#                 # 5. Apply BPE merges in learned order.
#                 for merge in self.merges:
#                     new_sequence = []
#                     i = 0

#                     while i < len(sequence):
#                         if (
#                             i + 1 < len(sequence)
#                             and (sequence[i], sequence[i + 1]) == merge
#                         ):
#                             new_sequence.append(sequence[i] + sequence[i + 1])
#                             i += 2
#                         else:
#                             new_sequence.append(sequence[i])
#                             i += 1

#                     sequence = new_sequence

#                 # 6. Convert final tokens to IDs.
#                 token_ids.extend(self.token_to_id[token] for token in sequence)

#         return token_ids
# 
# Optimized. 
# implement it with a in-place two-pointer strategy. my thought was with a second array keeping track of the next idx and leaving the main sequence 
    # fragmented with None. But this is not good for CPU memory fetching. 
    # def encode(self, text):
    #     special_tokens = sorted(self.special_tokens or [], key=len, reverse=True)

    #     # 1. Split text while preserving special tokens.
    #     if special_tokens:
    #         pattern = re.compile(
    #             "(" + "|".join(re.escape(token) for token in special_tokens) + ")"
    #         )
    #         pieces = pattern.split(text)
    #     else:
    #         pieces = [text]

    #     token_ids = []

    #     for piece in pieces:
    #         if not piece:
    #             continue

    #         # 2. Special tokens already have IDs.
    #         if piece in special_tokens:
    #             token_ids.append(self.token_to_id[piece.encode("utf-8")])
    #             continue

    #         # 3. Pretokenize using the same regex as training.
    #         for pretoken in re.findall(PAT, piece):

    #             # 4. Start with individual UTF-8 byte tokens.
    #             sequence = [bytes([b]) for b in pretoken.encode("utf-8")]

    #             # 5. Apply BPE merges in learned order.
    #             for merge in self.merges:
    #                 read_ptr = 0
    #                 write_ptr = 0
    #                 n = len(sequence)
                    
    #                 while read_ptr < n:
    #                     if (
    #                         read_ptr + 1 < n 
    #                         and (sequence[read_ptr], sequence[read_ptr + 1]) == merge
    #                     ):
    #                         # Overwrite directly at write_ptr
    #                         sequence[write_ptr] = sequence[read_ptr] + sequence[read_ptr + 1]
    #                         write_ptr += 1
    #                         read_ptr += 2  # Skip both merged elements
    #                     else:
    #                         # No match: copy the element forward to compress the list
    #                         sequence[write_ptr] = sequence[read_ptr]
    #                         write_ptr += 1
    #                         read_ptr += 1
                    
    #                 # Truncate the list to discard the leftover elements at the end
    #                 del sequence[write_ptr:]

    #             # 6. Convert final tokens to IDs.
    #             token_ids.extend(self.token_to_id[token] for token in sequence)

    #     return token_ids


