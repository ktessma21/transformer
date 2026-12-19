from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
from multiprocessing import Pool
import os
import heapq
import regex as re

from .config import PAT

def align_boundary(f, offset):
    if offset == 0:
        return 0

    f.seek(offset - 1)

    if f.read(1) != b"\n":
        f.readline()

    while True:
        pos = f.tell()
        line = f.readline()

        if not line or not line.decode("utf-8")[0].isspace():
            return pos

def read_and_process_section(chunk):
    file_path, start_byte, size, special_tokens = chunk
    end_byte = start_byte + size
    with open(file_path, "rb") as f:
        actual_start = align_boundary(f, start_byte)
        actual_end = align_boundary(f, end_byte)

        if actual_start >= actual_end:
            return Counter()

        f.seek(actual_start)
        data = f.read(actual_end - actual_start)

    corpus = data.decode("utf-8")
    special_tokens = sorted(special_tokens or [], key=len, reverse=True)

    if special_tokens:
        special_pattern = re.compile(
            "|".join(re.escape(token) for token in special_tokens)
        )
        pieces = special_pattern.split(corpus)
    else:
        pieces = [corpus]

    del corpus

    pretoken_counts = Counter()
    for text in pieces:
        pretoken_counts.update(re.findall(PAT, text))
    return pretoken_counts


# lightweight wrapper around a tuple of bytes for use in a max-heap, 
# such that (freq, pair) is prioritized: frequency first, and then reverse lexicographical order for ties.
class _ReversePair:
    __slots__ = ("pair",)
    
    def __init__(self, pair : tuple[bytes, bytes]):
        self.pair = pair 

    def __lt__(self, other : "_ReversePair") -> bool:
        return self.pair > other.pair

#############################################################
# 1. Select the most frequent adjacent pair
#############################################################   
def find_max_pair_token(max_heap : list):
    if len(max_heap) == 0:
        return None, 0

    freq, obj = heapq.heappop(max_heap)
    return obj.pair, -freq

#############################################################
# 2. Remove affected sequences and subtract their pair counts
#############################################################
# Example: Removing both copies of (b"a", b"a", b"a") subtracts all four matches.
def remove_old(sequences, pair_to_sequences, pair_to_frequencies, affected_sequences, changed_pairs):

    for sequence, freq in affected_sequences.items():

        for pair in zip(sequence, sequence[1:]):
            pair_to_frequencies[pair] -= freq
            pair_to_sequences[pair].discard(sequence)
            changed_pairs.add(pair)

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
def add_new_pairs(new_sequences, pair_to_sequences, pair_to_frequencies, changed_pairs):
    for sequence, freq in new_sequences.items():
        for pair in zip(sequence, sequence[1:]):
            pair_to_sequences[pair].add(sequence)
            pair_to_frequencies[pair] += freq
            changed_pairs.add(pair)
    
            
#############################################################
# 5. Update the sequence and pair counts for one merge
#############################################################
# Example: After this merge, the pair counts change from {(b"a", b"a"): 4} to {(b"aa", b"a"): 2}.
# remove old, build new and add new  
def update_pair_state(
    merged_pair, sequences, pair_to_sequences, pair_to_frequencies, max_heap
):
    affected_sequences = {
        sequence: sequences[sequence]
        for sequence in pair_to_sequences[merged_pair]
    }

    changed_pairs = set()

    # 1. Remove old sequences and their pair contributions.
    remove_old(
       sequences, pair_to_sequences, pair_to_frequencies, affected_sequences, changed_pairs
    )

    # 2. Build replacement sequences, preserving their frequencies.
    new_sequences = build_new(
        merged_pair, affected_sequences, sequences
    )

    # 3. Register the new neighboring pairs and their frequencies.
    add_new_pairs(
        new_sequences, pair_to_sequences, pair_to_frequencies, changed_pairs
    )

    # 4. Push each modified pair once to the max-heap.
    for pair in changed_pairs:
        freq = pair_to_frequencies.get(pair, 0)
        if freq > 0:
            heapq.heappush(max_heap, (-freq, _ReversePair(pair)))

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
    # 1. Read and process the training corpus (Multiprocessing)
    #############################################################
    start = perf_counter()
    path = Path(input_path)

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    pretoken_counts = Counter()
    cpu_count = getattr(os, "process_cpu_count", os.cpu_count)
    num_workers = cpu_count() if not path.stat().st_size < 20_000_000 else 1
    chunk_size = (path.stat().st_size + num_workers - 1) // num_workers
    chunks = [(path, chunk_size * i, chunk_size, special_tokens) for i in range(num_workers)]
    with Pool(processes=num_workers) as pool:
        for counts in pool.map(read_and_process_section, chunks):
            pretoken_counts.update(counts)
  
    sequences = Counter(
        {
            tuple(bytes([byte]) for byte in text.encode("utf-8")): count 
            # Split UTF-8 text into individual byte tokens; one character may span multiple bytes.            
            for text, count in pretoken_counts.items()
        }
    )

    pretokenization_time = perf_counter() - start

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

    max_heap = [(-freq, _ReversePair(pair)) for pair, freq in pair_to_frequencies.items()]
    heapq.heapify(max_heap)

    pair_to_seq_time = perf_counter() - step_start

    #############################################################
    # 6. Learn merges by repeatedly combining the most frequent pair
    #############################################################
    merges = []
    finding_seconds = 0.0
    merging_seconds = 0.0
    training_start = perf_counter()

    while len(vocab) < vocab_size:
        start = perf_counter()
        pair, freq = find_max_pair_token(max_heap) # now this is O(1)
        
        if pair is None:
            break
        # check if this entry is correct
        if freq != pair_to_frequencies.get(pair, 0):
            continue

        finding_seconds += perf_counter() - start
        
        start = perf_counter()
        merges.append(pair)
        vocab[pair[0] + pair[1]] = len(vocab)
        update_pair_state(pair, sequences, pair_to_sequences, pair_to_frequencies, max_heap)
        merging_seconds += perf_counter() - start

    #############################################################
    # 7. Report merge timings and return the vocabulary and merges
    #############################################################
    total_seconds = perf_counter() - training_start
    print(f"Pretokenization:  {pretokenization_time:.3f} seconds")
    print(f"Init vocab:       {init_vocab_time:.3f} seconds")
    print(f"Pair to seq:      {pair_to_seq_time:.3f} seconds")
    print(f"Finding pairs:    {finding_seconds:.3f} seconds")
    print(f"Applying merges:  {merging_seconds:.3f} seconds")
    print(f"Total merge loop: {total_seconds:.3f} seconds")

    return {token_id: token for token, token_id in vocab.items()}, merges

