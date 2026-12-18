from collections import Counter, defaultdict
import regex as re
from pathlib import Path
from time import perf_counter
import os
import heapq

from .config import PAT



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
def remove_old(sequences, pair_to_sequences, pair_to_frequencies, affected_sequences, max_heap):

    for sequence, freq in affected_sequences.items():

        for pair in zip(sequence, sequence[1:]):
            pair_to_frequencies[pair] -= freq
            pair_to_sequences[pair].discard(sequence)

           
            if pair_to_frequencies[pair] == 0:
                del pair_to_frequencies[pair]
                # pop from heap if possible 
                if max_heap[0][1].pair == pair:
                    heapq.heappop(max_heap)
            else:
                # update heap if the pair is at the top. 
                if max_heap[0][1].pair == pair:
                    heapq.heapreplace(max_heap, (-pair_to_frequencies[pair], _ReversePair(pair)))
                else:
                    heapq.heappush(max_heap, (-pair_to_frequencies[pair], _ReversePair(pair)))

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
def add_new_pairs(new_sequences, pair_to_sequences, pair_to_frequencies, max_heap):
    for sequence, freq in new_sequences.items():
        for pair in zip(sequence, sequence[1:]):
            pair_to_sequences[pair].add(sequence)
            pair_to_frequencies[pair] += freq
            
            if pair == max_heap[0][1].pair:
                heapq.heapreplace(max_heap, (-pair_to_frequencies[pair], _ReversePair(pair)))
            else:
                heapq.heappush(max_heap, (-pair_to_frequencies[pair], _ReversePair(pair)))

            
    
            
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

    # 1. Remove old sequences and their pair contributions.
    remove_old(
       sequences, pair_to_sequences, pair_to_frequencies, affected_sequences, max_heap
    )

    # 2. Build replacement sequences, preserving their frequencies.
    new_sequences = build_new(
        merged_pair, affected_sequences, sequences
    )

    # 3. Register the new neighboring pairs and their frequencies.
    add_new_pairs(
        new_sequences, pair_to_sequences, pair_to_frequencies, max_heap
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

    pretoken_counts = Counter()
    if len(corpus) > 20_000_000:
        from multiprocessing import Pool

        cpu_count = getattr(os, "process_cpu_count", os.cpu_count)
        num_workers = min(cpu_count() or 1, len(pieces))

        # batch parallel pretokenization.
        chunk_size = (len(pieces) + num_workers - 1) // num_workers
        chunks = [pieces[i : i + chunk_size] for i in range(0, len(pieces), chunk_size)]
        with Pool(processes=num_workers) as pool:
            for counts in pool.map(count_chunk, chunks):
                pretoken_counts.update(counts)
    else:
        for piece in pieces:
            pretoken_counts.update(re.findall(PAT, piece))
  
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

    max_heap = [(-freq, _ReversePair(pair)) for pair, freq in pair_to_frequencies.items()]
    heapq.heapify(max_heap)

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
    print(f"Finding pairs:    {finding_seconds:.3f} seconds")
    print(f"Applying merges:  {merging_seconds:.3f} seconds")
    print(f"Total merge loop: {total_seconds:.3f} seconds")

    return {token_id: token for token, token_id in vocab.items()}, merges

