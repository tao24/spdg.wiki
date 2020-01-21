## spgd.Ngram

**`spdg.ngram.Ngram(n)`** (also possible **`spdg.Ngram(n)`**)

Class implementation of n-gram extending Python's defaultdict.

Parameters:
- `n`: in n-gram, length of its entries

Available methods:
- `ngram.norm()` : normalizes n-gram (makes its entries sum to 1). Should be called after creating n-gram 'by hand', e.g.:
```python
ngram = spdg.Ngram(3)
ngram[(1, 2, 3)] = 4.
ngram[(0, 1, 2)] = 6.
ngram.norm()  # <- VERY IMPORTANT
```
- `ngram.sample()`: returns random entry with corresponding probabilities. For example (with n-gram as above):
```python
results = {(0, 1, 2): 0, (1, 2, 3): 0}
for _ in range(10000):
    results[ngram.sample()] += 1
print(results)  # prints '{(0, 1, 2): 6019, (1, 2, 3): 3981}'
```
- `ngram.size()`: Returns number of entries in n-gram (equivalent to `len(ngram)`).
- `ngram.subgram()`: Creates continuation probabilities of given n-grams' sequence in form of unigram. Example:
```python
ngram = Ngram(3)
ngram[(0, 1, 0)] = 3
ngram[(0, 1, 1)] = 2
ngram[(1, 1, 0)] = 5
ngram.norm()

ngram.subgram((0, 1))  # returns unigram: {(0,): 0.6, (1,): 0.4}
ngram.subgram((1, 1))  # returns unigram: {(0,): 1}
ngram.subgram((0,))    # returns 2-gram: {(1, 0): 0.6, (1, 1): 0.4}
ngram.subgram((0, 0))  # returns empty unigram
```
Used to generate sequences from given n-gram.

## spdg.ngram.random

**`spdg.ngram.random(n, entries, k=10, min_var=0)`**

Randomly creates n-gram containing tuples (a_1, ... a_n) where a_i ∈ {0, 1, ... k - 1}.

Parameters:
- `n`: n-ngram entry length
- `entries`: expected number of entries in resulting n-gram
- `k`: number of symbols used in n-gram creation
- `min_var`: minium variance of n-gram probabilities

Returns: n-gram

## spdg.ngram.from_data

**`spdg.ngram.from_data(data, n)`**

Create n-gram dictionary from set of sentences.

Parameters:
- `data`: num_samples x sample_length numpy array of ints
- `n`: n-gram entry length

Returns: n-gram

## spdg.ngram.from_data_loader

**`spdg.ngram.from_data_loader(data_loader, n)`**

Create ngram from data loader of labeled sequences.

Parameters:
- `data_loader`: pytorch data loader of labeled sequences
- `n`: n-gram entry length

Returns: n-gram