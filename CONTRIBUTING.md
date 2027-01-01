# Contributing to Carlo

Everything runs out of a single file (`carlo.cpp`), so patches need to stay fast, self-contained, and well below CodinGame's 100 KB source limit.

To get started, fork the repo, clone it, and create a branch off `main` for one focused change:

```
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
git checkout -b fix/your-change

```

Compile before pushing and make sure no new warnings show up:

```
g++ -std=c++20 -O3 -Wall -Wextra carlo.cpp -o carlo
```

## What helps most

* Search and pruning improvements, especially move ordering, reductions, extensions, and time management around the 100 ms turn cap.

* Performance work in the AVX2 evaluator, bitboard tables, or transposition table, provided evaluation stays exact with [official-quantumox/NN3U](https://github.com/official-quantumox/NN3U).

* Bug fixes, I/O edge cases, and smaller or stronger 3x3 NN3U weights that still fit under 100 KB after Z85 encoding.

* Clean local test harnesses or benchmark scripts that make strength testing easier to repeat.

## Before opening a PR

Confirm that stdout prints only `r c\n` per turn with nothing on stderr, and that Turn 0 stays safely under 1000 ms while normal turns finish well inside 100 ms. If your patch changes search, pruning, or evaluation, play both sides against `main` and drop the win/draw/loss score into the PR description alongside the updated file size in bytes. Skip long comments or heavy formatting in `carlo.cpp`, since every byte cuts into the budget for embedded Z85 weights.

You can use books from [QuantumOX books](https://github.com/official-quantumox/books).

By submitting a pull request, you agree to license your contribution under the same GPLv3 license as Carlo.
