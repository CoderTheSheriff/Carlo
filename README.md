# Carlo

Carlo is a single-file C++20 Ultimate Tic-Tac-Toe bot that plays at Legend league on CodinGame. Everything lives in [`carlo.cpp`](https://github.com/CoderTheSheriff/Carlo/blob/main/carlo.cpp), sized to fit under CodinGame's 100 KB source limit.

## Building

You need at least GCC or Clang to compile. Compile with GCC or Clang targeting AVX2, which matches CodinGame's x86_64 runners:

```bash
g++ -std=c++20 -O3 -Wall -Wextra codingame_bot.cpp -o carlo
```

You don't need any external libraries to install.

## Usage

For CodinGame, copy the contents of `carlo.cpp` straight into the C++ editor and submit. The binary reads the opponent's last move and the list of valid moves from stdin and replies with `r c` on stdout. You can run it locally the same way by piping standard CodinGame inputs into `./carlo`.

To load your own trained `.nn3u` network, encode the file as RFC 32 Z85 and paste it inside the `NN3U_Z85` raw string literal in `carlo.cpp`. If `NN3U_Z85` is left empty, Carlo falls back to a built-in heuristic so it still runs out of the box.

## Credits and license

Neural network training and the NN3U binary format are provided by [official-quantumox/NN3U](https://github.com/official-quantumox/NN3U).

Carlo is free software licensed under the [**GNU General Public License v3.0 (GPL-3.0)**](https://github.com/CoderTheSheriff/Carlo/blob/main/LICENSE).
