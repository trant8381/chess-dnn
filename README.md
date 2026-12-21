
## Getting Started

1. Clone the repo.
2. Create an external dir:
```bash
    mkdir external
```
4. Go to this website: https://pytorch.org/get-started/locally/.
5. Select your OS, Libtorch, C++/Java, and choose your build platform.
6. Unzip the files and put the libtorch folder into external.
7. In the root of the repo, perform these commands:
```bash
    mkdir build && cd build
    cmake ..
    make
    ./train --help
    ctest --output-on-failure
    # After training writes checkpoint.pt:
    ./play checkpoint.pt white
```

The training log and checkpoint are written in the working directory. For a
small end-to-end run in an isolated directory, use `bash tests/run_smoke.sh`
from the repository root. See [tests/README.md](tests/README.md) for individual
CPU and CUDA tests.

## Credit to
https://github.com/archishou/MidnightMoveGen for move generation.
https://github.com/pytorch/pytorch for model training and evaluation.
