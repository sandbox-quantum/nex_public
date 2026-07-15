# Contributing

Thanks for your interest in this project! This repository is a minimal,
standalone reproduction of the methods described in the accompanying NEX
publication. Its primary goal is reproducibility of the published results, so
the scope of accepted changes is intentionally narrow.

## Ways to contribute

- **Bug reports:** Open an issue describing the problem, the command you ran,
  your environment (OS, Python version, `openmm`/`openmmtools` versions), and
  the full error output.
- **Fixes and improvements:** Small, focused pull requests that fix bugs,
  improve documentation, or improve reproducibility are welcome.
- **Questions about the method:** Please refer to the paper cited in the
  `README.md` first; open a discussion or issue if something is unclear.

## Development setup

Create the environment and install the local package:

```bash
micromamba create -f environment.yml   # or: conda env create -f environment.yml
micromamba activate nex-atm
poetry install
```

## Pull request guidelines

- Keep changes focused and minimal; avoid unrelated refactors.
- Preserve the existing code style and structure.
- Include the license header on any new source files:

  ```python
  # Copyright 2026 SandboxAQ
  # SPDX-License-Identifier: Apache-2.0
  ```

- Make sure the code still imports/compiles and the scripts still run against
  the shipped data before submitting.
- By contributing, you agree that your contributions will be licensed under the
  Apache License 2.0 (see `LICENSE`).

## Code of conduct

This project follows the [Contributor Covenant](CODE_OF_CONDUCT.md). By
participating, you are expected to uphold this code.
