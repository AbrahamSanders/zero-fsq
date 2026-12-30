# Repository instructions

## Start here

- [README.md](README.md) contains human-readable introduction, motivation, setup & usage instructions,
  and other front-line project information.
- [docs/specs/zfsq_training_free_sq_spec.md](docs/specs/zfsq_training_free_sq_spec.md) is the source of truth 
  for methodology and experimental design. This specification and its related artifacts in `docs/specs` are 
  not to be modified without prior discussion and approval.
- [docs/plans/zfsq_implementation_plan.md](docs/plans/zfsq_implementation_plan.md) is the implementation plan. This is a living
  document that evolves as the project progresses.

## Repository structure

- ZFSQ module code (quantizer only) goes in `src/zero_fsq`; Experimental code goes in `scripts`.
- Module pytest tests go in `tests`, experiment-related tests go in `scripts/tests`.
- Documentation goes in `docs`.

## Development environment

- Use the Miniconda environment `zfsq` for all local Python work.
  Create it with
  `conda create --name zfsq python=3.12`.
  The README has package installation steps; local development uses Python 3.12 and maintains compatibility with Python 3.11+.
- Use conda for environments and the environment's `python -m pip` for packages.
- For noninteractive commands, use
  `conda run --no-capture-output -n zfsq python ...`.

### Data Directories:

- `data/open-yap-1k`: contains the user's copy of the Open Yap 1k dataset, including the `conversations` directory 
  which includes the source audio and corresponding metadata. Do not modify anything in `data/open-yap-1k/conversations` directly! 
  Any transformations and data processing outputs should be placed in a mirror directory `data/open-yap-1k/processed`.
  See the [open-yap-1k directory README](data/open-yap-1k/README.md) for the intended directory structure and further details.

## Code and checks

- Keep code and documentation simple, readable, and easy to change. 
  Use plain language and add structure only when it helps.
- Prefer small functions and clear interfaces. Use type hints for public functions
  and document shapes, units, and error behavior where relevant.
- Assign results of primary transformations or computations to named variables
  before passing them to another function; do not nest these calls as arguments.
- Add dependencies when a feature needs them. Take adavantage of established
  libraries and packages when available, rather than re-inventing routines from scratch.
- Specify minimum compatible dependency versions instead of version pins for the installable
  quantizer module. Add upper bounds only when compatibility requires them. Use version ranges 
  in dependency declarations. Experimental dependencies can be pinned for reproducibility.
- Use comments sparingly - comment only when the code contains non-obvious assumptions
  or readibility would benefit from the motivation of a specific decision. Always comment:
  * The main steps of any process or algorithm
  * Docstrings on functions, classes, and modules - purpose, usage, and intended consumers.
- Write focused pytest tests. Keep most unit tests offline and CPU-only, using small
  synthetic inputs and fixed seeds where needed. GPU-bound operations may also be tested automatically, 
  but these tests should be run only on-demand, not with common CI checks or after changing unrelated 
  areas of the code.
- Pytest runs should output standard logs, not JUnit XML.
- In the project environment, run `python -m ruff check .`,
  `python -m ruff format --check .`, and `python -m pytest`.

## Local GPU etiquette

- When working locally, you may be using a development server with shared GPU resources.
  before running anything on a GPU (inference, smoke tests, GPU-bound unit tests)
  make sure to run `nvidia-smi` first. Select the GPU with no (or least) usage and
  restrict your run to it using the `CUDA_VISIBLE_DEVICES` environment variable.
- It is possible at any time that there will be insufficient GPU capacity to run a
  GPU-bound process, in which case you will see CUDA OOM errors. Unless otherwise
  specified, this means that you need to wait and try again later.

## Review and documentation

- Check behavior, edge cases, and dependency changes. Describe what changed and
  which checks ran; report any checks that could not run.
- Update the relevant document and link to it rather than copying instructions.
- Keep README files environment-manager neutral: use plain `python` commands
  without the `conda run --no-capture-output -n zfsq` prefix or
  conda-specific setup instructions. Keep agent environment instructions here
  or in other agent-facing documentation.
- Documentation should be self-contained. Do not assume the reader will have prior context
  from agent chat logs.

### User Review

- When the user requests changes in a review, it is not necessary to maintain backward compatibility 
  with previous versions of the code or previous run outputs unless explicitly required.

## Git etiquette

- Do not commit to git unless explicitly requested.
