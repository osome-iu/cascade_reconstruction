# How the cascade inference problem distorts information diffusion

This repository stores code for a research project that explores the effect of reconstructing Bluesky and Twitter cascades on downstream analyses.
It also explores the impact of the decisions made during the reconstruction process.
For this study, we introduce a novel reconstruction method called Probabilistic Diffusion Inference.
Please see the manuscript, linked below, for all details.

## Paper

For more details, you can find the paper [here](https://arxiv.org/abs/2410.21554). It should be cited as:

[Matthew R. DeVerna](https://www.matthewdeverna.com/), [Francesco Pierri](https://pierri.faculty.polimi.it/), [Rachith Aiyappa](https://rachithaiyappa.github.io/), [Diogo Pacheco](https://diogofpacheco.github.io/), [John Bryden](https://jbryden.co.uk/home/), and [Filippo Menczer](https://cnets.indiana.edu/fil) (2026). **How the cascade inference problem distorts information diffusion**. arXiv:2410.21554.

```bib
@misc{deverna2026cascadeinferenceproblemdistorts,
  archivePrefix = {arXiv},
  author = {Matthew R. DeVerna and Francesco Pierri and Rachith Aiyappa and Diogo Pacheco and John Bryden and Filippo Menczer},
  eprint = {2410.21554},
  primaryClass = {cs.SI},
  title = {{How the cascade inference problem distorts information diffusion}},
  url = {https://arxiv.org/abs/2410.21554},
  year = {2026}
}
```


### Contents
- `bluesky/`: bluesky related code saved here (including the follower-only SI analyses in `bluesky/code/follower_only/`).
- `code/`: code that analyzes the Vosoughi et al. data (from [this paper](https://doi.org/10.1126/science.aap9559)), the shared `pkg` package, and data-release utilities.
- `data/`: the project data directory, not tracked in this repository (see "Downloading the Zenodo data" below). All pipeline inputs and outputs live beneath it.
- `generate_figures/`: code to generate all figures for the paper is saved here.
- `generate_statistics/`: code to generate all statistics reported within the paper is saved here.
- `generative_model/`: the beta generative-model (synthetic cascades) SI analyses.
- `info_diff_review/`: code to collect and clean OpenAlex data is here.
- `midterm/`: midterm/twitter related code is saved here.


## Reproduction notes

### Requirements

The Python environment is managed with [`uv`](https://docs.astral.sh/uv/). From the repository root, run:

```shell
uv sync
source .venv/bin/activate
```

This installs Python 3.12, the pinned dependencies (`pyproject.toml`, `uv.lock`), and the two local packages (`pkg`, `midterm`).
The Bluesky profile collection script additionally needs `uv pip install atproto`.

### Downloading the Zenodo data

**Step 1**: Go [here](https://doi.org/10.5281/zenodo.13994029) and download the data archive. Make sure you have enough storage (~28 GB uncompressed).

**Step 2**: Decompress it. This yields a single `data/` directory.

```bash
tar -xzf cascade_reconstruction_data.tar.gz
```

**Step 3**: Every script expects the data at `data/` in the root of this repository.
If you extracted the archive there, you are done. If the data lives elsewhere, create a
symlink to it instead:

```bash
cd /path/to/cascade_reconstruction
ln -s /path/to/extracted/data data
```

### Data that is not included

Some raw data is not included: the raw Twitter stream and the raw Bluesky firehose
(collected March 1-14, 2024), which cannot be redistributed, and the raw Vosoughi et al.
data and code.

Two Bluesky inputs have no collection code in this repository: the firehose capture
itself (the cleaning and sampling scripts start from the captured files), and the
follower network (`data/bluesky/follower_network/follow_actions_all.csv`; see the
paper's Supplementary Information for its source).

### Reproducing the results

There are two options.

#### Option 1: Regenerate the figures and statistics

After downloading the Zenodo data and activating the virtual environment, run the below
from the root of this repository. This takes a few minutes.

```bash
bash generate_figures_and_statistics.sh
```

> Note: Figures 1 and 2 were generated using separate desktop software (Drawio and Gephi), so they are excluded from this pipeline.

#### Option 2: Rerun the full pipeline

> **Warning**: this is very computationally expensive. Expect roughly two weeks
> end-to-end on a 16-core machine (per-stage estimates are in each stage runner's
> header). An interrupted run can be restarted and will resume, except the two
> community-detection steps (Bluesky 009, midterm 010), which run ~1 and ~4 days on a
> single core and write their results only at the end.

Several scripts skip work whose output files already exist, so the downloaded results
must first be moved out of `data/` (or deleted). The below moves them to a backup
directory, keeping the same layout:

```bash
BACKUP=/path/to/backup
for d in \
    vosoughi/reconstructed_cascades \
    midterm/reconstructed_cascades \
    midterm/networks \
    bluesky/reconstructed_cascades \
    bluesky/networks \
    bluesky/follower_only/reconstructed_cascades \
    bluesky/follower_only/networks/pdi_follower_only \
    bluesky/follower_only/networks_stats/centralities \
    bluesky/follower_only/networks_stats/communities \
    generative_model/synthetic_cascades \
    generative_model/tid_reconstructions
do
    mkdir -p "$BACKUP/$(dirname "$d")" && mv "data/$d" "$BACKUP/$d"
done
```

Then run the pipeline:

```sh
bash run_pipeline.sh
```


### Questions

All questions can be directed to [Matt DeVerna](https://www.matthewdeverna.com/).
