# LBEFuse

**Integrating ESM-2 and Evoformer Representations for Linear B-Cell Epitope Prediction**

LBEFuse estimates the probability that a candidate peptide within an antigen is a linear B-cell epitope. The prediction unit is a peptide interval. A score for an entire protein or an individual residue has a different interpretation.

## Project status

This source release includes annotated training sequences, preprocessing scripts, and training and prediction entry points. The five trained checkpoints are distributed separately from the source tree and are required for prediction. End-to-end feature extraction on a fresh installation still requires verification.

| Task | Current availability |
| --- | --- |
| Inspect the training annotations and recorded settings | Available locally |
| Reproduce training | Requires the original split tables and prepared features |
| Predict from a new FASTA file | Requires the external resources listed below |

## Model overview

Two frozen encoders provide complementary representations of the same sequence context. LBEFuse pools residue features over the candidate interval, projects the two representations separately, and combines them using cross-gating and self-attention. An adaptive residual connection combines the ESM-2 branch prediction with the fusion output. During training, auxiliary classification and Jensen–Shannon divergence provide supervision for the two branches.

## Repository structure

| Path | Purpose |
| --- | --- |
| [data/training_markings_in_header.fasta](data/training_markings_in_header.fasta) | Full antigen sequences with annotated peptide intervals |
| [src/preprocessing/lbefuse_workflow.py](src/preprocessing/lbefuse_workflow.py) | Preprocessing and feature assembly |
| [src/preprocessing/lbefuse_extract_esm.py](src/preprocessing/lbefuse_extract_esm.py) | ESM-2 feature extraction |
| [src/preprocessing/lbefuse_extract_openfold.py](src/preprocessing/lbefuse_extract_openfold.py) | Evoformer feature extraction through OpenFold |
| [src/training/model.py](src/training/model.py) | Shared LBEFuse model definition |
| [src/training/train_lbefuse.py](src/training/train_lbefuse.py) | Training entry point |
| [src/predict_lbefuse.py](src/predict_lbefuse.py) | Single-protein prediction |
| [config.json](config.json) | Recorded architecture, training settings, and objective |
| [environment.json](environment.json) | Software versions observed on the research server |
| `weights/` | Create this directory locally for five checkpoints. The repository omits model binaries. |

## Installation and environment

### Core environment

Run these commands in the repository root on Linux with Python 3.12 installed.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python src/training/train_lbefuse.py --help
python src/predict_lbefuse.py --help
```

The core environment covers the classifier and training on prepared features. The two alignment modules ship in `src/training/`. Keep them alongside the training entry point. The help commands check imports and argument parsing only.

### Additional requirements for raw protein sequences

Install the additional Python packages with `python -m pip install -r requirements-extraction.txt`. The extraction list is provisional. OpenFold and its build dependencies, GPU-enabled MMseqs2, the indexed database, and encoder weights require separate installation. Use the paths in **Checkpoints and prediction**. A CPU-only installation cannot run the GPU search. Full extraction has not been verified in this environment.

The research server ran Ubuntu 22.04.5 LTS. The recorded environment includes Python, PyTorch, NumPy, SciPy, scikit-learn, Transformers, and Biopython. Feature extraction also depends on OpenFold and MMseqs2.

The following commands inspect the configuration files from the project root using only the Python standard library.

```sh
python -m json.tool environment.json
python -m json.tool config.json
```

The environment file documents one observed installation. Its package versions have not been validated together in a fresh environment. The Transformers development build lacks a recorded source revision, and the OpenFold checkout contained a local change to `setup.py`. These gaps prevent a verified installation recipe.

## Training data

Each FASTA record contains a full antigen sequence. Its header can contain multiple interval annotations. The last two fields in each annotation are one-based, inclusive coordinates on that sequence.

| Header pattern | Interpretation |
| --- | --- |
| `PositiveID_<id>_<start>_<end>` | Annotated epitope |
| `NegativeID_<id>_<start>_<end>` | Annotated non-epitope |

The file contains 1,798 antigen records and 24,597 peptide annotations. Of these, 8,512 are positive and 16,085 are negative. The file covers both training and validation. The original split assigned 19,677 annotations to training and 4,920 to validation. Peptides from the same protein can occur in both subsets, so validation results do not establish performance on unseen proteins.

## Training and reproducibility

**Split mismatch.** The reported results use a label-stratified peptide split. The archived training and validation lists share 711 protein identifiers. The current workflow's `assemble` action groups annotations by protein, so its output cannot reproduce the reported split. The counts above describe the experiment, not the output of this action.

The preprocessing planner expects protein and peptide CSV tables under `data/original_split/`. The annotated FASTA alone does not satisfy this interface. The training worker also uses server-specific resource paths. The environment variables in the prediction section do not configure all training paths.

The training CLI defaults differ from the recorded run in input dimensions, objective, residual prediction, weight decay, early stopping and epoch limit. Running with defaults will not reproduce the reported model.

The bundled [alignment objectives](src/training/alignment_objectives.py) and [projection utilities](src/training/improved_alignment.py) are project source files. Prediction loads the shared model independently of these training dependencies.

The reference configuration summarizes five runs on the same split. Only the random state and output directory varied. The training script uses command-line arguments and does not automatically load `config.json`. The recorded alpha value is a scheduler argument. The weight applied to the alignment loss changes during training.

## Checkpoints and prediction

The local CPU check loaded all five checkpoints and scored 17 overlapping intervals from an existing 25-residue feature pair. This verifies checkpoint compatibility and interval indexing. A complete run starting with a new FASTA file remains unverified.

Before prediction, place `LBEFuse_01.pt` through `LBEFuse_05.pt` in `weights/` at the repository root. They correspond to five training runs on one split. Each checkpoint contains model parameters, architecture metadata, and training-set normalization statistics.

On a Linux GPU host with the feature extraction dependencies installed, set the following variables to local paths. Run from the project root. The checkpoint loader requires a PyTorch build supporting `weights_only=True` and the script requires Python 3.10 or later.

```bash
export LBEFUSE_ESM=/path/to/esm2_t33_650M_UR50D
export LBEFUSE_OPENFOLD=/path/to/openfold
export LBEFUSE_AF_WEIGHTS=/path/to/params_model_1.npz
export LBEFUSE_MMSEQS=/path/to/mmseqs
export LBEFUSE_DB=/path/to/uniref90_db_complete_pad
python src/predict_lbefuse.py --fasta query.fasta --output candidates.csv
```

Supply one FASTA record or replace `--fasta query.fasta` with `--sequence "$PROTEIN_SEQUENCE"` for a raw amino-acid string. Use a new output filename for each run. Temporary features are removed on exit.

The default scan uses nine-residue windows at stride one. Each checkpoint applies its own training statistics. The output lists intervals with mean probability at least 0.50 in descending order, with one-based inclusive coordinates. Overlapping hits may describe the same region. A header-only CSV indicates no qualifying hits. Use `--threshold 0` for all windows. The mean-score cutoff differs from the validation-calibrated majority vote used for external evaluation.

The CSV fields are `protein`, `start`, `end`, `peptide`, and `probability`. The protein identifier is the first token of the FASTA header, or `query` for raw input. The scan accepts one ungapped sequence. The requested length must fit the sequence and fall between 1 and 128. The default requires at least nine residues.
