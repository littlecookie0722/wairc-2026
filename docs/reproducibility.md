# Reproducibility

WAIRC-2026 is a competition-originated machine-learning project. The raw
competition data and trained checkpoints are not stored in this repository,
so a full training or public-test reproduction requires obtaining the data
through the original competition channel.

## Current defaults

The current script defaults are defined in the source, not copied into this
document:

- 9 output classes with label indices 0 through 8.
- Random seed 2026.
- Validation ratio 0.2 for the single-model workflow.
- STFT n_fft 512 and hop 128.
- Target frequency width n_fft / 2 + 1 and target time width 768.
- Cache time width 1536.
- Five folds for the recommended k-fold workflow.
- ResNet34 as the default backbone.

When a run uses non-default values, record the complete command and preserve
the generated config JSON next to the outputs.

## Seed handling

The stable `wairc_rf.set_reproducible_seed` helper seeds Python, NumPy, and
PyTorch CPU/CUDA generators from one validated integer. It also configures the
cuDNN benchmark and deterministic preferences. The training entry points keep
the existing performance-oriented default, while k-fold inference requests the
deterministic cuDNN mode. Training DataLoader workers derive their Python and
NumPy seeds from PyTorch's worker seed so NumPy-based crop and SpecAugment
operations do not share an uninitialized process-global state.

This is a reproducibility aid, not a guarantee of bit-for-bit equality across
all CUDA operators, devices, driver versions, or dependency versions. Fold
splitters still receive their explicit seed, and this change does not alter
the released STFT, label, checkpoint, inference-rule, or submission contracts.

## Environment record

At minimum, record:

- operating system and Python version;
- NumPy, SciPy, pandas, scikit-learn, tqdm, torch, and torchvision versions;
- CPU/GPU model, CUDA availability, and AMP setting;
- exact command, model tag, fold count, seed, and data revision;
- Git commit and dirty working-tree state;
- checkpoint, OOF, rule, submission, and validation output paths.

The training scripts write `training-config-v1` JSON, history JSON, checkpoint
metadata, OOF files, and rule JSON. The configuration record contains the run
ID, workflow, sanitized manifest arguments, and resolved device, AMP, row, and
fold values without local input, output, or cache paths. It records the parsed
run; it is not accepted as an executable configuration input. Historical flat
configuration snapshots remain inspectable as `legacy-unversioned`. Model
checkpoints written by the current training scripts use the `checkpoint-v1`
schema and retain the original flat metadata fields for compatibility. The
prediction entry points accept both this schema and older unversioned
checkpoint dictionaries, normalizing the older case as `legacy-unversioned`.
They also write a `run-manifest.json`
(or a tag-specific `run-manifest_<tag>.json` for k-fold runs) using the
`run-manifest-v1` schema. The manifest records a Git commit and dirty state,
selected runtime versions, device information, transform/model/training
parameters, the sanitized command arguments, and output filenames. It is
finalized as `completed` or `failed` so an interrupted run is distinguishable
from a finished run.

Generated and user-supplied run IDs must be printable identifiers without
drive prefixes or path separators. This keeps the identifier safe to repeat in
linked configuration, artifact-index, and validation summaries.

On successful completion, current training entry points also add an optional
artifact index. `artifact-index-v1` covers only manifest-declared checkpoints,
OOF files, and inference rules. `artifact-index-v2` adds declared validation
probabilities. `artifact-index-v3` additionally covers the current config,
history, and K-fold summary roles. Each version records filename, artifact
type, byte size, SHA-256 digest, schema when applicable, and fold/tag metadata
when present, without absolute paths. Current single-model and K-fold training
write v3. Existing `run-manifest-v1` files with v1, v2, or without an index
remain valid.

Provenance JSON is parsed as strict UTF-8 JSON before its semantic checks.
Every object key must be unique, and the Python JSON extensions `NaN`,
`Infinity`, and `-Infinity` are rejected. Numeric literals whose magnitude
overflows the parser to a non-finite value are rejected as well. This prevents
a producer and consumer from choosing different values for the same key and
prevents non-finite values from bypassing ordinary numeric comparisons.

The accepted `run-manifest-v1` top-level names are closed to
`schemaVersion`, `runId`, `status`, `createdAt`, `finishedAt`, `git`, `runtime`,
`data`, `transform`, `model`, `training`, `command`, `arguments`, `outputs`,
`artifactIndex`, `metrics`, and `error`; their existing status-dependent
optionality is unchanged. An artifact index contains exactly `schemaVersion`,
`runId`, `algorithm`, and `artifacts`. Each entry requires `role`, `fileName`,
`artifactType`, `schemaVersion`, `sizeBytes`, and `sha256`; only `fold` and
`tag` may be added when applicable. This closes the manifest top level and the
index/index-entry envelopes without introducing a new schema version or
changing the existing nested Git, runtime, data, transform, model, training,
output, or metric contracts.

K-fold summaries retain the historical `model_path` and `oof_path` field names
but current writers store only filenames in those values. Existing summaries
with absolute values are not rewritten. Completed K-fold manifests declare
each per-fold history file so v3 indexes cover all generated histories.

After the training index is loaded, each training manifest also records a
`dataset-fingerprint-v1` summary. It uses SHA-256 over normalized index
metadata and the content of each referenced IQ file. The summary records only
aggregate counts, node-presence counts, and digests; it excludes the dataset
root, filenames, sample IDs, and raw IQ values. Moving an unchanged dataset to
another local directory therefore preserves its fingerprint, while changing
index semantics, the train/test label scope, or referenced file content changes
the relevant digest.

## Public dataset adapter

`wairc_rf.CompetitionDatasetAdapter` is an additive, lazy reader for the
competition `index.csv` plus three-node IQ NPZ schema. It returns `RFSample`
objects containing fixed-order `RFNode` values, normalized labels when the
adapter is created with `has_labels=True`, and `labels=None` for public-test
rows. It validates sample-ID uniqueness, node flags, sample rates, NPZ field
types, index/NPZ rate agreement, complete interleaved I/Q pairs, and path
containment. These checks make malformed or ambiguous inputs fail before a
caller converts them into features.

The adapter does not replace the current training dataframe path, alter the
dataset fingerprint algorithm, or reinterpret missing nodes. Existing
`src.data.load_index`, `resolve_iq_path`, and `DroneSpectrogramDataset` entry
points remain supported while callers migrate deliberately.

`SyntheticDatasetAdapter` stores already-generated `RFSample` values in memory
with stable order and unique IDs. It is intended for data-free tests and
benchmark fixtures; it does not claim to reproduce real RF recordings.

The repository includes `tests/fixtures/benchmark/synthetic_iq_v1.json` and
`tests/fixtures/benchmark/synthetic_iq_robustness_v1.json` as redistributable,
repository-authored parameter manifests for the `cpu-smoke` and
`robustness-small` profiles. They record generator, data, transform, and
training inputs; the robustness fixture additionally records all ten evaluation
conditions. Both include an expected deterministic signature without including
raw IQ, external recordings, model weights, or private labels. Their schemas
and signatures are checked by the benchmark tests and the source-distribution
packaging gate.

After installing the project, `wairc benchmark verify-fixture` can replay
either repository-authored manifest and compare its generator, data,
transform, training, and any recorded evaluation section, plus the report
schema and deterministic signature, with the generated output. The verification
output remains local and does not require competition data or trained
checkpoints.

The experimental SigMF parser and recording adapter are read-only. The
synthetic fixture under `tests/fixtures/sigmf/` records the supported datatype,
sample-rate, capture, and annotation fields without adding a raw recording to
the repository. The adapter loads one local recording on sample access and
remains separate from the competition label and submission paths.

Each k-fold OOF file uses the `oof-v1` schema. It retains the historical
`probs`, `labels`, `indices`, `fold`, `sample_ids`, and `metrics` arrays while
adding scalar schema metadata. The rule-search reader accepts legacy
unversioned files, validates both formats, and rejects shape/range errors or
conflicting labels and sample IDs for the same original row. It does not alter
the existing average or tag-weighted probability formulas.

Rule files written by training and OOF search use `rule-v1`. They retain the
selected rule and candidate list, record the nine-class contract, and support
the existing `per_class_thresholds` and `top2_second_threshold` methods. The
shared reader accepts the prior top-level rule shapes and missing-file default,
validates thresholds before prediction, and strips local directory components
from recorded OOF source filenames.

Rule search also writes the historical `*.oof_probs.npz` output using the
`oof-aggregate-v1` schema. The existing `probs`, `labels`, and `sample_ids`
arrays and the mean or tag-weighted probability calculation are unchanged.
The additive metadata records the aggregation method, normalized tag weights,
and source filenames without local directories. The loader and artifact CLI
continue to accept earlier unversioned aggregate files containing the three
historical arrays.

Single-model training writes `best_val_probs.npz` using the
`validation-predictions-v1` schema. The historical `probs` and `labels` arrays,
filename, and dtypes remain unchanged; additive metadata records the sample IDs,
best epoch, selected metric name, and selected metric value. Earlier files with
only `probs` and `labels` remain readable. `wairc artifact validate-run` checks
the versioned class, epoch, and metric metadata against `run-manifest-v1` while
allowing absent metadata in historical files. Single-model manifests use
`artifact-index-v3` to verify this file's type, schema, size, and SHA-256 digest.
The role is not added to `artifact-index-v1`, so existing indexed manifests
retain exact compatibility.

STFT cache files written by `DroneSpectrogramDataset` use `cache-v1` metadata
for the `stft-v1` profile, transform dimensions, node count, tensor shape, and
node mask. A cache with mismatched metadata, invalid arrays, or corrupted bytes
is discarded and recomputed. Older cache files containing only `x` and
`node_mask` remain readable when their shape is compatible.

## Artifact inspection

The unified CLI can inspect or validate an artifact without rewriting it:

    wairc artifact inspect outputs/models/model.pth --json
    wairc artifact validate outputs/oof/oof_fold0.npz --json

The command detects checkpoint, OOF, aggregate OOF, validation-prediction,
training-configuration, inference-rule, and STFT cache files,
reuses their existing compatibility loaders, reports the schema and a small
path-redacted summary, and exits non-zero when validation fails. Legacy
unversioned training configurations, checkpoints, OOF files, rules, and
shape-compatible caches are reported as `legacy-unversioned`; the command does
not upgrade or mutate them.

For a completed training output directory, validate the run manifest and its
linked artifacts together:

    wairc artifact validate-run outputs/models/run-manifest.json --json

This read-only check resolves only manifest-declared regular files inside the
manifest directory. It checks that linked checkpoint, OOF, rule,
validation-probability, and versioned training-configuration files use the
expected artifact types, and that public run, argument, class, STFT, fold,
rule `source_files`, best-epoch, and metric metadata agree. When an artifact
index is present, it additionally requires
exact schema-specific declared-artifact coverage and checks the recorded type,
schema when applicable, fold/tag metadata, byte size, and SHA-256 digest. V1
covers checkpoints, OOF files, and rules; v2 also covers validation
probabilities; v3 additionally covers config, history, and K-fold summary
files. V3 entries continue to represent config, history, and summary files as
`auxiliary-file` with no asserted schema; `training-config-v1` linkage is
validated separately before the index's byte-integrity checks. Output
references must be single cross-platform-safe filenames in the manifest
directory. Absolute paths, either directory separator, parent traversal,
control characters, Windows device names and alternate data streams, and
directories in file roles are rejected without echoing the unsafe value. The
JSON summary contains filenames only.

Validation fails before linkage or digest results are trusted when a consumed
JSON document contains a duplicate key, a non-standard non-finite constant, or
an undeclared manifest/index field. Parser and field-closure errors are generic
and path-redacted: they do not repeat the offending key, value, constant, or
selected local manifest path. Existing valid `run-manifest-v1` files, all three
artifact-index versions, and manifests without an index remain compatible.
Historical files that depended on duplicate-key last-value behavior,
`NaN`/`Infinity`, or ignored extension fields are intentionally rejected.

The `checkpoint-v1` envelope requires the model state dictionary, architecture,
class count, positive STFT dimensions, and `stftProfile: "stft-v1"`. Prediction
fails before model construction when these fields are missing or incompatible.
Legacy unversioned checkpoints keep the original fallback behavior for optional
metadata, and are labeled as legacy in memory only; loading them does not
rewrite the source file.

The manifest deliberately excludes absolute input/output paths, usernames,
secrets, and raw dataset identifiers. A Git commit of `unknown` or a dirty
state may occur when Git is unavailable or the run starts from a modified
working tree. Seed capture does not promise bit-for-bit determinism across all
CUDA operators and hardware.

## Verification layers

Data-free checks:

    python -m pytest
    python scripts/smoke_test.py
    python scripts/cpu_compatibility.py
    ruff check src wairc_rf tests scripts
    wairc demo

The synthetic demo writes its generated IQ data, fitted lightweight model,
metrics, and validated submission under `outputs/demo/`. Its exact-match value
only checks deterministic synthetic separability and must not be reported as a
real-data benchmark or competition result.

The CPU compatibility probe runs the stable interleaved and native-complex
`stft-v1` paths with exact equality, then performs a randomly initialized
ResNet18 forward pass explicitly on `torch.device("cpu")`. It also traces that
no-weights model with TorchScript on CPU, executes the traced graph, and checks
that its finite logits remain numerically close to the eager result. GitHub
Actions runs this probe on Python 3.10, 3.11, and 3.12; it does not download
weights or require competition data. The TorchScript check is a compatibility
probe, not a change to the competition training or inference entry points.

For a machine-readable synthetic check, run:

    wairc benchmark run --profile cpu-smoke

The benchmark writes `benchmark-manifest.json` and `benchmark-report.json`
under `outputs/benchmark/` by default. The manifest captures the generator
version, seed, sample rate, node count, class mapping, noise and missing-node
pattern, and the exact `stft-v1` feature parameters. The report records
synthetic exact-match metrics and a SHA-256 deterministic signature over the
manifest and deterministic metrics; runtime is intentionally not part of that
signature. This verifies the public CPU workflow only and does not estimate
real RF or competition performance.

The controlled `robustness-small` profile uses the same clean training split
for ten test conditions: the default periodic missing-node baseline, an
all-nodes-present control, a higher noise standard deviation of `0.20`, node 0
missing, node 1 missing, node 2 missing, a `180 Hz` frequency offset, a
32-sample timing offset, a `0.5` signal gain, and a combined condition that
applies the noise, frequency, timing, and gain controls together. Its report keeps the
metrics and relative artifacts nested under each condition, so the comparison
does not depend on local absolute paths.

For a human-readable review artifact, render the report without copying local
paths into the document:

    wairc benchmark verify-report outputs/benchmark/benchmark-report.json
    wairc benchmark summarize outputs/benchmark/benchmark-report.json

Both commands validate the report's relative manifest/artifact references,
the report-to-manifest profile and seed linkage, and the deterministic SHA-256
over the manifest and metrics. Summary rendering stops before writing output
when validation fails. This detects inconsistent local records but is not a
publisher-authentication mechanism.

To check the generated result files as well as the report/manifest pair, run:

    wairc benchmark verify-run outputs/benchmark

Add `--json` for machine-readable output. This command checks all metrics and
submission artifacts declared by the report, then recomputes exact-match
accuracy, macro F1, and per-class recall from each submission against the fixed
synthetic truth after enforcing the synthetic one- or two-label prediction
rule. The recorded threshold is compared between the metrics file and report
only; it is not independently recomputed. Verification does not
need competition data, generated IQ, private labels, or model contents, and it
does not load `model.joblib` or establish origin or authenticity. The existing
`benchmark-manifest-v1` and `benchmark-report-v1` schemas, deterministic
signature, and `verify-report` behavior remain compatible.

Keep `benchmark-report.json` together with its original
`benchmark-manifest.json`. Report/manifest pairs from earlier releases remain
supported; a report without its manifest cannot be verified or summarized.

Data-backed checks:

    python -m src.train_spectrogram_kfold --tag r34 --arch resnet34 --fold 0 --epochs 1 --num-workers 0
    python -m src.search_spectrogram_kfold_thresholds --tags r34
    python -m src.predict_spectrogram_kfold --tags r34
    python -m src.validate_submission outputs/submissions/submission_spectrogram_kfold.txt

The data-backed commands are intentionally manual. They require the
competition dataset, model downloads when pretrained weights are missing,
and enough CPU/GPU resources.

## Compatibility rule

Before changing STFT, labels, fold splitting, thresholds, ensemble weighting,
checkpoint metadata, or submission serialization, compare the old and new
behavior on the same synthetic or saved input. Record shape, dtype, maximum
absolute difference where meaningful, and the resulting submission diff.

For `oof-aggregate-v1`, the compatibility comparison preserves the output
filename and historical array names. Probabilities are still serialized as
`float16`, labels as `int8`, and sample IDs as `int64`; only validated metadata
arrays are added.
