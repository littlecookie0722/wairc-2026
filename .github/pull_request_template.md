## Summary

Describe what changed and why.

## Compatibility

- [ ] STFT behavior is unchanged or explicitly documented.
- [ ] Label mapping is unchanged.
- [ ] Checkpoint and submission contracts are unchanged or explicitly documented.
- [ ] Archived baselines are preserved.

## Verification

Commands run:

    python -m pytest
    python scripts/smoke_test.py
    python scripts/cpu_compatibility.py
    ruff check src wairc_rf tests scripts
    python -m compileall -q src wairc_rf archived_baselines

Data-backed checks, if applicable:

## Risks and follow-up

Describe known limitations, data assumptions, and reproducibility differences.

