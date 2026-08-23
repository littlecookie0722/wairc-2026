import json

from src.train_spectrogram_kfold import build_completed_run_outputs, build_kfold_summary


def test_completed_run_outputs_declare_every_fold_history_and_artifact(tmp_path):
    results = [
        {
            "fold": 0,
            "model_path": str(tmp_path / "best_model_r34_fold0.pth"),
            "oof_path": str(tmp_path / "oof_r34_fold0.npz"),
            "history_path": str(tmp_path / "history_r34_fold0.json"),
        },
        {
            "fold": 1,
            "model_path": str(tmp_path / "best_model_r34_fold1.pth"),
            "oof_path": str(tmp_path / "oof_r34_fold1.npz"),
            "history_path": str(tmp_path / "history_r34_fold1.json"),
        },
    ]

    outputs = build_completed_run_outputs(
        results,
        summary_path=tmp_path / "summary_r34.json",
        config_path=tmp_path / "config_r34.json",
    )

    assert outputs == {
        "summary": "summary_r34.json",
        "config": "config_r34.json",
        "folds": [0, 1],
        "checkpoints": ["best_model_r34_fold0.pth", "best_model_r34_fold1.pth"],
        "oof": ["oof_r34_fold0.npz", "oof_r34_fold1.npz"],
        "history": ["history_r34_fold0.json", "history_r34_fold1.json"],
    }

    summary = build_kfold_summary(results)
    serialized = json.dumps(summary)
    assert [record["model_path"] for record in summary] == [
        "best_model_r34_fold0.pth",
        "best_model_r34_fold1.pth",
    ]
    assert [record["oof_path"] for record in summary] == [
        "oof_r34_fold0.npz",
        "oof_r34_fold1.npz",
    ]
    assert all("history_path" not in record for record in summary)
    assert str(tmp_path) not in serialized
