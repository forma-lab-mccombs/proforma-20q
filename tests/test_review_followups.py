"""Follow-ups from independent reviews of merged PRs (one section per item)."""
from __future__ import annotations

import pytest

from proforma20q.gated import (
    ARTIFACTS_REPO, GatedArtifactError, HubHTTPError, hf_download, list_repo_files,
)
from test_build_gate_robustness import FORMA_MODEL_REPO, REG_REMOTE, _http_error, _stub_download


# --- 1. a plain 404 / missing revision is "does not contain" ----------------

def _plain_404_variants():
    errors = pytest.importorskip("huggingface_hub.errors")
    out = [_http_error(errors.HfHubHTTPError, "404 (test)", 404)]
    rev = getattr(errors, "RevisionNotFoundError", None)
    if rev is not None:
        out.append(_http_error(rev, "revision not found (test)", 404))
    return out


def test_plain_404_on_download_is_absent_not_http_refused(monkeypatch):
    for exc in _plain_404_variants():
        _stub_download(monkeypatch, exc)
        with pytest.raises(GatedArtifactError, match="does not contain") as e:
            hf_download(FORMA_MODEL_REPO, REG_REMOTE, repo_type="model")
        assert not isinstance(e.value, HubHTTPError)
        assert "not a missing file" not in str(e.value)


def test_plain_404_on_listing_is_absent_not_http_refused(monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    for exc in _plain_404_variants():
        class _Api:
            def list_repo_files(self, *a, _exc=exc, **k):
                raise _exc
        monkeypatch.setattr(hub, "HfApi", lambda *a, **k: _Api())
        with pytest.raises(GatedArtifactError, match="does not contain") as e:
            list_repo_files(ARTIFACTS_REPO, repo_type="dataset")
        assert not isinstance(e.value, HubHTTPError)
        assert "not a missing file" not in str(e.value)


# --- 2. a definite report-drift failure wins over NOT VERIFIED --------------

def _unreachable(monkeypatch):
    httpx = pytest.importorskip("httpx")
    _stub_download(monkeypatch, httpx.ProxyError("403 Forbidden"))


def test_report_drift_incomplete_view_beats_not_verified(tmp_path, monkeypatch, capsys):
    from proforma20q.build import write_provenance
    from proforma20q.cli import main
    from test_build_gate_robustness import SUFFIX, _make_processed

    built = _make_processed(tmp_path / "processed")
    write_provenance(built, SUFFIX, rebuilding=("tuple",), completed=("tabular",),
                     reg_stats={"space": "canonical", "written_md5": "0" * 32})
    _unreachable(monkeypatch)
    rc = main(["report-drift", "--processed", str(built)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "VERDICT: FAIL" in out and "VERDICT: NOT VERIFIED" not in out
    assert "INCOMPLETE: the tuple view" in out
    assert "Could not reach the Hugging Face Hub" in out        # the reason survives as a note


def test_report_drift_missing_artifact_beats_not_verified(tmp_path, monkeypatch, capsys):
    from proforma20q.cli import main
    from test_build_gate_robustness import SUFFIX, _make_processed

    built = _make_processed(tmp_path / "processed")
    (built / f"tabular_test__{SUFFIX}.parquet").unlink()
    _unreachable(monkeypatch)
    rc = main(["report-drift", "--processed", str(built)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "VERDICT: FAIL" in out and "VERDICT: NOT VERIFIED" not in out
    assert "Could not reach the Hugging Face Hub" in out


def test_report_drift_without_a_failure_is_still_not_verified(tmp_path, monkeypatch, capsys):
    from proforma20q.cli import main
    from test_build_gate_robustness import _make_processed

    built = _make_processed(tmp_path / "processed")
    _unreachable(monkeypatch)
    assert main(["report-drift", "--processed", str(built)]) == 3
    assert "VERDICT: NOT VERIFIED" in capsys.readouterr().out


# --- 3. build provenance ordering and the transient-PermissionError retry ---

from test_build_gate_robustness import SUFFIX, raw_path  # noqa: E402,F401  (fixture)


def test_incomplete_record_precedes_the_statistics_file(tmp_path, raw_path, monkeypatch):
    """A call killed while the statistics file is being written must already
    have replaced the old sidecar (which vouched for the old tabular view)."""
    import pandas as pd
    from proforma20q.build import build, read_provenance

    out = tmp_path / "proc"
    build(raw_path, out, which=("tabular",), verbose=False)
    assert "tabular" in read_provenance(out, SUFFIX)["views"]

    real = pd.DataFrame.to_parquet

    def _dies_on_stats(self, path, *a, **k):
        if "regularization_stats" in str(path):
            raise MemoryError("killed while writing the statistics (test)")
        return real(self, path, *a, **k)

    monkeypatch.setattr(pd.DataFrame, "to_parquet", _dies_on_stats)
    with pytest.raises(MemoryError):
        build(raw_path, out, which=("tabular",), verbose=False)
    prov = read_provenance(out, SUFFIX)
    assert "tabular" in prov["views_incomplete"]
    assert "tabular" not in (prov.get("views") or {})


def test_provenance_write_retries_a_transient_permission_error(tmp_path, monkeypatch):
    import os
    from proforma20q.build import read_provenance, write_provenance

    real, calls = os.replace, {"n": 0}

    def _flaky(src, dst):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise PermissionError(13, "held by the indexer (test)")
        return real(src, dst)

    monkeypatch.setattr(os, "replace", _flaky)
    write_provenance(tmp_path, SUFFIX, reg_stats={"space": "canonical"})
    assert calls["n"] == 3
    assert read_provenance(tmp_path, SUFFIX)["suffix"] == SUFFIX


def test_provenance_write_still_raises_when_the_lock_persists(tmp_path, monkeypatch):
    import os
    from proforma20q.build import write_provenance

    def _always(src, dst):
        raise PermissionError(13, "held (test)")

    monkeypatch.setattr(os, "replace", _always)
    with pytest.raises(PermissionError):
        write_provenance(tmp_path, SUFFIX, reg_stats={"space": "canonical"})
