"""Misleading failure modes in the build / gated-artifact / drift-report path.

Each test pins one way the tooling used to say something untrue about a build:

* a network failure reported as a changed repository (and answered with advice
  to build in a different target space), or surfacing as a traceback with the
  exit code of a real drift FAIL;
* a login command that no longer exists;
* nothing on disk recording which target space a build is in, a local
  statistics file announced as "the published canonical statistics" without a
  hash check, and a ``--reference`` PASS readable as canonical verification;
* exit codes that did not mean what the documentation says -- FAIL for a view
  that was never built, 0 for a run that compared nothing.

Hermetic: synthetic fixtures only, and every Hugging Face entry point is
stubbed. An autouse fixture makes any un-stubbed fetch fail the test rather than
reach the network.
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fixtures import synthetic_raw
from proforma20q.checksums import (
    reference_record, report_drift, verify_checksums, write_checksums,
)
from proforma20q.cli import main
from proforma20q.gated import (
    ARTIFACTS_REPO, FORMA_MODEL_REPO, GatedArtifactError, hf_download,
    list_repo_files, md5sum,
)
from proforma20q.schema import PARQUET_ENGINE

SUFFIX = "pf_full__r14_node_optionD_indfe_val8"
REG_REMOTE = "reference/regularization_stats.parquet"


# --------------------------------------------------------------------------- #
# Fixtures and stubs
# --------------------------------------------------------------------------- #
@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Any fetch a test did not stub is a bug in the test, not a download."""
    try:
        import huggingface_hub as hub
    except ImportError:
        return

    def _refuse(*a, **k):
        raise AssertionError("a test reached for the network (un-stubbed Hub call)")

    monkeypatch.setattr(hub, "hf_hub_download", _refuse)
    monkeypatch.setattr(hub, "HfApi", _refuse)
    monkeypatch.delenv("HF_ENDPOINT", raising=False)


def _stub_download(monkeypatch, exc):
    """Make ``hf_hub_download`` raise ``exc`` -- what the real one raises for
    the failure being simulated."""
    hub = pytest.importorskip("huggingface_hub")

    def _raise(*a, **k):
        raise exc

    monkeypatch.setattr(hub, "hf_hub_download", _raise)


class _Resp:
    """Just enough of a response for ``HfHubHTTPError`` to be built."""

    def __init__(self, status_code):
        self.status_code = status_code
        self.headers = {}
        self.text = ""
        self.url = "https://huggingface.co/(test)"
        self.request = None


def _http_error(cls, message, status_code):
    response = _Resp(status_code)
    try:
        return cls(message, response=response)
    except TypeError:  # pragma: no cover - older huggingface_hub signature
        exc = cls(message)
        exc.response = response
        return exc


def _not_cached(cause=None):
    """``LocalEntryNotFoundError`` exactly as ``hf_hub_download`` raises it when
    the HEAD request got no usable answer and the file is not in the cache."""
    errors = pytest.importorskip("huggingface_hub.errors")
    exc = errors.LocalEntryNotFoundError(
        "An error happened while trying to locate the file on the Hub and we "
        "cannot find the requested files in the local cache.")
    exc.__cause__ = cause
    return exc


def _network_failures():
    """(id, factory) for each way a request can fail to get an answer."""
    def connect_refused():
        httpx = pytest.importorskip("httpx")
        return _not_cached(httpx.ConnectError("[Errno 111] Connection refused (test)"))

    def timeout():
        httpx = pytest.importorskip("httpx")
        return _not_cached(httpx.ConnectTimeout("timed out (test)"))

    def proxy_refused():
        # hf_hub_download re-raises a proxy failure bare; it is not an OSError
        httpx = pytest.importorskip("httpx")
        return httpx.ProxyError("403 Forbidden")

    def dns():
        return ConnectionError("name resolution failed (test)")

    def read_dropped():
        httpx = pytest.importorskip("httpx")
        return httpx.ReadError("connection reset mid-download (test)")

    return [("connect_refused", connect_refused), ("timeout", timeout),
            ("proxy_refused", proxy_refused), ("dns", dns),
            ("read_dropped", read_dropped)]


NETWORK_FAILURES = [pytest.param(f, id=i) for i, f in _network_failures()]


def _tabular_frame(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 40
    return pd.DataFrame({
        "firm_id": [f"{i:05d}" for i in range(n)],
        "quarter": pd.period_range("2010Q1", periods=n, freq="Q").to_timestamp(how="end"),
        "niq_level_0": rng.standard_normal(n),
        "niq_yoy_0": rng.standard_normal(n),
        "niq_t1": rng.standard_normal(n),
        "revtq_level_0": rng.standard_normal(n),
        "revtq_t4": rng.standard_normal(n),
        "indff48_0": rng.integers(0, 2, n).astype("float32"),
    })


def _write_reg_stats(p: Path, shift: float = 0.0) -> Path:
    """A small, well-formed statistics file at ``p`` (not the published one)."""
    pd.DataFrame({
        "quarter": pd.period_range("2010Q1", periods=3, freq="Q").to_timestamp(how="end"),
        "mu": [0.0 + shift, 0.1, 0.2], "sigma": [1.0, 1.0, 1.0],
        "feature": ["niq", "revtq", "niq"], "k": [1.0, 1.0, 1.0],
    }).to_parquet(p, engine=PARQUET_ENGINE, index=False)
    return p


def _make_processed(dirpath: Path, *, views=("tabular",), seeds=(1, 2, 3),
                    tuple_splits=("train", "val", "test")) -> Path:
    """A synthetic, well-named build: the statistics file plus the given views.
    No id maps are written, so the id-map check does not enter these tests."""
    dirpath.mkdir(parents=True, exist_ok=True)
    _write_reg_stats(dirpath / f"regularization_stats__{SUFFIX}.parquet")
    if "tabular" in views:
        for split, seed in zip(("train", "val", "test"), seeds):
            _tabular_frame(seed).to_parquet(
                dirpath / f"tabular_{split}__{SUFFIX}.parquet",
                engine=PARQUET_ENGINE, index=False)
    if "tuple" in views:
        for i, split in enumerate(tuple_splits):
            pd.DataFrame({"firm_id": [0, 1], "account_id": [0, 1], "quarter": [1, 2],
                          "value": [1.0 + i, 2.0], "industry_id": [0, 0]}).to_parquet(
                dirpath / f"tuple_{split}__{SUFFIX}.parquet",
                engine=PARQUET_ENGINE, index=False)
    return dirpath


@pytest.fixture(scope="module")
def raw_path(tmp_path_factory):
    p = tmp_path_factory.mktemp("raw") / "compustat_fundq.parquet"
    synthetic_raw().to_parquet(p, engine="fastparquet", index=False)
    return p


@pytest.fixture()
def empty_reference_dir(tmp_path, monkeypatch):
    """Point the local-override directory at an empty scratch dir, so whether a
    developer's checkout happens to hold a statistics file cannot change what
    these tests observe."""
    import proforma20q.config as cfg
    ref = tmp_path / "reference"
    ref.mkdir()
    monkeypatch.setattr(cfg, "REFERENCE_DIR", ref)
    return ref


def _build_must_not_run(monkeypatch):
    def _boom(*a, **k):
        raise AssertionError("the build started")
    monkeypatch.setattr("proforma20q.build.build", _boom)


# --------------------------------------------------------------------------- #
# F07 -- a network failure is not a changed repository, and not a drift FAIL
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("failure", NETWORK_FAILURES)
def test_a_network_failure_is_reported_as_the_network(monkeypatch, failure):
    """Offline, ``hf_hub_download`` raises ``LocalEntryNotFoundError`` -- a
    subclass of ``EntryNotFoundError`` -- so the fetch used to say the
    repository "does not contain" the file and that its "layout may have
    changed". Behind a refusing proxy it raises ``httpx.ProxyError``, which
    nothing caught at all. Both must arrive as the one error that says: could
    not reach the Hub, at this host."""
    from proforma20q.gated import HubUnreachableError

    _stub_download(monkeypatch, failure())
    with pytest.raises(HubUnreachableError) as e:
        hf_download(FORMA_MODEL_REPO, REG_REMOTE, repo_type="model")
    msg = str(e.value)
    assert "could not reach" in msg.lower() and "hugging face" in msg.lower()
    assert "huggingface.co" in msg and e.value.host == "huggingface.co"
    assert "does not contain" not in msg
    assert "layout may have changed" not in msg
    # a network problem is never a reason to build in another target space
    assert "estimate" not in msg
    # still the class every existing caller catches
    assert isinstance(e.value, GatedArtifactError)


def test_the_network_error_names_a_mirror_host(monkeypatch):
    """With ``HF_ENDPOINT`` set the request never goes to huggingface.co, so
    naming huggingface.co would send the user to check the wrong machine."""
    httpx = pytest.importorskip("httpx")
    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.example.org/")
    _stub_download(monkeypatch, _not_cached(httpx.ConnectError("refused (test)")))
    with pytest.raises(GatedArtifactError) as e:
        hf_download(FORMA_MODEL_REPO, REG_REMOTE, repo_type="model")
    assert "hf-mirror.example.org" in str(e.value)
    assert e.value.host == "hf-mirror.example.org"


def test_offline_mode_is_reported_as_offline_mode(monkeypatch):
    """``HF_HUB_OFFLINE=1`` with an empty cache raises the same
    ``LocalEntryNotFoundError`` with no cause. It is a local setting, and the
    message has to name it."""
    hub = pytest.importorskip("huggingface_hub")
    from proforma20q.gated import HubUnreachableError

    monkeypatch.setattr(hub.constants, "HF_HUB_OFFLINE", True)
    _stub_download(monkeypatch, _not_cached(None))
    with pytest.raises(HubUnreachableError) as e:
        hf_download(FORMA_MODEL_REPO, REG_REMOTE, repo_type="model")
    assert "HF_HUB_OFFLINE" in str(e.value)
    assert "does not contain" not in str(e.value)
    assert e.value.kind == "offline_mode"


def test_a_hub_5xx_is_not_a_changed_repository(monkeypatch):
    """A 503 from the Hub (or a gateway) also arrives wrapped in
    ``LocalEntryNotFoundError``. The Hub was reached; it just did not answer
    usefully -- which is still not "the file is gone"."""
    errors = pytest.importorskip("huggingface_hub.errors")
    from proforma20q.gated import HubUnreachableError

    _stub_download(monkeypatch, _not_cached(
        _http_error(errors.HfHubHTTPError, "service unavailable (test)", 503)))
    with pytest.raises(HubUnreachableError) as e:
        hf_download(FORMA_MODEL_REPO, REG_REMOTE, repo_type="model")
    assert "HTTP 503" in str(e.value)
    assert "does not contain" not in str(e.value)
    assert e.value.kind == "server"


def test_a_403_behind_the_cache_miss_is_still_the_access_hint(monkeypatch):
    """The other thing ``LocalEntryNotFoundError`` can wrap is a 403. That one
    IS an access problem and must keep its own remedy -- the network branch
    must not swallow it."""
    errors = pytest.importorskip("huggingface_hub.errors")
    from proforma20q.gated import HubUnreachableError

    _stub_download(monkeypatch, _not_cached(
        _http_error(errors.HfHubHTTPError, "forbidden (test)", 403)))
    with pytest.raises(GatedArtifactError) as e:
        hf_download(FORMA_MODEL_REPO, REG_REMOTE, repo_type="model")
    assert not isinstance(e.value, HubUnreachableError)
    assert "Request access" in str(e.value) and "HF_TOKEN" in str(e.value)


def test_a_file_the_repo_really_lacks_is_still_reported_as_absent(monkeypatch):
    """The fix must not overcorrect: a 404 for the file, answered by the Hub,
    is a genuine "does not contain" and is not a network error."""
    errors = pytest.importorskip("huggingface_hub.errors")
    from proforma20q.gated import HubUnreachableError

    cls = getattr(errors, "RemoteEntryNotFoundError", errors.EntryNotFoundError)
    try:
        exc = _http_error(cls, "404 entry not found (test)", 404)
    except Exception:  # pragma: no cover - a plain EntryNotFoundError
        exc = cls("404 entry not found (test)")
    _stub_download(monkeypatch, exc)
    with pytest.raises(GatedArtifactError, match="does not contain") as e:
        hf_download(FORMA_MODEL_REPO, REG_REMOTE, repo_type="model")
    assert not isinstance(e.value, HubUnreachableError)


def test_a_full_disk_is_not_reported_as_the_network(monkeypatch):
    """The network clause is deliberately narrower than ``OSError``: a cache
    directory that cannot be written is the user's disk, and calling it "could
    not reach Hugging Face" would be a new mislabel of the same kind."""
    _stub_download(monkeypatch, OSError(28, "No space left on device (test)"))
    with pytest.raises(OSError) as e:
        hf_download(FORMA_MODEL_REPO, REG_REMOTE, repo_type="model")
    assert not isinstance(e.value, GatedArtifactError)


def test_listing_behind_a_proxy_is_a_gated_error_not_a_traceback(monkeypatch):
    """``list_repo_files`` caught ``OSError`` for the offline case, but
    huggingface_hub >= 1.0 raises httpx errors, which are not ``OSError`` --
    so ``scripts/download_artifacts.py`` died with a traceback."""
    hub = pytest.importorskip("huggingface_hub")
    httpx = pytest.importorskip("httpx")
    from proforma20q.gated import HubUnreachableError

    class _Api:
        def list_repo_files(self, *a, **k):
            raise httpx.ProxyError("407 Proxy Authentication Required (test)")

    monkeypatch.setattr(hub, "HfApi", lambda *a, **k: _Api())
    with pytest.raises(HubUnreachableError) as e:
        list_repo_files(ARTIFACTS_REPO, repo_type="dataset")
    assert ARTIFACTS_REPO in str(e.value) and "huggingface.co" in str(e.value)
    assert e.value.kind == "proxy"


def test_a_proxy_url_with_credentials_is_not_echoed(monkeypatch):
    """Error text is printed; a proxy URL can carry ``user:password@``."""
    httpx = pytest.importorskip("httpx")
    _stub_download(monkeypatch, httpx.ProxyError(
        "cannot connect to proxy http://alice:hunter2@proxy.example:3128 (test)"))
    with pytest.raises(GatedArtifactError) as e:
        hf_download(FORMA_MODEL_REPO, REG_REMOTE, repo_type="model")
    assert "hunter2" not in str(e.value) and "alice" not in str(e.value)


@pytest.mark.parametrize("failure", NETWORK_FAILURES)
def test_build_offline_says_could_not_reach_and_never_suggests_estimate(
        tmp_path, monkeypatch, capsys, empty_reference_dir, failure):
    """`build` used to answer a dead network with "the repository layout may
    have changed ... alternatively pass --reg-stats estimate" -- advice to
    build a NON-comparable target space because of a connectivity problem --
    or, behind a proxy, a traceback and exit 1."""
    raw = tmp_path / "compustat_fundq.parquet"
    raw.write_bytes(b"not read: the build must stop before the panel is opened")
    _stub_download(monkeypatch, failure())
    _build_must_not_run(monkeypatch)

    rc = main(["build", "--raw", str(raw), "--out", str(tmp_path / "out")])
    err = capsys.readouterr().err
    assert rc == 2, "a missing precondition, not a drift failure (1)"
    assert "could not reach Hugging Face (huggingface.co)" in err
    assert "estimate" not in err
    assert "layout may have changed" not in err
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").iterdir())


def test_build_with_a_closed_gate_keeps_its_own_message(
        tmp_path, monkeypatch, capsys, empty_reference_dir):
    """The access case is a different problem with a different remedy, and its
    message is unchanged: the network branch is an addition, not a rewrite."""
    errors = pytest.importorskip("huggingface_hub.errors")
    raw = tmp_path / "compustat_fundq.parquet"
    raw.write_bytes(b"x")
    _stub_download(monkeypatch, _http_error(errors.GatedRepoError, "gated (test)", 403))
    _build_must_not_run(monkeypatch)

    rc = main(["build", "--raw", str(raw), "--out", str(tmp_path / "out")])
    err = capsys.readouterr().err
    assert rc == 2
    assert "Request access" in err
    assert "could not reach" not in err.lower()


@pytest.mark.parametrize("failure", NETWORK_FAILURES)
def test_report_drift_offline_prints_not_verified_and_exits_3(
        tmp_path, monkeypatch, capsys, failure):
    """Behind a refusing proxy `report-drift` crashed with a traceback and
    exit 1 -- the code of a real drift FAIL -- and never printed NOT VERIFIED.
    Offline it printed NOT VERIFIED but blamed the repository layout. Either
    way the verdict is NOT VERIFIED, exit 3, and the reason is the network."""
    built = _make_processed(tmp_path / "processed")
    _stub_download(monkeypatch, failure())

    rc = main(["report-drift", "--processed", str(built)])
    out = capsys.readouterr().out
    assert rc == 3
    assert "VERDICT: NOT VERIFIED" in out
    assert "could not reach Hugging Face (huggingface.co)" in out
    assert "not a pass" in out.lower()
    assert "does not contain" not in out and "layout may have changed" not in out
    # the offline alternative is offered for what it is
    assert "--reference" in out
    assert "not verification" in out and "published canonical statistics" in out


def test_report_drift_records_why_it_is_not_verified(tmp_path, monkeypatch):
    httpx = pytest.importorskip("httpx")
    built = _make_processed(tmp_path / "processed")
    _stub_download(monkeypatch, httpx.ProxyError("403 Forbidden"))
    rep = report_drift(built, SUFFIX)
    assert rep["_pass"] is False
    assert rep["_not_verified_kind"] == "network"
    assert rep["_hub_host"] == "huggingface.co"


# --------------------------------------------------------------------------- #
# F06 -- the login command in the access hint has to exist
# --------------------------------------------------------------------------- #
def test_the_access_hint_names_a_login_command_that_exists(monkeypatch):
    """`huggingface-cli login` is a stub that exits 1 in the pinned
    huggingface_hub and is gone in later releases. The command is `hf auth
    login`; HF_TOKEN is the route that works on every version."""
    errors = pytest.importorskip("huggingface_hub.errors")
    _stub_download(monkeypatch, _http_error(errors.GatedRepoError, "gated (test)", 403))
    with pytest.raises(GatedArtifactError) as e:
        hf_download(FORMA_MODEL_REPO, REG_REMOTE, repo_type="model")
    lines = [ln.strip() for ln in str(e.value).splitlines()]
    assert "hf auth login" in lines
    assert "huggingface-cli login" not in lines, "must not be offered as the command"
    assert "HF_TOKEN" in str(e.value)


# --------------------------------------------------------------------------- #
# F08 -- which target space is this build in?
# --------------------------------------------------------------------------- #
def test_a_local_stats_file_that_is_not_the_published_one_is_refused(empty_reference_dir):
    """`ensure_canonical_reg_stats` returned a local file before any hash
    check, so any parquet dropped at the override path became "the published
    canonical statistics"."""
    import proforma20q.config as cfg
    from proforma20q.gated import LocalArtifactMismatchError

    local = _write_reg_stats(cfg.canonical_reg_stats_path())
    assert local.parent == empty_reference_dir
    assert md5sum(local) != cfg.REG_STATS_MD5

    with pytest.raises(LocalArtifactMismatchError) as e:
        cfg.ensure_canonical_reg_stats()
    msg = str(e.value)
    assert md5sum(local) in msg and cfg.REG_STATS_MD5 in msg
    assert "NOT the published canonical statistics" in msg
    # the deliberate route stays open, and is named
    assert "--reg-stats <path>" in msg


def test_a_tag_specific_local_file_is_held_to_the_same_pin(empty_reference_dir):
    """The tag-specific override is looked up first. It is still handed back
    as *canonical*, so it is still checked."""
    import proforma20q.config as cfg
    from proforma20q.gated import LocalArtifactMismatchError

    local = _write_reg_stats(cfg.canonical_reg_stats_path("my_tag"))
    assert local.name != cfg.canonical_reg_stats_path().name
    with pytest.raises(LocalArtifactMismatchError) as e:
        cfg.ensure_canonical_reg_stats("my_tag")
    # It refuses rather than falling through -- and says which file it found,
    # that it is not the published one, and what removing it would do.
    msg = str(e.value)
    assert str(local) in msg and "TAG-SPECIFIC" in msg and "'my_tag'" in msg
    assert md5sum(local) in msg and cfg.REG_STATS_MD5 in msg
    assert "remove or rename that file" in msg
    assert "the published file, fetched and md5-verified" in msg

    # with a canonical-tag copy present, that is what removing it falls back to
    canon = _write_reg_stats(cfg.canonical_reg_stats_path(), shift=1.0)
    with pytest.raises(LocalArtifactMismatchError) as e:
        cfg.ensure_canonical_reg_stats("my_tag")
    assert str(local) in str(e.value).split("TAG-SPECIFIC")[0]
    assert f"the canonical-tag copy {canon}" in str(e.value)


def test_a_local_copy_of_the_published_file_is_used_without_a_fetch(
        empty_reference_dir, monkeypatch):
    """The override itself survives: a byte-identical local copy is returned,
    and the network is never touched (the autouse stub would fail the test)."""
    import proforma20q.config as cfg

    local = _write_reg_stats(cfg.canonical_reg_stats_path())
    # stand-in for "this file is the published one": the pin is its digest
    monkeypatch.setattr(cfg, "REG_STATS_MD5", md5sum(local))
    assert cfg.ensure_canonical_reg_stats() == local
    assert cfg.reg_stats_file_is_canonical(local) == (True, md5sum(local))


def test_build_does_not_announce_a_mismatched_local_file_as_pinned(
        tmp_path, monkeypatch, capsys, empty_reference_dir):
    """The CLI printed "Reg-stats: PINNED to the published canonical
    statistics" for whatever file was at the override path."""
    import proforma20q.config as cfg

    _write_reg_stats(cfg.canonical_reg_stats_path())
    raw = tmp_path / "compustat_fundq.parquet"
    raw.write_bytes(b"x")
    _build_must_not_run(monkeypatch)

    rc = main(["build", "--raw", str(raw), "--out", str(tmp_path / "out")])
    cap = capsys.readouterr()
    assert rc == 2
    assert "PINNED" not in cap.out
    assert "NOT the published canonical statistics" in cap.err
    assert "estimate" not in cap.err


def test_build_rejects_a_reg_stats_path_that_does_not_exist(tmp_path, monkeypatch, capsys):
    raw = tmp_path / "compustat_fundq.parquet"
    raw.write_bytes(b"x")
    _build_must_not_run(monkeypatch)
    rc = main(["build", "--raw", str(raw), "--out", str(tmp_path / "out"),
               "--reg-stats", str(tmp_path / "nope.parquet")])
    assert rc == 2
    assert "no such file" in capsys.readouterr().err


_PROVENANCE_KEYS = {"schema_version", "suffix", "dataset_tag", "package_version",
                    "built_at", "reg_stats", "views"}
_REG_KEYS = {"space", "source_path", "source_md5", "canonical_pin_md5",
             "matches_canonical_pin", "written_file", "written_md5"}
_VIEW_KEYS = {"built_at", "package_version", "reg_stats_space", "reg_stats_source_path",
              "reg_stats_source_md5", "reg_stats_written_md5"}


def _leaves(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _leaves(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _leaves(v)
    else:
        yield obj


def test_build_writes_a_provenance_sidecar(tmp_path, raw_path):
    """An estimate build and a canonical build write identically named files.
    The sidecar is the record of which this is -- and it holds hashes, names,
    versions and timestamps only."""
    import proforma20q
    from proforma20q.build import build, provenance_path, read_provenance
    from proforma20q.config import REG_STATS_MD5

    out = tmp_path / "proc"
    written = build(raw_path, out, dataset_tag="prov", which=("tabular",), verbose=False)
    suffix = "pf_full__prov"

    sidecar = out / f"build_provenance__{suffix}.json"
    assert sidecar.exists() and provenance_path(out, suffix) == sidecar
    assert written["provenance"] == sidecar

    prov = read_provenance(out, suffix)
    assert set(prov) == _PROVENANCE_KEYS
    assert set(prov["reg_stats"]) == _REG_KEYS
    assert prov["schema_version"] == 1 and prov["suffix"] == suffix
    assert prov["dataset_tag"] == "prov"
    assert prov["package_version"] == proforma20q.__version__
    datetime.strptime(prov["built_at"], "%Y-%m-%dT%H:%M:%SZ")
    reg = prov["reg_stats"]
    assert reg["space"] == "estimate"
    assert reg["source_path"] is None and reg["source_md5"] is None
    assert reg["matches_canonical_pin"] is None
    assert reg["canonical_pin_md5"] == REG_STATS_MD5
    assert reg["written_file"] == written["reg_stats"].name
    assert reg["written_md5"] == md5sum(written["reg_stats"])
    # which views were built
    assert list(prov["views"]) == ["tabular"]
    assert set(prov["views"]["tabular"]) == _VIEW_KEYS
    # a call that finished leaves nothing marked incomplete (the key is absent)
    assert "views_incomplete" not in prov

    # No Compustat-derived value: every leaf is a string, a bool, null, or the
    # schema version. Not a float, and not a count.
    for leaf in _leaves(prov):
        assert leaf is None or isinstance(leaf, (str, bool)) or leaf == 1, leaf
    assert not any(isinstance(leaf, float) for leaf in _leaves(prov))


def test_provenance_calls_a_build_canonical_only_when_the_bytes_match(
        tmp_path, raw_path, monkeypatch):
    """`canonical` is decided by the statistics file's md5 against the pin --
    not by a flag, and not by a file name."""
    import proforma20q.config as cfg
    from proforma20q.build import build, read_provenance, target_space

    base = build(raw_path, tmp_path / "est", dataset_tag="a", which=("tabular",),
                 verbose=False)
    frozen = tmp_path / "regularization_stats__pf_full__r14_node_optionD_indfe_val8.parquet"
    shutil.copy(base["reg_stats"], frozen)   # canonical-looking NAME, other bytes

    build(raw_path, tmp_path / "custom", dataset_tag="b", which=("tabular",),
          reg_stats=frozen, verbose=False)
    prov = read_provenance(tmp_path / "custom", "pf_full__b")
    assert target_space(prov) == "path"
    assert prov["reg_stats"]["matches_canonical_pin"] is False
    assert prov["reg_stats"]["source_md5"] == md5sum(frozen)
    assert prov["reg_stats"]["source_path"] == str(frozen.resolve())

    # stand-in for "this file is the published one": the pin is its digest
    monkeypatch.setattr(cfg, "REG_STATS_MD5", md5sum(frozen))
    build(raw_path, tmp_path / "canon", dataset_tag="c", which=("tabular",),
          reg_stats=frozen, verbose=False)
    prov = read_provenance(tmp_path / "canon", "pf_full__c")
    assert target_space(prov) == "canonical"
    assert prov["reg_stats"]["matches_canonical_pin"] is True
    assert prov["reg_stats"]["source_path"] is None

    # an in-memory frame has no file to hash, and is not called canonical
    frame = pd.read_parquet(frozen, engine="fastparquet")
    build(raw_path, tmp_path / "mem", dataset_tag="d", which=("tabular",),
          reg_stats=frame, verbose=False)
    assert target_space(read_provenance(tmp_path / "mem", "pf_full__d")) == "in-memory"


def test_provenance_accumulates_views_and_flags_a_mixed_directory(tmp_path, raw_path):
    """One view per call is the documented route on a smaller machine: the
    second call must add to the record, not replace it. And if the two calls
    used different statistics, the directory is mixed and has to say so."""
    from proforma20q.build import build, provenance_lines, read_provenance

    out = tmp_path / "proc"
    suffix = "pf_full__mix"
    first = build(raw_path, out, dataset_tag="mix", which=("tabular",), verbose=False)
    assert list(read_provenance(out, suffix)["views"]) == ["tabular"]
    tab_built_at = read_provenance(out, suffix)["views"]["tabular"]["built_at"]

    build(raw_path, out, dataset_tag="mix", which=("tuple",), verbose=False)
    prov = read_provenance(out, suffix)
    assert list(prov["views"]) == ["tabular", "tuple"]
    assert prov["views"]["tabular"]["built_at"] == tab_built_at   # carried forward
    assert not any("MIXED" in ln for ln in provenance_lines(prov))

    # rebuild only the tuple view against different statistics: the views now
    # come from calls with different --reg-stats, and the record says so. The
    # statistics file (the tabular view's) is left as it was.
    other = pd.read_parquet(first["reg_stats"], engine="fastparquet")
    other["mu"] = other["mu"] + 1.0
    other_path = tmp_path / "other_stats.parquet"
    other.to_parquet(other_path, engine="fastparquet", index=False)
    stats_md5 = md5sum(first["reg_stats"])
    build(raw_path, out, dataset_tag="mix", which=("tuple",), reg_stats=other_path,
          verbose=False)
    prov = read_provenance(out, suffix)
    assert md5sum(first["reg_stats"]) == stats_md5
    assert prov["reg_stats"]["space"] == "estimate"
    assert prov["views"]["tuple"]["reg_stats_space"] == "path"
    assert prov["views"]["tabular"]["reg_stats_space"] == "estimate"
    text = "\n".join(provenance_lines(prov))
    assert "MIXED" in text and "tabular ESTIMATE, tuple PATH" in text

    # a view whose files are gone is not carried forward
    for p in out.glob(f"tabular_*__{suffix}.parquet"):
        p.unlink()
    build(raw_path, out, dataset_tag="mix", which=("tuple",), verbose=False)
    assert list(read_provenance(out, suffix)["views"]) == ["tuple"]


def test_read_provenance_distinguishes_absent_from_unreadable(tmp_path):
    """Absent is "target space unknown" (None). Unreadable is an error -- and
    neither is ever "canonical"."""
    from proforma20q.build import (provenance_lines, provenance_path,
                                   read_provenance, target_space)

    assert read_provenance(tmp_path, SUFFIX) is None
    assert target_space(None) == "unknown"
    text = "\n".join(provenance_lines(None))
    assert "NOT RECORDED" in text and "UNKNOWN" in text

    provenance_path(tmp_path, SUFFIX).write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not a readable provenance record"):
        read_provenance(tmp_path, SUFFIX)
    provenance_path(tmp_path, SUFFIX).write_text('{"views": {}}', encoding="utf-8")
    with pytest.raises(ValueError, match="not a provenance record"):
        read_provenance(tmp_path, SUFFIX)


def test_report_drift_reference_pass_is_labelled_and_shows_provenance(
        tmp_path, raw_path, capsys):
    """`report-drift --reference <dir>` on a re-estimated build printed a bare
    "VERDICT: PASS" -- indistinguishable from verification against the
    published statistics, which it is not."""
    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        assert main(["build", "--raw", str(raw_path), "--out", str(d), "--reg-stats",
                     "estimate", "--which", "tabular", "--no-verify"]) == 0
    build_out = capsys.readouterr().out
    assert "target space : ESTIMATE" in build_out      # the build says it too

    rc = main(["report-drift", "--processed", str(a), "--reference", str(b)])
    out = capsys.readouterr().out
    assert rc == 0
    verdict = [ln for ln in out.splitlines() if "VERDICT:" in ln]
    assert len(verdict) == 1
    assert "PASS" in verdict[0]
    assert ("relative to a local reference, not the published canonical statistics"
            in verdict[0])
    assert "not the published canonical statistics" in out.split("===")[1]   # header
    # both builds' provenance, and what it means for this verdict
    assert "this build provenance" in out and "reference build provenance" in out
    assert out.count("target space : ESTIMATE") == 2
    assert "this build ESTIMATE, reference ESTIMATE" in out
    assert "Only CANONICAL is the published target space" in out


def test_report_drift_says_unknown_for_a_build_with_no_record(tmp_path, capsys):
    """Builds made before the sidecar existed have no record. That is reported
    as unknown -- never defaulted to canonical."""
    a = _make_processed(tmp_path / "a")
    b = _make_processed(tmp_path / "b")
    rc = main(["report-drift", "--processed", str(a), "--reference", str(b)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "NOT RECORDED" in out and "UNKNOWN" in out
    assert "this build UNKNOWN, reference UNKNOWN" in out

    rep = report_drift(a, SUFFIX, published=reference_record(b, SUFFIX))
    assert rep["_provenance"] is None and rep["_reference"] == str(b)


def test_a_pass_against_published_stats_flags_a_non_canonical_build(
        tmp_path, monkeypatch, capsys):
    """Drift statistics measure how far the distributions moved, not which
    target space they are in, so a re-estimated build can sit inside every
    threshold. The verdict stands -- and says what it does not establish."""
    from proforma20q.build import write_provenance
    from proforma20q.checksums import compute_checksums

    built = _make_processed(tmp_path / "processed")
    write_provenance(built, SUFFIX, completed=("tabular",), reg_stats={
        "space": "estimate", "source_path": None, "source_md5": None,
        "matches_canonical_pin": None,
        "written_file": f"regularization_stats__{SUFFIX}.parquet",
        "written_md5": md5sum(built / f"regularization_stats__{SUFFIX}.parquet")})
    out_json = tmp_path / "checksums.json"
    write_checksums(built, SUFFIX, out_path=out_json, download_date="2026-07-02",
                    task_version="r14")
    published = json.loads(out_json.read_text(encoding="utf-8"))
    core = compute_checksums(built, SUFFIX, include_column_stats=True)
    doc = {"suffix": SUFFIX, "artifacts": {
        n: {"n_rows": e["n_rows"], "column_stats": e["column_stats"]}
        for n, e in core["artifacts"].items() if "column_stats" in e}}
    monkeypatch.setattr("proforma20q.checksums.load_published_checksums",
                        lambda *a, **k: published)
    monkeypatch.setattr("proforma20q.checksums.load_canonical_column_stats", lambda: doc)

    rc = main(["report-drift", "--processed", str(built)])
    out = capsys.readouterr().out
    assert rc == 0 and "VERDICT: PASS" in out            # the verdict is unchanged
    assert "target space : ESTIMATE" in out
    assert "recorded target space is ESTIMATE, not the published canonical one" in out
    assert "relative to a local reference" not in out


# --------------------------------------------------------------------------- #
# F10 -- exit codes mean what the documentation says
# --------------------------------------------------------------------------- #
def test_a_tabular_only_build_is_judged_on_the_tabular_view(tmp_path, capsys):
    """`build --which tabular` is the documented advice for a machine that
    cannot hold both views. It used to get "VERDICT: FAIL" and exit 1 because
    the tuple files counted as missing."""
    ref = _make_processed(tmp_path / "ref", views=("tabular", "tuple"))
    built = _make_processed(tmp_path / "built", views=("tabular",))

    rep = report_drift(built, SUFFIX, published=reference_record(ref, SUFFIX))
    assert rep["_pass"] is True
    for split in ("train", "val", "test"):
        assert rep[f"tuple_{split}__{SUFFIX}.parquet"] == {"status": "not_built"}
        assert rep[f"tabular_{split}__{SUFFIX}.parquet"]["pass"] is True
    assert rep["_views_judged"] == ["tabular"]
    assert rep["_views_not_built"] == ["tuple"]

    rc = main(["report-drift", "--processed", str(built), "--reference", str(ref)])
    out = capsys.readouterr().out
    assert rc == 0
    # which view was skipped, and that the verdict covers only what exists
    assert "SKIPPED: the tuple view was not built" in out
    assert "covers only what exists: the tabular view" in out
    assert "VERDICT: PASS (tabular view only)" in out
    assert out.count("not built  tuple_") == 3 and "missing" not in out

    # the bit-exact listing makes the same distinction (and still does not match)
    out_json = tmp_path / "c.json"
    write_checksums(ref, SUFFIX, out_path=out_json, download_date="2026-07-02",
                    task_version="r14")
    ver = verify_checksums(built, SUFFIX,
                           published=json.loads(out_json.read_text(encoding="utf-8")))
    assert ver[f"tuple_test__{SUFFIX}.parquet"]["status"] == "not_built"
    assert ver["all_match"] is False


def test_a_tabular_only_build_that_drifted_still_fails(tmp_path, capsys):
    """Skipping an unbuilt view must not soften anything about the view that
    IS there: real drift is still FAIL, exit 1."""
    ref = _make_processed(tmp_path / "ref", views=("tabular", "tuple"))
    built = _make_processed(tmp_path / "built", views=("tabular",), seeds=(91, 92, 93))

    rc = main(["report-drift", "--processed", str(built), "--reference", str(ref)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "VERDICT: FAIL (tabular view only)" in out
    assert "SKIPPED: the tuple view was not built" in out


def test_a_partly_written_view_is_missing_not_skipped(tmp_path, capsys):
    """Only a view with NO files is "not built". One with some of its files is
    a broken build, and its absent artifacts fail as before."""
    ref = _make_processed(tmp_path / "ref", views=("tabular", "tuple"))
    built = _make_processed(tmp_path / "built", views=("tabular", "tuple"),
                            tuple_splits=("train",))

    rep = report_drift(built, SUFFIX, published=reference_record(ref, SUFFIX))
    assert rep[f"tuple_val__{SUFFIX}.parquet"] == {"status": "missing"}
    assert rep["_pass"] is False and rep["_views_not_built"] == []
    rc = main(["report-drift", "--processed", str(built), "--reference", str(ref)])
    assert rc == 1 and "VERDICT: FAIL" in capsys.readouterr().out


def test_a_view_the_build_recorded_but_lost_is_missing_not_skipped(tmp_path):
    """The provenance record closes the other direction: a view the build says
    it wrote, whose files have since gone, is not "never built"."""
    from proforma20q.build import write_provenance

    ref = _make_processed(tmp_path / "ref", views=("tabular", "tuple"))
    built = _make_processed(tmp_path / "built", views=("tabular", "tuple"))
    write_provenance(built, SUFFIX, completed=("tabular", "tuple"), reg_stats={
        "space": "estimate", "written_md5": "0" * 32})
    for p in built.glob(f"tuple_*__{SUFFIX}.parquet"):
        p.unlink()

    rep = report_drift(built, SUFFIX, published=reference_record(ref, SUFFIX))
    assert rep[f"tuple_test__{SUFFIX}.parquet"] == {"status": "missing"}
    assert rep["_pass"] is False


def test_id_maps_on_disk_mean_the_tuple_view_was_built(tmp_path):
    """Only a tuple build writes id maps. With no provenance record (a build
    from before the sidecar), their presence is the evidence that the tuple
    view was written -- so its absent files are missing, as they always were."""
    ref = _make_processed(tmp_path / "ref", views=("tabular", "tuple"))
    built = _make_processed(tmp_path / "built", views=("tabular",))
    pd.DataFrame({"firm_id_int": [0, 1], "firm_id": ["00001", "00002"]}).to_csv(
        built / f"firm_id_map__{SUFFIX}.csv", index=False)

    rep = report_drift(built, SUFFIX, published=reference_record(ref, SUFFIX))
    assert rep[f"tuple_test__{SUFFIX}.parquet"] == {"status": "missing"}
    assert rep["_views_not_built"] == [] and rep["_pass"] is False


def test_a_mismatched_tag_exits_2_not_0(tmp_path, capsys):
    """"Nothing to compare" used to exit 0 -- the same code as PASS -- for a
    run that checked nothing."""
    built = _make_processed(tmp_path / "processed")
    rc = main(["report-drift", "--processed", str(built), "--tag", "some_other_tag"])
    cap = capsys.readouterr()
    assert rc == 2
    assert "NOT COMPARED" in cap.err and "nothing to compare" in cap.err
    assert "not a pass" in cap.err
    assert "PASS" not in cap.out


def test_a_tuple_only_build_is_not_compared_and_exits_2(tmp_path, capsys):
    """The drift statistics are defined on the tabular view. With only the
    tuple view built nothing distributional can be compared -- which is not a
    FAIL of the build, and is certainly not exit 0."""
    ref = _make_processed(tmp_path / "ref", views=("tabular", "tuple"))
    built = _make_processed(tmp_path / "built", views=("tuple",))

    rep = report_drift(built, SUFFIX, published=reference_record(ref, SUFFIX))
    assert rep["_pass"] is None
    assert rep["_views_not_built"] == ["tabular"]
    assert "no tabular artifact was built" in rep["_note"]

    rc = main(["report-drift", "--processed", str(built), "--reference", str(ref)])
    out = capsys.readouterr().out
    assert rc == 2
    assert "VERDICT: NOT COMPARED" in out and "not a pass" in out
    assert "VERDICT: PASS" not in out and "indeterminate" not in out


def test_a_reference_with_nothing_comparable_exits_2(tmp_path, capsys):
    """An empty (or wrong) `--reference` directory compared nothing; it used to
    print "indeterminate" and exit 0."""
    built = _make_processed(tmp_path / "built")
    empty = tmp_path / "empty_ref"
    empty.mkdir()
    rc = main(["report-drift", "--processed", str(built), "--reference", str(empty)])
    out = capsys.readouterr().out
    assert rc == 2
    assert "VERDICT: NOT COMPARED" in out
    assert "the reference has no tabular artifacts" in out


def test_not_verified_keeps_exit_3_and_no_build_keeps_exit_2(tmp_path, monkeypatch, capsys):
    """The two codes that were already right stay where they are: 3 for NOT
    VERIFIED (distinct from FAIL's 1), 2 for no build at all."""
    def _closed():
        raise GatedArtifactError("Cannot access the gated repository (test)")

    monkeypatch.setattr("proforma20q.checksums.load_canonical_column_stats", _closed)
    built = _make_processed(tmp_path / "processed")
    assert main(["report-drift", "--processed", str(built)]) == 3
    out = capsys.readouterr().out
    assert "VERDICT: NOT VERIFIED" in out
    # a closed gate is not described as a network problem
    assert "could not reach Hugging Face" not in out

    empty = tmp_path / "nothing"
    empty.mkdir()
    assert main(["report-drift", "--processed", str(empty)]) == 2
    assert "no built artifacts found" in capsys.readouterr().err


def test_build_report_drift_propagates_the_code_and_says_the_build_finished(
        tmp_path, raw_path, capsys):
    """`build --tag X --report-drift` builds fine and then has nothing to
    compare against. Exit 2 -- with a line saying it is the report, not the
    build, that could not be produced."""
    rc = main(["build", "--raw", str(raw_path), "--out", str(tmp_path / "out"),
               "--tag", "mine", "--reg-stats", "estimate", "--which", "tabular",
               "--report-drift"])
    cap = capsys.readouterr()
    assert rc == 2
    assert "NOT COMPARED" in cap.err
    assert "The build itself completed" in cap.err
    assert (tmp_path / "out" / "tabular_test__pf_full__mine.parquet").exists()


# --------------------------------------------------------------------------- #
# Review fixes: the judged view's target space, unfinished views, HTTP statuses
# --------------------------------------------------------------------------- #
def _canonical_stand_in(monkeypatch, empty_reference_dir) -> Path:
    """A local statistics file treated as the published one: the pin is set to
    its digest, so `--reg-stats canonical` resolves to it without a fetch."""
    import proforma20q.config as cfg
    local = _write_reg_stats(cfg.canonical_reg_stats_path())
    monkeypatch.setattr(cfg, "REG_STATS_MD5", md5sum(local))
    return local


def _publish_this_build(built: Path, tmp_path: Path, monkeypatch) -> None:
    """Make `report-drift` (no --reference) compare ``built`` against its own
    checksums and column statistics -- a PASS, so the test is about what the
    report says around the verdict."""
    from proforma20q.checksums import compute_checksums
    out_json = tmp_path / "checksums_published.json"
    write_checksums(built, SUFFIX, out_path=out_json, download_date="2026-07-02",
                    task_version="r14")
    published = json.loads(out_json.read_text(encoding="utf-8"))
    core = compute_checksums(built, SUFFIX, include_column_stats=True)
    doc = {"suffix": SUFFIX, "artifacts": {
        n: {"n_rows": e["n_rows"], "column_stats": e["column_stats"]}
        for n, e in core["artifacts"].items() if "column_stats" in e}}
    monkeypatch.setattr("proforma20q.checksums.load_published_checksums",
                        lambda *a, **k: published)
    monkeypatch.setattr("proforma20q.checksums.load_canonical_column_stats", lambda: doc)


def test_a_tuple_only_call_does_not_relabel_the_tabular_target_space(
        tmp_path, raw_path, monkeypatch, capsys, empty_reference_dir):
    """The documented two-call route: `build --which tabular --reg-stats
    estimate`, then `build --which tuple` with the default (canonical). The
    tuple call used to overwrite the statistics file and the record's
    top-level space, so `report-drift` said "target space : CANONICAL" about
    tabular data built in ESTIMATE space -- and dropped the "not the published
    canonical one" note. The judged view is the tabular one; its space is
    what is reported."""
    from proforma20q.build import read_provenance, target_space

    _canonical_stand_in(monkeypatch, empty_reference_dir)
    out = tmp_path / "proc"
    assert main(["build", "--raw", str(raw_path), "--out", str(out), "--reg-stats",
                 "estimate", "--which", "tabular", "--no-verify"]) == 0
    stats = out / f"regularization_stats__{SUFFIX}.parquet"
    stats_md5 = md5sum(stats)
    assert main(["build", "--raw", str(raw_path), "--out", str(out),
                 "--which", "tuple", "--no-verify"]) == 0
    capsys.readouterr()

    # the tuple-only call left the tabular view's statistics alone ...
    assert md5sum(stats) == stats_md5
    prov = read_provenance(out, SUFFIX)
    assert prov["reg_stats"]["space"] == "estimate"
    assert prov["reg_stats"]["written_md5"] == stats_md5
    assert prov["views"]["tabular"]["reg_stats_space"] == "estimate"
    assert prov["views"]["tuple"]["reg_stats_space"] == "canonical"
    # ... and the build is in the tabular view's space
    assert target_space(prov) == "estimate"

    _publish_this_build(out, tmp_path, monkeypatch)
    rc = main(["report-drift", "--processed", str(out)])
    text = capsys.readouterr().out
    # every tabular artifact passes; the synthetic panel's id maps are not the
    # canonical ones, so the overall verdict is FAIL on those alone
    assert rc == 1 and "VERDICT: FAIL" in text and "_id_map: " in text
    assert "[FAIL] tabular_" not in text and text.count("[PASS] tabular_") == 3
    assert "target space : ESTIMATE" in text
    assert "target space : CANONICAL" not in text
    assert "recorded target space is ESTIMATE, not the published canonical one" in text
    # the views came from calls with different --reg-stats: said prominently
    assert "MIXED" in text and "tabular ESTIMATE, tuple CANONICAL" in text


def test_a_view_whose_build_call_died_is_incomplete_and_fails(
        tmp_path, raw_path, monkeypatch, capsys):
    """`--which tabular`, then a `--which tuple` that dies before writing a
    file. The record used to list completed views only, so the directory read
    as "tuple not built" and report-drift gave PASS (tabular view only). The
    call records what it set out to write; an unfinished view is a FAIL."""
    from proforma20q import build as build_mod
    from proforma20q.build import build, provenance_lines, read_provenance

    ref, out = tmp_path / "ref", tmp_path / "proc"
    build(raw_path, ref, which=("tabular", "tuple"), verbose=False)
    build(raw_path, out, which=("tabular",), verbose=False)

    def _dies(*a, **k):
        raise MemoryError("killed part-way (test)")
    with monkeypatch.context() as m:
        m.setattr(build_mod, "build_tuple", _dies)
        with pytest.raises(MemoryError):
            build(raw_path, out, which=("tuple",), verbose=False)
    assert not list(out.glob(f"tuple_*__{SUFFIX}.parquet"))

    prov = read_provenance(out, SUFFIX)
    assert list(prov["views"]) == ["tabular"]
    assert list(prov["views_incomplete"]) == ["tuple"]
    assert "INCOMPLETE: the tuple view" in "\n".join(provenance_lines(prov))

    rep = report_drift(out, SUFFIX, published=reference_record(ref, SUFFIX))
    assert rep[f"tuple_test__{SUFFIX}.parquet"] == {"status": "incomplete"}
    assert rep["_views_incomplete"] == ["tuple"] and rep["_views_not_built"] == []
    assert rep["_pass"] is False
    # the tabular view itself is still compared, and passes
    assert rep[f"tabular_test__{SUFFIX}.parquet"]["pass"] is True

    rc = main(["report-drift", "--processed", str(out), "--reference", str(ref)])
    text = capsys.readouterr().out
    assert rc == 1
    assert "INCOMPLETE: the tuple view was requested by a build call" in text
    assert "VERDICT: FAIL" in text and "tabular view only" not in text
    assert "SKIPPED" not in text

    # the bit-exact listing says the same
    out_json = tmp_path / "c.json"
    write_checksums(ref, SUFFIX, out_path=out_json, download_date="2026-07-02",
                    task_version="r14")
    ver = verify_checksums(out, SUFFIX,
                           published=json.loads(out_json.read_text(encoding="utf-8")))
    assert ver[f"tuple_train__{SUFFIX}.parquet"]["status"] == "incomplete"

    # finishing the view clears it (the verdict is then down to the synthetic
    # panel's non-canonical account id map, which is not under test here)
    build(raw_path, out, which=("tuple",), verbose=False)
    assert "views_incomplete" not in read_provenance(out, SUFFIX)
    rep = report_drift(out, SUFFIX, published=reference_record(ref, SUFFIX))
    assert rep["_views_incomplete"] == []
    assert rep[f"tuple_test__{SUFFIX}.parquet"].get("status") != "incomplete"


def test_an_unfinished_tabular_view_is_not_compared_and_fails(tmp_path):
    """The other order: a tabular call that dies leaves stale or partial
    tabular files. They are not compared (their target space is unknown) and
    the verdict is FAIL, not a PASS on whatever happens to be on disk."""
    from proforma20q.build import read_provenance, target_space, write_provenance

    built = _make_processed(tmp_path / "proc", views=("tabular",))
    ref = tmp_path / "ref"
    shutil.copytree(built, ref)
    write_provenance(built, SUFFIX, rebuilding=("tabular",), completed=(),
                     reg_stats={"space": "estimate", "written_md5": "0" * 32})
    assert target_space(read_provenance(built, SUFFIX)) == "unknown"
    rep = report_drift(built, SUFFIX, published=reference_record(ref, SUFFIX))
    assert rep[f"tabular_val__{SUFFIX}.parquet"] == {"status": "incomplete"}
    assert rep["_pass"] is False and rep["_views_incomplete"] == ["tabular"]


@pytest.mark.parametrize("status", [429, 400, 410])
def test_an_answered_http_status_is_an_http_error_not_the_network(monkeypatch, status):
    """A status the Hub actually returned -- a 429 rate limit, a 400, a 410 --
    was labelled "could not reach ... a network problem". The request got
    through; it is an HTTP error from the Hub, with its code."""
    errors = pytest.importorskip("huggingface_hub.errors")
    from proforma20q.gated import HubHTTPError, HubUnreachableError

    for exc in (_not_cached(_http_error(errors.HfHubHTTPError, "refused (test)", status)),
                _http_error(errors.HfHubHTTPError, "refused (test)", status)):
        _stub_download(monkeypatch, exc)
        with pytest.raises(HubHTTPError) as e:
            hf_download(FORMA_MODEL_REPO, REG_REMOTE, repo_type="model")
        msg = str(e.value)
        assert not isinstance(e.value, HubUnreachableError)
        assert e.value.status == status and f"HTTP {status}" in msg
        assert "could not reach" not in msg.lower()
        assert "does not contain" not in msg and "estimate" not in msg
        assert isinstance(e.value, GatedArtifactError)


def test_listing_classifies_http_statuses_like_the_download(monkeypatch):
    """`list_repo_files` had no 5xx branch: a 500 was a bare "Failed to list".
    It is a server error, as on the download path (the phrase is kept), and a
    429 is an HTTP error, not the network."""
    hub = pytest.importorskip("huggingface_hub")
    errors = pytest.importorskip("huggingface_hub.errors")
    from proforma20q.gated import HubHTTPError, HubUnreachableError

    def _api(exc):
        class _Api:
            def list_repo_files(self, *a, **k):
                raise exc
        return lambda *a, **k: _Api()

    monkeypatch.setattr(hub, "HfApi", _api(
        _http_error(errors.HfHubHTTPError, "internal server error (test)", 500)))
    with pytest.raises(HubUnreachableError) as e:
        list_repo_files(ARTIFACTS_REPO, repo_type="dataset")
    assert e.value.kind == "server"
    assert "Failed to list" in str(e.value) and "HTTP 500" in str(e.value)

    monkeypatch.setattr(hub, "HfApi", _api(
        _http_error(errors.HfHubHTTPError, "too many requests (test)", 429)))
    with pytest.raises(HubHTTPError) as e:
        list_repo_files(ARTIFACTS_REPO, repo_type="dataset")
    assert e.value.status == 429
    assert "Failed to list" in str(e.value) and "rate limited" in str(e.value)
    assert "could not reach" not in str(e.value).lower()


def test_a_rate_limit_is_reported_as_such_by_build_and_report_drift(
        tmp_path, monkeypatch, capsys, empty_reference_dir):
    errors = pytest.importorskip("huggingface_hub.errors")
    _stub_download(monkeypatch, _http_error(errors.HfHubHTTPError, "slow down (test)", 429))

    raw = tmp_path / "compustat_fundq.parquet"
    raw.write_bytes(b"x")
    _build_must_not_run(monkeypatch)
    rc = main(["build", "--raw", str(raw), "--out", str(tmp_path / "out")])
    err = capsys.readouterr().err
    assert rc == 2
    assert "answered HTTP 429" in err
    assert "could not reach" not in err.lower() and "estimate" not in err

    built = _make_processed(tmp_path / "processed")
    rep = report_drift(built, SUFFIX)
    assert rep["_pass"] is False and rep["_not_verified_kind"] == "http"
    assert main(["report-drift", "--processed", str(built)]) == 3
    out = capsys.readouterr().out
    assert "VERDICT: NOT VERIFIED" in out and "HTTP 429" in out
    assert "could not reach Hugging Face" not in out
