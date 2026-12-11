"""The shipped prompt arms (byte-exact, digest-pinned) and the user message."""
from __future__ import annotations

import hashlib
import pathlib

import pandas as pd
import pytest
from llm_synth import TAG, write_build, no_network  # noqa: F401

from proforma20q.llm import prompt as P
from proforma20q.llm.sample import BuildPaths

DOCS_PROMPTS = pathlib.Path(__file__).resolve().parents[1] / "docs" / "prompts"


@pytest.mark.parametrize("arm", P.PROMPT_VERSIONS)
def test_prompt_file_bytes_are_pinned(arm):
    # Byte-exact copy of the companion repo's prompt file (CRLF and all). A
    # checkout that normalized line endings would fail here: see .gitattributes.
    assert hashlib.md5(P.prompt_bytes(arm)).hexdigest() == P.PROMPT_FILE_MD5[arm]


@pytest.mark.parametrize("arm", P.PROMPT_VERSIONS)
def test_loaded_prompt_digest(arm):
    loaded = P.load_system_prompt(arm)
    assert P.sha256_hex(loaded) == P.PROMPT_LOADED_SHA256[arm]
    assert "{" not in loaded and "}" not in loaded
    assert P.verify_prompt(arm)["file_md5_ok"] and P.verify_prompt(arm)["loaded_sha256_ok"]


@pytest.mark.parametrize("arm,doc", [("unstructured", "v8"), ("structured", "v8s")])
def test_package_prompts_equal_the_documented_ones(arm, doc):
    """The packaged arms load to exactly the text docs/prompts/ documents."""
    txt = (DOCS_PROMPTS / f"llm_benchmark_{doc}_system.txt").read_text(encoding="utf-8").rstrip()
    for k, v in (("lookback_qs", "12"), ("lookback_first", "11"), ("max_horizon", "20")):
        txt = txt.replace("{" + k + "}", v)
    assert P.load_system_prompt(arm) == txt


def test_unknown_arm():
    with pytest.raises(ValueError):
        P.prompt_bytes("v9")


def test_user_message_format():
    q = P.history_labels(3)
    assert q == ["Q-2", "Q-1", "Q0"]
    history = {"revtq": {"Q-2": 10.0, "Q0": 12.5}, "cogsq": {"Q-1": 5.0},
               "atq": {"Q0": 100.0}}
    active = P.active_primitives(history, q, present_in_q0=True)
    assert active == ["revtq"]                       # cogsq absent at Q0; atq is not a primitive
    assert P.active_primitives(history, q, present_in_q0=False) == ["revtq", "cogsq"]
    msg = P.build_user_message(history, q, active, "Retail", 20)
    assert msg.startswith("Forecast horizons: Q1 through Q20.\n\nFirm industry (Fama-French 48): Retail.")
    assert "This firm reports 1 primitive line items." in msg
    assert "=== INCOME STATEMENT ===\nAccount,Q-2,Q-1,Q0\nrevtq,10.00,,12.50\ncogsq,,5.00,\n" in msg
    assert "=== BALANCE SHEET — ASSETS ===\nAccount,Q-2,Q-1,Q0\natq,,,100.00\n" in msg
    assert "LIABILITIES" not in msg                  # empty sections are dropped
    no_ind = P.build_user_message(history, q, active, None, 20)
    assert "industry" not in no_ind


def test_custom_id():
    assert P.custom_id_for("1234", pd.Timestamp("2012-03-31")) == "001234_20120331"


def test_origin_builder_on_synthetic_build(tmp_path):
    from proforma20q.llm.sample import draw_llm_sample
    pdir, _ = write_build(tmp_path, n_firms=15)
    s = draw_llm_sample(pdir, TAG, n_firms=5, noise_n=3)
    b = P.OriginBuilder(BuildPaths.resolve(pdir, TAG), s.sample["gvkey"].unique())
    r = s.sample.iloc[0]
    o, why = b.prepare(r.gvkey, r.q0_date, int(r.max_horizon))
    assert why is None
    assert o.custom_id == P.custom_id_for(r.gvkey, r.q0_date)
    assert o.scale_q0 > 0 and o.active_list
    assert "Firm industry (Fama-French 48):" in o.user_msg
    assert o.user_msg.count("Account,Q-11,") >= 1
    gone, why = b.prepare("999999", r.q0_date, 20)
    assert gone is None and why == "firm_not_in_build"
