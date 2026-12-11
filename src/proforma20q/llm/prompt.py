"""The two prompt arms and the per-origin user message.

* **System prompt.** Two arms ship byte-exact as package data
  (``prompts/system_prompt_{unstructured,structured}.txt``, copied from the
  companion repo's ``scripts/llm/prompts/``): ``unstructured`` (the arm in the
  paper's headline LLM column) and ``structured`` (an explicit driver-hierarchy
  / roll-forward method). A prompt is *loaded* by reading it as UTF-8 text with
  universal newlines, right-stripping it, and substituting ``{lookback_qs}``,
  ``{lookback_first}`` and ``{max_horizon}`` (12 / 11 / 20). The sha256 of the
  loaded text is the reproducibility anchor; its first 16 hex characters are
  recorded in every run's metadata and response archive as
  ``system_prompt_sha``.
* **User message.** Built per origin from the build's tuple view, exactly as the
  paper harness's ``prepare_origin``: the forecast horizons (always Q1..Q20,
  never the origin's available count, which would leak delisting), the firm's
  Fama-French 48 industry, the primitives to forecast (those present at Q0 --
  ``present_in_q0``, as the canonical Forma and the paper's production runs),
  and 12 quarters of raw history grouped by statement.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from importlib import resources

import numpy as np
import pandas as pd

from .identities import PRIMITIVES
from .sample import (
    SCALE_ACCOUNT,
    BuildPaths,
    load_account_map,
    load_firm_map,
    q_to_qend,
    read_tuple,
    task_window,
    ts_to_q,
)

PROMPT_VERSIONS = ("unstructured", "structured")
DEFAULT_PROMPT_VERSION = "unstructured"
PROMPT_FILES = {
    "unstructured": "system_prompt_unstructured.txt",
    "structured": "system_prompt_structured.txt",
}
# md5 of the files on disk (byte-exact copies; `.gitattributes` marks them -text).
PROMPT_FILE_MD5 = {
    "unstructured": "499ccefd14d2d5509397b502f925214f",
    "structured": "1a0ac1edf6c99a73aa81410a2afb9f65",
}
# sha256 of the prompt AS LOADED with the production tokens (12 / 11 / 20) --
# identical to the anchors in docs/README.md for docs/prompts/llm_benchmark_v8*.
PROMPT_LOADED_SHA256 = {
    "unstructured": "6d2914b8fa9e0a56f0b197820dd93581a44e7dd1181d6b4cc0bdb897afdd03ec",
    "structured": "46f4d9d2b5bcfa27c6e94808577b1e08ece6287e86988e877cc8500fac06f69b",
}

# History display groups (statement order of the user message).
HISTORY_GROUPS = [
    ("INCOME STATEMENT", [
        "revtq", "cogsq", "xsgaq", "xrdq", "dpq", "stkcoq",
        "gpq", "oibdpq", "oiadpq", "xintq", "nopiq", "spiq",
        "piq", "txtq", "miiq", "ibq", "xidoq", "niq", "xoprq",
    ]),
    ("BALANCE SHEET — ASSETS", [
        "cheq", "rectq", "invtq", "acoq", "actq",
        "ppentq", "dpactq", "ppegtq",
        "gdwlq", "intanoq", "intanq",
        "aoq", "ancq", "atq",
    ]),
    ("BALANCE SHEET — LIABILITIES", [
        "apq", "dlcq", "txpq", "drcq", "lcoq", "lctq",
        "drltq", "dlttq", "txditcq", "loq", "ltq",
    ]),
    ("BALANCE SHEET — EQUITY", [
        "cstkq", "capsq", "req", "acomincq", "tstkq", "ceqq",
        "pstkq", "seqq", "mibtq",
    ]),
    ("CASH FLOW (quarterly; YTD already converted)", [
        "oancfq", "fopoq",
        "capxq", "ivchq", "aqcq", "sivq", "sppeq", "ivstchq", "ivacoq", "ivncfq",
        "sstkq", "prstkcq", "dltisq", "dltrq", "dlcchq", "dvq", "txbcofq", "fiaoq", "fincfq",
        "exreq",
    ]),
]

# Plain-English expansions of the Ken French FF48 short names.
FF48_LONG_NAMES = {
    "Agric": "Agriculture", "Food": "Food Products", "Soda": "Candy & Soda",
    "Beer": "Beer & Liquor", "Smoke": "Tobacco Products", "Toys": "Recreation",
    "Fun": "Entertainment", "Books": "Printing & Publishing", "Hshld": "Consumer Goods",
    "Clths": "Apparel", "Hlth": "Healthcare", "MedEq": "Medical Equipment",
    "Drugs": "Pharmaceutical Products", "Chems": "Chemicals",
    "Rubbr": "Rubber & Plastic Products", "Txtls": "Textiles",
    "BldMt": "Construction Materials", "Cnstr": "Construction", "Steel": "Steel Works",
    "FabPr": "Fabricated Products", "Mach": "Machinery", "ElcEq": "Electrical Equipment",
    "Autos": "Automobiles & Trucks", "Aero": "Aircraft",
    "Ships": "Shipbuilding & Railroad Equipment", "Guns": "Defense",
    "Gold": "Precious Metals", "Mines": "Non-Metallic & Industrial Metal Mining",
    "Coal": "Coal", "Oil": "Petroleum & Natural Gas", "Util": "Utilities",
    "Telcm": "Communication", "PerSv": "Personal Services", "BusSv": "Business Services",
    "Comps": "Computers", "Chips": "Electronic Equipment",
    "LabEq": "Measuring & Control Equipment", "Paper": "Business Supplies",
    "Boxes": "Shipping Containers", "Trans": "Transportation", "Whlsl": "Wholesale",
    "Rtail": "Retail", "Meals": "Restaurants, Hotels & Motels", "Banks": "Banking",
    "Insur": "Insurance", "RlEst": "Real Estate", "Fin": "Trading",
    "Other": "Other / Conglomerate", "Unknown": "Unknown (unclassified)",
}


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------
def prompt_bytes(version: str) -> bytes:
    if version not in PROMPT_FILES:
        raise ValueError(f"unknown prompt version {version!r}; choose from {PROMPT_VERSIONS}")
    return resources.files(__package__).joinpath("prompts", PROMPT_FILES[version]).read_bytes()


def load_system_prompt(version: str = DEFAULT_PROMPT_VERSION, *, lookback_qs: int = 12,
                       max_horizon: int = 20) -> str:
    """The system prompt as sent: UTF-8, universal newlines, right-stripped,
    the three run-config tokens substituted (``str.replace``, not ``format``)."""
    raw = prompt_bytes(version).decode("utf-8")
    txt = raw.replace("\r\n", "\n").replace("\r", "\n").rstrip()
    return (txt.replace("{lookback_qs}", str(lookback_qs))
               .replace("{lookback_first}", str(lookback_qs - 1))
               .replace("{max_horizon}", str(max_horizon)))


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def short_sha(text: str) -> str:
    """First 16 hex characters of the sha256 -- the harness's ``_sha256``."""
    return sha256_hex(text)[:16]


def verify_prompt(version: str) -> dict:
    """Digest check of a shipped prompt arm: file md5 and loaded sha256."""
    b = prompt_bytes(version)
    loaded = load_system_prompt(version)
    md5 = hashlib.md5(b).hexdigest()
    sha = sha256_hex(loaded)
    return {"version": version, "file_md5": md5, "loaded_sha256": sha,
            "file_md5_ok": md5 == PROMPT_FILE_MD5[version],
            "loaded_sha256_ok": sha == PROMPT_LOADED_SHA256[version]}


# ---------------------------------------------------------------------------
# User message
# ---------------------------------------------------------------------------
def history_labels(max_lookback: int) -> list[str]:
    """``['Q-11', ..., 'Q-1', 'Q0']`` for ``max_lookback = 12``."""
    return ["Q0" if off == 0 else f"Q{off}" for off in range(-(max_lookback - 1), 1)]


def _has_any_history(history: dict, code: str, quarters: list[str]) -> bool:
    series = history.get(code, {})
    return any(series.get(q) is not None for q in quarters)


def active_primitives(history: dict, quarters: list[str], present_in_q0: bool = True) -> list[str]:
    """The primitives a firm's prompt asks for: present at Q0 (``present_in_q0``,
    the production setting) or anywhere in the history window (the ablation)."""
    if present_in_q0:
        return [c for c in PRIMITIVES if history.get(c, {}).get("Q0") is not None]
    return [c for c in PRIMITIVES if _has_any_history(history, c, quarters)]


def format_history(history: dict, quarters: list[str]) -> str:
    """CSV-like sections by statement with raw Compustat codes; rows null in
    every history quarter are suppressed."""
    lines = []
    for title, items in HISTORY_GROUPS:
        rows = []
        for item in items:
            if item not in history or not _has_any_history(history, item, quarters):
                continue
            vals = ",".join(
                f"{history[item][q]:.2f}" if history[item].get(q) is not None else ""
                for q in quarters)
            rows.append(f"{item},{vals}")
        if (title.startswith("BALANCE SHEET — EQUITY") and "aociq" in history
                and _has_any_history(history, "aociq", quarters)):
            vals = ",".join(
                f"{history['aociq'][q]:.2f}" if history['aociq'].get(q) is not None else ""
                for q in quarters)
            rows.append(f"aociq,{vals}")
        if not rows:
            continue
        lines.append(f"=== {title} ===")
        lines.append("Account," + ",".join(quarters))
        lines.extend(rows)
        lines.append("")
    return "\n".join(lines)


def build_user_message(history: dict, hist_quarters: list[str], active_list: list[str],
                       industry_label: str | None, max_horizon: int = 20) -> str:
    """The user turn, byte-identical to the harness's ``prepare_origin``."""
    return (
        f"Forecast horizons: Q1 through Q{max_horizon}.\n\n"
        + (f"Firm industry (Fama-French 48): {industry_label}.\n\n"
           if industry_label else "")
        + f"This firm reports {len(active_list)} primitive line items. Forecast "
        f"ONLY these items — do not output any other primitives:\n\n"
        f"{', '.join(active_list)}\n\n"
        f"Items not in this list are structurally absent for this firm "
        f"(consistently null in history); they will be treated as 0.\n\n"
        f"Historical data:\n\n"
        + format_history(history, hist_quarters)
    )


def custom_id_for(gvkey: str, q0) -> str:
    """``{gvkey}_{yyyymmdd}`` -- the harness's request / archive key."""
    return f"{str(gvkey).zfill(6)}_{pd.Timestamp(q0).strftime('%Y%m%d')}"


@dataclass
class PreparedOrigin:
    custom_id: str
    gvkey: str
    q0: pd.Timestamp          # quarter-end of the origin (center) quarter
    max_horizon: int
    scale_q0: float
    active_list: list[str]
    user_msg: str


class OriginBuilder:
    """Serves per-origin prompts (and the origin's scale) from a build's tuple
    view, for the firms of one sample only."""

    def __init__(self, paths: BuildPaths, gvkeys, *, industry: bool = True,
                 present_in_q0: bool = True, tuple_frame: pd.DataFrame | None = None):
        paths.require("account_id_map", "firm_id_map")
        w = task_window()
        self.max_lookback = w["max_lookback"]
        self.max_horizon_req = w["max_horizon"]
        self.present_in_q0 = present_in_q0
        self.id_to_name = load_account_map(paths.account_id_map)
        int_to_gvkey = load_firm_map(paths.firm_id_map)
        self.gvkey_to_int = {g: i for i, g in int_to_gvkey.items()}
        wanted = {int(g) for g in gvkeys}
        fids = [self.gvkey_to_int[g] for g in wanted if g in self.gvkey_to_int]
        if tuple_frame is None:
            paths.require("tuple_test")
            tuple_frame = read_tuple(paths.tuple_test,
                                     ["firm_id", "account_id", "quarter", "value", "industry_id"],
                                     firm_ids=fids)
        else:
            tuple_frame = tuple_frame[tuple_frame["firm_id"].isin(fids)]
        tuple_frame = tuple_frame.sort_values(["firm_id", "quarter"], kind="stable")
        self.lookup: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.firm_industry_id: dict[int, int] = {}
        has_ind = "industry_id" in tuple_frame.columns
        for fid, g in tuple_frame.groupby("firm_id", sort=False):
            self.lookup[int(fid)] = (g["quarter"].to_numpy(np.int64),
                                     g["account_id"].to_numpy(np.int64),
                                     g["value"].to_numpy(np.float64))
            if has_ind:
                iid = g["industry_id"].iloc[0]
                if pd.notna(iid):
                    self.firm_industry_id[int(fid)] = int(iid)
        self.industry_labels: dict[int, str] = {}
        if industry and paths.industry_id_map.exists():
            imap = pd.read_csv(paths.industry_id_map)
            self.industry_labels = {int(i): FF48_LONG_NAMES.get(str(s), str(s))
                                    for s, i in zip(imap["industry_name"], imap["industry_id"])}
        self.industry = industry

    def _byquarter(self, fid: int, q_lo: int, q_hi: int) -> dict[int, dict[str, float]]:
        qs, accs, vals = self.lookup[fid]
        start = int(np.searchsorted(qs, q_lo, side="left"))
        end = int(np.searchsorted(qs, q_hi, side="right"))
        out: dict[int, dict[str, float]] = {}
        for q, a, v in zip(qs[start:end].tolist(), accs[start:end].tolist(),
                           vals[start:end].tolist()):
            name = self.id_to_name.get(a)
            if name is not None:
                out.setdefault(q, {})[name] = float(v)
        return out

    def prepare(self, gvkey: str, q0, max_horizon: int) -> tuple[PreparedOrigin | None, str | None]:
        """``(origin, None)`` or ``(None, reason)`` when the origin cannot be
        prompted (firm absent from this build, no valid scale, no primitives)."""
        g = int(gvkey)
        fid = self.gvkey_to_int.get(g)
        if fid is None or fid not in self.lookup:
            return None, "firm_not_in_build"
        center = ts_to_q(q0)
        byq = self._byquarter(fid, center - (self.max_lookback - 1), center)
        scale_q0 = byq.get(center, {}).get(SCALE_ACCOUNT)
        if scale_q0 is None or not np.isfinite(scale_q0) or scale_q0 <= 0:
            return None, "no_valid_scale"
        hist_quarters = history_labels(self.max_lookback)
        history: dict[str, dict[str, float]] = {}
        for off in range(-(self.max_lookback - 1), 1):
            label = "Q0" if off == 0 else f"Q{off}"
            for code, val in byq.get(center + off, {}).items():
                history.setdefault(code, {})[label] = val
        active = active_primitives(history, hist_quarters, self.present_in_q0)
        if not active:
            return None, "no_active_primitives"
        label = None
        if self.industry:
            iid = self.firm_industry_id.get(fid)
            label = self.industry_labels.get(iid) if iid is not None else None
        user_msg = build_user_message(history, hist_quarters, active, label,
                                      self.max_horizon_req)
        q0_qend = q_to_qend(center)
        return PreparedOrigin(custom_id=custom_id_for(gvkey, q0_qend), gvkey=str(gvkey).zfill(6),
                              q0=q0_qend, max_horizon=int(max_horizon), scale_q0=float(scale_q0),
                              active_list=active, user_msg=user_msg), None
