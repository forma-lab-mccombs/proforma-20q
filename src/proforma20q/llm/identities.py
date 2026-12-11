"""Accounting identities: derive the aggregate items from forecast primitives.

The LLM forecasts only *primitives*; every aggregate (gross profit, operating
income, net income, total assets, total liabilities, equity, the cash-flow
subtotals, ...) is computed here, so a forecast is internally consistent by
construction. Verbatim port of ``derive_all`` in the paper harness, which
mirrors the companion repo's ``configs/identities.json``.

A primitive the model did not return is treated as 0.0 (the prompt tells the
model that items outside its list are structurally absent and will be treated
as 0). Order matters: dependencies precede dependents.
"""
from __future__ import annotations

import math

# Primitives (the LLM forecasts these). Order is the prompt glossary's
# IS -> BS assets -> BS liabilities -> BS equity -> CF. Never an identity LHS.
PRIMITIVES_IS = [
    "revtq", "cogsq", "xsgaq", "xrdq", "dpq", "stkcoq",
    "xintq", "nopiq", "spiq", "txtq", "miiq", "xidoq",
]
PRIMITIVES_BS_ASSETS = [
    "cheq", "rectq", "invtq", "acoq",
    "ppentq", "dpactq",
    "gdwlq", "intanoq", "aoq",
]
PRIMITIVES_BS_LIAB = [
    "apq", "dlcq", "txpq", "drcq", "lcoq",
    "drltq", "dlttq", "txditcq", "loq",
]
PRIMITIVES_BS_EQUITY = [
    "cstkq", "capsq", "req", "acomincq", "tstkq", "pstkq", "mibtq",
]
PRIMITIVES_CF = [
    "oancfq", "fopoq",
    "capxq", "ivchq", "aqcq", "sivq", "sppeq", "ivstchq", "ivacoq",
    "sstkq", "prstkcq", "dltisq", "dltrq", "dlcchq", "dvq", "txbcofq", "fiaoq",
    "exreq",
]
PRIMITIVES = (PRIMITIVES_IS + PRIMITIVES_BS_ASSETS + PRIMITIVES_BS_LIAB
              + PRIMITIVES_BS_EQUITY + PRIMITIVES_CF)

# The items derive_all computes (in order).
DERIVED = [
    "gpq", "xoprq", "xsgaq_ex_rd", "oibdpq", "oiadpq", "piq", "ibq", "niq",
    "intanq", "aoq_ex_intanq", "ppegtq", "actq", "ancq", "atq", "lctq",
    "loq_ex_dr", "ltq", "ceqq", "seqq", "wcapq",
    "ivncfq", "fincfq", "fcfq",
]


def _g(d: dict, k: str, missing: list) -> float:
    v = d.get(k)
    if v is None or not math.isfinite(v):
        missing.append(k)
        return 0.0
    return float(v)


def derive_all(primitives: dict) -> tuple[dict, list]:
    """``{item: value}`` primitives -> ``(primitives + derived items, missing)``."""
    d = dict(primitives)
    missing: list = []

    def g(k):
        return _g(d, k, missing)

    # Income statement
    d["gpq"] = g("revtq") - g("cogsq")
    d["xoprq"] = g("cogsq") + g("xsgaq")
    d["xsgaq_ex_rd"] = g("xsgaq") - g("xrdq")
    d["oibdpq"] = d["gpq"] - g("xsgaq")             # xsgaq already incl. xrdq
    d["oiadpq"] = d["oibdpq"] - g("dpq")
    d["piq"] = d["oiadpq"] - g("xintq") + g("nopiq") + g("spiq")
    d["ibq"] = d["piq"] - g("txtq") - g("miiq")
    d["niq"] = d["ibq"] + g("xidoq")

    # Balance sheet
    d["intanq"] = g("gdwlq") + g("intanoq")
    d["aoq_ex_intanq"] = g("aoq") - d["intanq"]
    d["ppegtq"] = g("ppentq") + g("dpactq")
    d["actq"] = g("cheq") + g("rectq") + g("invtq") + g("acoq")
    d["ancq"] = g("ppentq") + g("aoq")
    d["atq"] = d["actq"] + d["ancq"]
    d["lctq"] = g("apq") + g("dlcq") + g("txpq") + g("lcoq")
    d["loq_ex_dr"] = g("loq") - g("drltq")
    d["ltq"] = d["lctq"] + g("dlttq") + g("txditcq") + g("loq")
    d["ceqq"] = g("cstkq") + g("capsq") + g("req") - g("tstkq")
    d["seqq"] = d["ceqq"] + g("pstkq")
    d["wcapq"] = d["actq"] - d["lctq"]

    # Cash flow
    d["ivncfq"] = (-g("capxq") - g("ivchq") - g("aqcq")
                   + g("sivq") + g("sppeq") + g("ivstchq") + g("ivacoq"))
    d["fincfq"] = (g("sstkq") - g("prstkcq") + g("dltisq") - g("dltrq")
                   + g("dlcchq") - g("dvq") + g("txbcofq") + g("fiaoq"))
    d["fcfq"] = g("oancfq") - g("capxq")

    return d, missing
