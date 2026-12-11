"""The LLM track: evaluate a large language model on ProForma-20Q.

Ported from the paper's research harness (the companion ``forma-release`` repository's
``scripts/llm/``), but split into a small package API:

* :mod:`.sample`  -- draw the LLM evaluation sample of origins from a build's
  tuple view, deterministically (the paper's var-block design), and fingerprint it.
* :mod:`.prompt`  -- the two byte-exact prompt arms and the per-origin user
  message.
* :mod:`.identities` -- the accounting identities that turn the forecast
  primitives into the derived items.
* :mod:`.parse`   -- parse a completion into ``{Qh: {item: value}}``.
* :mod:`.providers` -- Anthropic and OpenAI adapters (sync and native batch),
  using the caller's own API key.
* :mod:`.run`     -- the resumable runner (append-only response archive,
  batch sidecar, run metadata) and ``reparse``, which re-extracts a run from
  its raw payloads without calling an API.
* :mod:`.archive` -- the durable files of a run directory: every provider
  response is kept verbatim (``raw_responses.jsonl``, saved batch outputs)
  before anything is extracted from it; nothing is ever deleted.
* :mod:`.score`   -- responses -> standard forecast parquet in the regularized
  target space -> :func:`proforma20q.evaluate.evaluate_forecasts`.
* :mod:`.cost`    -- dollar cost from recorded usage with an overridable rate
  table.

Nothing here needs network access or an API key until ``run`` is invoked
without ``--dry-run``. The provider SDK / HTTP client are optional extras
(``pip install -e '.[llm]'``, run from the repository root) imported lazily.

No firm identifiers, origin lists or values ship with this package: the sample
is regenerated from the user's own build and checked against a pinned
fingerprint (a hash).
"""
from __future__ import annotations

from .sample import (  # noqa: F401
    LLM_N_FIRMS,
    LLM_NOISE_N,
    LLM_ORIGIN_SEED,
    CAMERA_READY_NOISE_FINGERPRINT,
    CAMERA_READY_SAMPLE_FINGERPRINT,
    SUBMISSION_NOISE_FINGERPRINT,
    SUBMISSION_SAMPLE_FINGERPRINT,
    origins_fingerprint,
)
