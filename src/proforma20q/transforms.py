"""The regularization transform, ported verbatim (numpy-only) from the Forma
research repo's ``src/data/transforms.py``.

The benchmark works in a *regularized target space*: every statement item is
scaled by a firm-size proxy, passed through ``asinh``, z-scored per item and origin
quarter, and clamped. Both the ground-truth artifact and every submitted forecast live in
this space, so metrics are unit-free and comparable across the 78 items. See
``build.py`` for how mu / sigma / k are estimated.

WHAT ``k`` IS. These functions take ``k`` as *the number that multiplies the
value inside* ``asinh``. That is NOT the ``k`` column of a build's
``regularization_stats__*.parquet``: the column is a per-item asinh constant
(``k_item``), and the build divides every value by the firm's size proxy
``scale`` *separately*, then clamps::

    z = clip((asinh(k_item * v / scale) - mu) / sigma, -6, +6)

So for a value ``v`` in USD millions, either pass ``k = k_item / scale``, or
pass ``k = k_item`` together with ``scale=scale`` -- and pass ``clip=6.0`` to
get the clamp. With neither, ``regularize(v, k_item, mu, sigma)`` treats ``v``
as an already size-scaled ratio; called on dollars it returns numbers that
validate and score as noise. To convert whole dollar forecasts into a
submission use :func:`proforma20q.usd.usd_to_submission`, which looks up
``k_item``, ``mu``, ``sigma`` and the origin-quarter ``scale`` for you
(``docs/dollar-forecasts.md``).

The defaults (``scale=None``, ``clip=None``) are the verbatim port and are
numerically unchanged.

NOTE: the non-linear transform is ``asinh`` (inverse hyperbolic sine), NOT the
signed-log that some legacy docs mention. asinh is correct.
"""
from __future__ import annotations

import numpy as np

# A tiny epsilon guards divisions, matching the research repo bit-for-bit.
_EPS = 1e-8


def _valid_scale(scale):
    """``scale`` as a float array with non-finite / non-positive entries set to
    NaN -- a firm-quarter without a usable size proxy has no regularized value
    (the build drops such rows), so it must not come out as a finite number."""
    s = np.asarray(scale, dtype=float)
    return np.where(np.isfinite(s) & (s > 0), s, np.nan)


def transform(v, k, scale=None):
    """Non-linear transform ``asinh(k * v)``, or ``asinh(k * v / scale)``.

    ``k`` is whatever multiplies ``v`` inside ``asinh``. With ``scale=None``
    (the default) that means ``k`` must already include the firm's size
    deflator: for ``v`` in USD millions, ``k = k_item / scale``, where
    ``k_item`` is the ``k`` column of the regularization statistics and
    ``scale`` is the firm's size proxy at the origin quarter. Alternatively
    pass ``k = k_item`` and ``scale=`` explicitly.

    Works on scalars or numpy arrays; ``k`` and ``scale`` may be scalars or
    arrays broadcastable against ``v``. A non-finite or non-positive ``scale``
    gives NaN.
    """
    if scale is None:
        return np.arcsinh(np.asarray(v) * k)
    # (v / scale) * k, in the build's order of operations (build.py::_normalize).
    return np.arcsinh(np.asarray(v) / _valid_scale(scale) * k)


def regularize(v, k, mu, sigma, *, scale=None, clip=None, eps=_EPS):
    """Standardize a raw value into regularized space:

        z = (asinh(k * v) - mu) / (sigma + 1e-8)                      # default
        z = clip((asinh(k * v / scale) - mu) / (sigma + eps), -c, c)  # scale=, clip=c, eps=

    Args:
        v: the value. With ``scale=None`` it is multiplied by ``k`` as-is, so
            either ``v`` is already divided by the firm's size proxy or ``k``
            already contains that division (``k = k_item / scale``).
        k: the multiplier inside ``asinh`` -- see :func:`transform` and the
            module docstring. It is NOT a reciprocal firm-size proxy on its
            own, and it is NOT the statistics file's ``k`` column unless
            ``scale=`` is also given (or ``v`` is already size-scaled).
        mu, sigma: the item's statistics **at the origin quarter** (the quarter
            the forecast is made from), not at the quarter being forecast.
        scale: optional firm-size proxy, in the units of ``v``, **at the origin
            quarter**. When given, ``v`` is divided by it and ``k`` is the
            statistics file's per-item constant. Non-finite or non-positive
            entries give NaN.
        clip: optional clamp ``c``; the result is limited to ``[-c, c]``. The
            build and the evaluator's truth use ``c = 6`` (``task.yaml``,
            ``feature_engineering.max_abs_zscore``). Default: no clamp.
        eps: the constant added to ``sigma`` before dividing. The default
            ``1e-8`` is the research transform's. The build's own targets
            divide by ``sigma`` exactly (the statistics file's ``sigma``
            already carries the guard), so pass ``eps=0`` to reproduce a truth
            file bit for bit; the two differ by a relative ``1e-8 / sigma``.

    To reproduce a build's regularized value from USD millions:
    ``regularize(v, k_item, mu, sigma, scale=scale_at_origin, clip=6.0, eps=0)``.
    All arguments broadcast.
    """
    z = (transform(v, k, scale) - mu) / (sigma + eps)
    if clip is not None:
        z = np.clip(z, -float(clip), float(clip))
    return z


def de_regularize(x, k, mu, sigma, *, scale=None):
    """Inverse of :func:`regularize` (without its clamp):

        v = sinh(x * sigma + mu) / (k + 1e-8)                  # default
        v = sinh(x * sigma + mu) / (k + 1e-8) * scale          # scale=

    ``k`` has the same meaning as in :func:`regularize`: the multiplier inside
    ``asinh``, i.e. ``k_item / scale`` to get USD millions back, unless
    ``scale=`` is passed, in which case ``k = k_item``.

    Two properties of the inverse, kept from the research code rather than
    changed here:

    * the divisor is ``k + 1e-8``, not ``k``, and ``x * sigma`` uses ``sigma``
      without the ``1e-8`` that :func:`regularize` adds by default. The round
      trip is therefore exact only to a relative ``1e-8 / k`` (and
      ``1e-8 / sigma``). That is negligible for the per-item constants
      (0.01 .. 1000), but NOT for the size-folded form ``k = k_item / scale``,
      where it is ``1e-8 * scale / k_item``: 10% for ``k_item = 0.01`` and a
      size proxy of USD 100 billion (``scale = 1e5``). Pass ``scale=`` instead;
      the epsilon then applies to ``k_item`` alone.
    * a clamped ``x`` (``|x| = 6``) does not invert to the original value; the
      clamp discards it.
    """
    t = np.asarray(x) * sigma + mu
    v = np.sinh(t) / (k + _EPS)
    if scale is not None:
        v = v * _valid_scale(scale)
    return v


def get_derivative_s(v, k, mu, sigma):
    """d/dv of :func:`regularize` -- the Jacobian factor for change-of-variables
    density work (e.g. converting a regularized-space density back to raw units).

        d/dv regularize(v) = k / (sigma * sqrt(1 + (k v)^2))

    ``k`` is the multiplier inside ``asinh``, as in :func:`regularize`
    (``k_item / scale`` when ``v`` is in USD millions). The clamp is ignored.
    """
    v = np.asarray(v)
    return k / (sigma * np.sqrt(1 + np.power(k * v, 2)) + _EPS)
