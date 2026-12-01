"""Vibration trend classification and onset estimation.

Reads every ``*.in`` file (one UTF-8 JSON line with ``timestamps`` and
``values``) from ``MAKEFUN_INPUT_DIR`` and writes the matching ``*.out``
file (one UTF-8 JSON line with ``label`` and ``onset_time``) to
``MAKEFUN_OUTPUT_DIR``.

Method outline (all statistics are robust medians, O(n log n) overall):

1.  Split off inactive "floor" readings: they sit at a low level separated
    from the active body by a large multiplicative gap in the sorted
    values.  What remains is the active series.
2.  Rules A/B for ``insufficient_data`` on the active series.
3.  Flag isolated sensor glitches (a reading far from *both* immediate
    active neighbours).  Glitches keep their timestamps for the counting
    rules but are removed for shape analysis.
4.  Scan a rolling-median smoothed series for the first sustained
    departure above a local baseline (median/IQR of the preceding
    window).  A departure that recovers is a spike; one that persists to
    the end is a step or a rise, separated by whether the late post-onset
    level is still climbing.  Short decaying runs that start at their
    peak are restart transients and are skipped.
5.  If nothing confirmed is found, apply rule C to a short elevated tail;
    otherwise the series is ``no_change``.
"""

import json
import os
from bisect import bisect_left, insort
from statistics import median

CHANGE_LABELS = ("sustained_rise", "step_stable", "spike_recovery")


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def sliding_median(vals, width):
    """Median of a centred sliding window; O(n * width)."""
    n = len(vals)
    if n == 0:
        return []
    half = width // 2
    window = sorted(vals[: min(n, half + 1)])
    out = []
    for i in range(n):
        # window holds vals[max(0, i-half) .. min(n-1, i+half)]
        out.append(window[len(window) // 2] if len(window) % 2 == 1
                   else 0.5 * (window[len(window) // 2 - 1] + window[len(window) // 2]))
        lo = i - half
        hi = i + half
        if lo >= 0:
            del window[bisect_left(window, vals[lo])]
        if hi + 1 < n:
            insort(window, vals[hi + 1])
    return out


def trailing_stats(vals, times, days, min_count, max_count):
    """For each i: (upper quartile, iqr) of the vals before i inside a
    trailing time window of ``days`` days (at least ``min_count``
    readings when available, at most ``max_count``).  A time-based
    window keeps the baseline from chasing a gradual rise when sampling
    is dense, and the upper quartile is the reference level because
    recurring operating levels alternate below the top of the normal
    band -- an upward departure must clear that top."""
    n = len(vals)
    med = [0.0] * n
    iqr = [0.0] * n
    window = []
    left = 0
    for i in range(n):
        if window:
            m = len(window)
            med[i] = window[(3 * m) // 4]
            iqr[i] = window[(3 * m) // 4] - window[m // 4]
        else:
            med[i] = vals[i]
            iqr[i] = 0.0
        insort(window, vals[i])
        # Drop readings that fall out of the time window, but keep at
        # least min_count of the most recent ones.
        while left < i:
            too_old = times[left] < times[i] - days
            too_many = (i - left + 1) > max_count
            keep_min = (i - left + 1) <= min_count
            if (too_old or too_many) and not keep_min:
                del window[bisect_left(window, vals[left])]
                left += 1
            else:
                break
    return med, iqr


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


# --------------------------------------------------------------------------
# floor / active separation
# --------------------------------------------------------------------------

def floor_threshold(times, values):
    """Return a threshold T such that values <= T are inactive floor
    readings, or None when no convincing floor level exists.

    A floor level shows up as the lowest group of values, cut off from
    the rest by a large multiplicative gap, with a median far below the
    active median.  The one dangerous confusion is a genuine low plateau
    before a huge step: that block is dense in time and sits at the very
    start, so it is protected by a density check.
    """
    n = len(values)
    if n < 4:
        return None
    sv = sorted(values)
    best = None
    best_ratio = 0.0
    for k in range(1, n):
        if sv[k] <= 0 or sv[k - 1] <= 0:
            continue
        ratio = sv[k] / sv[k - 1]
        # Among convincing splits the largest gap wins: a floor
        # cluster's own internal gaps are much smaller than the gap
        # separating it from the active body.  A later candidate must
        # beat the current best clearly, so near-ties keep the lower
        # threshold.
        if ratio < 1.45 or ratio <= best_ratio * 1.2:
            continue
        lower = sv[:k]
        upper = sv[k:]
        if len(lower) < 2 or len(lower) > 0.6 * n:
            continue
        if median(lower) > 0.30 * median(upper):
            continue
        best = sv[k - 1]
        best_ratio = ratio
    if best is None:
        return None
    low_idx = [i for i in range(n) if values[i] <= best]
    high_idx = [i for i in range(n) if values[i] > best]
    # Density guard: a contiguous block at one end of the series with a
    # sampling density comparable to the active body is a real plateau,
    # not an inactive floor -- unless the level gap is extreme.
    if low_idx and high_idx:
        med_lo = median([values[i] for i in low_idx])
        med_hi = median([values[i] for i in high_idx])
        is_prefix = low_idx == list(range(len(low_idx)))
        is_suffix = low_idx == list(range(n - len(low_idx), n))
        if is_prefix or is_suffix:
            lo_t = [times[i] for i in low_idx]
            hi_t = [times[i] for i in high_idx]
            span_lo = max(1e-9, lo_t[-1] - lo_t[0])
            span_hi = max(1e-9, hi_t[-1] - hi_t[0])
            dens_lo = len(low_idx) / span_lo
            dens_hi = len(high_idx) / span_hi
            if dens_lo >= 0.5 * dens_hi and med_lo > 0.05 * med_hi:
                return None
    return best


# --------------------------------------------------------------------------
# classification
# --------------------------------------------------------------------------

def classify(times, values):
    """Return (label, onset_time_or_None)."""
    n = len(times)
    if n == 0:
        return "insufficient_data", None

    # --- active series (floor readings excluded) -------------------------
    thr = floor_threshold(times, values)
    if thr is None:
        active = list(range(n))
    else:
        active = [i for i in range(n) if values[i] > thr]
    ta = [times[i] for i in active]
    va = [values[i] for i in active]

    # Rule A: too few active readings (glitches still count here).
    if len(ta) < 15:
        return "insufficient_data", None
    # Rule B: active span too short (glitch timestamps kept).
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    # --- glitch flags -----------------------------------------------------
    m = len(ta)
    glitch = [False] * m
    for i in range(m):
        if 0 < i < m - 1:
            prev_v, next_v = va[i - 1], va[i + 1]
            if (va[i] > 2.0 * prev_v and va[i] > 2.0 * next_v) or (
                va[i] < 0.5 * prev_v and va[i] < 0.5 * next_v
            ):
                glitch[i] = True
    keep = [i for i in range(m) if not glitch[i]]
    ts = [ta[i] for i in keep]
    vs = [va[i] for i in keep]
    k = len(vs)
    if k < 8:
        return "no_change", None

    s = sliding_median(vs, 5)
    base_med, base_iqr = trailing_stats(s, ts, 40.0, 12, 600)

    def theta_at(j):
        med = base_med[j]
        if med <= 0:
            return 0.15
        return clamp(1.0 * base_iqr[j] / med, 0.12, 0.35)

    def counts_ok(onset_time):
        """Confirmed-change counting rules against the active series."""
        pre = [t for t in ta if t < onset_time]
        post = [t for t in ta if t >= onset_time]
        if len(pre) < 6 or len(post) < 7:
            return False
        if pre[-1] - pre[0] < 10.0:
            return False
        if post[-1] - post[0] < 14.0:
            return False
        return True

    def refine_onset(j, base, th):
        """Walk back from the crossing index j while the smoothed series
        is still outside the baseline's noise band; the departure begins
        where it last was inside that band."""
        level = base * (1.0 + 0.35 * th)
        i = j
        while i > 0 and s[i - 1] > level and j - i < 60:
            i -= 1
        # Shelf trim (applied once): a flat shelf of slightly elevated
        # readings just before the real jump is pre-onset drift, not
        # the departure.  If a run of >=3 nearly equal smoothed values
        # starting at i, spanning >=3 days and staying inside the
        # baseline band, is followed by a clear jump, the departure
        # starts at the jump.
        if i + 3 < len(s):
            r = i
            hi = s[i]
            while r + 1 < len(s) and abs(s[r + 1] - s[i]) <= 0.04 * s[i]:
                r += 1
                hi = max(hi, s[r])
            if (r - i + 1 >= 3 and ts[r] - ts[i] >= 3.0
                    and hi <= base * (1.0 + th)
                    and r + 1 < len(s) and s[r + 1] >= hi * 1.05):
                i = r + 1
        onset_time = ts[i] if i == 0 else 0.5 * (ts[i - 1] + ts[i])
        return i, onset_time

    change = None  # (kind, onset_index, onset_time, base, theta)
    j = 6
    while j + 2 < k:
        base = base_med[j]
        th = theta_at(j)
        lim = base * (1.0 + th)
        if s[j] > lim and s[j + 1] > lim and s[j + 2] > lim:
            # Find where this elevated run ends: two smoothed readings
            # back down at least halfway from the run's peak (so far)
            # toward the baseline.
            end = k
            low_run = 0
            peak_so_far = max(s[j], s[j + 1], s[j + 2])
            for r in range(j + 3, k):
                if s[r] > peak_so_far:
                    peak_so_far = s[r]
                if s[r] <= base + 0.45 * (peak_so_far - base):
                    low_run += 1
                    if low_run >= 2:
                        end = r - 1
                        break
                else:
                    low_run = 0
            run_peak = max(s[j:end]) if end > j else s[j]
            run_span = ts[end - 1] - ts[j] if end > j else 0.0
            # Restart transient: starts at its peak and decays quickly.
            if end < k and s[j] >= 0.95 * run_peak and run_span < 6.0:
                j = end + 1
                continue
            oi, ot = refine_onset(j, base, th)
            if end >= k:
                # Persists to the end: step or rise.
                if counts_ok(ot):
                    change = ("persist", oi, ot, base, th)
                    break
                j = end
                continue
            # Recovers: spike if the tail is back near the baseline and
            # most of the elevation is gone.
            tail = vs[end:]
            tail_level = median(tail[-max(3, len(tail) // 2):]) if tail else base
            recovered = (run_peak - tail_level) >= 0.6 * (run_peak - base)
            # A spike must be a substantial excursion, not a wobble of
            # the operating levels.
            strong = run_peak > base * (1.0 + max(0.35, 1.5 * th))
            if recovered and strong and counts_ok(ot):
                change = ("spike", oi, ot, base, th)
                break
            if recovered:
                # A real but unconfirmable excursion: not a change we may
                # report; keep scanning in case a later change confirms.
                j = end + 1
                continue
            # Ends elevated but the run stopped early (dip): treat as
            # persisting from here.
            if counts_ok(ot):
                change = ("persist", oi, ot, base, th)
                break
            j = end + 1
            continue
        j += 1

    if change is not None:
        kind, oi, ot, base, th = change
        if kind == "spike":
            return "spike_recovery", ot
        post = vs[oi:]
        lp = len(post)
        if lp >= 6:
            w = max(3, lp // 5)
            mid = median(post[lp - 2 * w: lp - w])
            late = median(post[lp - w:])
            if late > mid * (1.0 + max(0.04, th / 4.0)):
                return "sustained_rise", ot
        return "step_stable", ot

    # --- Rule C: short clear departure only at the very end --------------
    # Baseline from the bulk of the series (everything but a possible
    # tail of up to 8 readings).
    bulk = vs[: max(6, k - 8)]
    base_c = median(bulk)
    med_c = base_c if base_c > 0 else 1.0
    iqr_c = 0.0
    if len(bulk) >= 4:
        sb = sorted(bulk)
        iqr_c = sb[(3 * len(sb)) // 4] - sb[len(sb) // 4]
    th_c = clamp(1.0 * iqr_c / med_c, 0.12, 0.35)
    lim_c = base_c * (1.0 + th_c)
    tail_count = 0
    while tail_count < k and vs[k - 1 - tail_count] > lim_c:
        tail_count += 1
    if 2 <= tail_count <= 5:
        first_tail = k - tail_count
        tail_vals = vs[first_tail:]
        # Not C: a return to an earlier high regime.
        earlier_high = median(vs[: max(3, k // 2)])
        decays = all(
            tail_vals[i + 1] <= tail_vals[i] * 1.02
            for i in range(len(tail_vals) - 1)
        )
        if median(tail_vals) > 0.9 * earlier_high and earlier_high > lim_c:
            pass  # return to an earlier high regime
        elif decays and tail_vals[0] == max(tail_vals):
            pass  # decaying transient shape
        else:
            # Time condition on the full active timestamps (glitches in).
            last_active = ta[-1]
            t_first_tail = ts[first_tail]
            pre_active = [t for t in ta if t < t_first_tail]
            if pre_active:
                midpoint = 0.5 * (pre_active[-1] + t_first_tail)
                if last_active - midpoint < 7.0:
                    return "insufficient_data", None
    return "no_change", None


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------

def solve_case(times, values):
    label, onset = classify(times, values)
    if label in CHANGE_LABELS:
        lo, hi = times[0], times[-1]
        onset = min(max(float(onset), lo), hi)
    else:
        onset = None
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.loads(fh.readline())
        result = solve_case(data["timestamps"], data["values"])
        out_name = name[: -len(".in")] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
