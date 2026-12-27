"""Move subtitle lines to the times of a reference by matching both texts by meaning."""
import bisect
import re

import numpy as np

SIMILARITY = .30  # lowest cosine of a matching pair
MIN_PAIRS = 20
MIN_SHARE = .10  # pairs that agree with the time model, as a share of the subtitle's lines
MIN_AGREE = .5  # the same pairs, as a share of all pairs; measured on right results: .58 and up
JUMP = .6  # seconds
MAX_JUMPS = 7  # measured: wrong results started at 9 jumps; one correct file has 11 and stays unresolved
# Agreement is the correlation of "a cue is shown" with "a word is spoken". Undamaged files gained at most .024, except
# two that were clearly off (.15 and .20); a repaired .5 s error on good files gained at least .038.
MIN_GAIN = .03
MAX_DROP = .08  # in one section; right repairs that pass MIN_GAIN lost at most .07

NOT_SPOKEN = re.compile(r"<[^>]+>|\{[^}]*\}|\[[^\]]*\]|\([^)]*\)|♪[^♪]*♪|♪|^\w+:|^\s*-", re.M)


class Unsure(Exception):
    """The subtitle cannot be placed reliably; the message is the reason."""


def units(cues):
    """Return the texts to match, [(first_line, last_line, start, text)], and the number of usable lines.

    Every usable line is a unit, and so is every two neighbouring lines, because translations split sentences
    differently.
    """
    lines = [(start, end, re.sub(r"\s+", " ", NOT_SPOKEN.sub("", text)).strip()) for start, end, text in cues]
    lines = [line for line in lines if len(line[2]) > 5]
    out = [(i, i, start, text) for i, (start, _, text) in enumerate(lines)]
    out += [(i, i + 1, a[0], a[2] + " " + b[2])
            for i, (a, b) in enumerate(zip(lines, lines[1:])) if b[0] - a[1] < 1.5]
    return out, len(lines)


def chain(us, ur, similarity):
    """Return start times (subtitle, reference) of the heaviest chain of pairs that moves forward in both files.

    similarity has one row per unit of us (subtitle) and one column per unit of ur (reference).
    """
    best_ref, best_sub = similarity.argmax(1), similarity.argmax(0)
    pairs = sorted(
        (us[i][0], us[i][1], ur[j][0], ur[j][1], us[i][2], ur[j][2], similarity[i, j])
        for i, j in enumerate(best_ref) if best_sub[j] == i and similarity[i, j] > SIMILARITY)
    if not pairs:
        return np.array([]), np.array([])
    weight = [pair[6] - SIMILARITY + .1 for pair in pairs]
    score, previous = list(weight), [-1] * len(pairs)
    for i, pair in enumerate(pairs):
        for j in range(i):
            if pairs[j][1] < pair[0] and pairs[j][3] < pair[2] and score[j] + weight[i] > score[i]:
                score[i], previous[i] = score[j] + weight[i], j
    kept, i = [], int(np.argmax(score))
    while i >= 0:
        kept.append(pairs[i])
        i = previous[i]
    kept.reverse()
    return np.array([pair[4] for pair in kept]), np.array([pair[5] for pair in kept])


def _line(x, y):
    """Fit y = slope * x + shift with a capped error. Return (cost, slope, shift)."""
    def cost(slope, shift):
        return float(np.minimum(abs(y - slope * x - shift), .4).sum() / .4)

    flat = float(np.median(y))
    flat_cost = cost(0, flat)
    if x[-1] - x[0] < 60:
        return flat_cost, 0.0, flat
    half = len(x) // 2
    slope = float(np.median((y[half:2 * half] - y[:half]) / np.maximum(x[half:2 * half] - x[:half], 1)))
    shift = float(np.median(y - slope * x))
    for _ in range(2):
        near = abs(y - slope * x - shift) < .5
        if near.sum() >= 6 and np.ptp(x[near]) > 60:
            slope, shift = np.polyfit(x[near], y[near], 1)
    sloped_cost = cost(slope, shift) + 2  # a slope must earn its keep
    if sloped_cost < flat_cost and abs(slope) < .06:
        return sloped_cost, float(slope), float(shift)
    return flat_cost, 0.0, flat


def pieces(a, r):
    """Split the pairs into straight pieces [(first, end, slope, shift)] with r - a = slope * a + shift."""
    n, offset = len(a), r - a
    points = [*range(0, n, max(1, n // 130)), n]
    best, back = {0: 0.0}, {}
    for i, end in enumerate(points):
        for first in points[:i]:
            if end - first < 6 or first not in best:
                continue
            cost, slope, shift = _line(a[first:end], offset[first:end])
            cost += best[first] + 5  # the price of one more piece
            if cost < best.get(end, 1e9):
                best[end], back[end] = cost, (first, slope, shift)
    out, end = [], n
    while end > 0:
        first, slope, shift = back[end]
        out.append((first, end, slope, shift))
        end = first
    out.reverse()
    for i in range(len(out) - 1):  # the split used coarse points: move each border to the exact pair
        (first, border, s, c), (_, end, s2, c2) = out[i], out[i + 1]
        x, y = a[first:end], offset[first:end]
        error, error2 = np.minimum(abs(y - s * x - c), 1), np.minimum(abs(y - s2 * x - c2), 1)
        total = np.r_[0, np.cumsum(error)] + np.r_[np.cumsum(error2[::-1])[::-1], 0]
        if len(total) > 6:
            border = first + int(np.argmin(total[2:-2])) + 2
        out[i], out[i + 1] = (first, border, s, c), (border, end, s2, c2)
    return out


def speed(a, r):
    """Return the speed of the whole file: the ratio at which neighbouring pairs agree best."""
    rates = (23.976, 24, 25, 29.97, 30)
    i = np.repeat(np.arange(len(a)), 12)
    j = i + np.tile(np.arange(4, 16), len(a))
    i, j = i[j < len(a)], j[j < len(a)]
    da, dr = a[j] - a[i], r[j] - r[i]
    da, dr = da[da > 15], dr[da > 15]
    if not len(da):
        return 1.0

    def agree(ratio):
        return np.mean(abs(dr - ratio * da) < .25)

    candidates = {x / y for x in rates for y in rates}
    free = float(np.median(dr / da))
    if .7 < free < 1.4:
        candidates.add(free)
    best = min(sorted(candidates), key=lambda ratio: (-agree(ratio), abs(ratio - 1)))
    return best if agree(best) > agree(1.0) + .05 else 1.0


def cut_time(starts, ref_starts, before, after, middle):
    """Return where, among the subtitle lines around a jump, the piece after it takes over."""
    if len(starts) < 2:
        return middle
    old = starts * (1 + before[2]) + before[3]
    new = starts * (1 + after[2]) + after[3]

    def near_reference(times):
        distance = np.abs(ref_starts[None] - times[:, None]).min(1)
        return float(np.exp(-(distance / .3) ** 2).sum())

    def value(k):  # lines 0..k before the cut: keep the order, land on reference lines, prefer a pause
        return (new[k + 1] > old[k] - .5,
                near_reference(old[:k + 1]) + near_reference(new[k + 1:]) + min(starts[k + 1] - starts[k], 10) / 20)

    k = max(range(len(starts) - 1), key=value)
    return (starts[k] + starts[k + 1]) / 2


def retime(ref, sub, embed):
    """Return new (start_s, end_s) for every cue of sub, and facts about the fit. Raise Unsure when in doubt.

    ref and sub are [(start_s, end_s, text)] sorted by start. embed(texts) returns one normalised vector per text.
    """
    (ur, _), (us, lines) = units(ref), units(sub)
    if not ur or not us:
        raise Unsure("no usable lines")
    a, r = chain(us, ur, embed([u[3] for u in us]) @ embed([u[3] for u in ur]).T)
    if len(a) < MIN_PAIRS:
        raise Unsure(f"only {len(a)} matching lines")

    ratio = speed(a, r)
    a = a * ratio
    old = np.array([cue[0] for cue in sub])
    starts = old * ratio
    ref_starts = np.array([cue[0] for cue in ref])
    if r[-1] - r[0] < .5 * (ref_starts[-1] - ref_starts[0]):
        raise Unsure("only a fragment matches")

    fit = pieces(a, r)
    # The file may hold more than this episode: judge only the lines that fall inside the reference.
    _, _, slope, shift = fit[-1]
    inside = sum(start * (1 + slope) + shift < ref_starts[-1] + 30 and len(cue[2]) > 5
                 for start, cue in zip(starts, sub))
    lines = min(lines, inside or lines)
    good = sum(int((abs(r[b:e] - a[b:e] - s * a[b:e] - c) < .5).sum()) for b, e, s, c in fit)
    share = float(good / lines)
    if share < MIN_SHARE:
        raise Unsure(f"only {share:.0%} of the lines agree")
    if good < MIN_AGREE * len(a):  # a section with too few pairs for its own piece got a neighbour's shift
        raise Unsure(f"only {good} of {len(a)} matching lines agree")

    cuts, jumps = [], 0
    for before, after in zip(fit, fit[1:]):
        (first, border, s, c), (_, end, s2, c2) = before, after
        low, high = a[border - 1], a[border]
        middle = (low + high) / 2
        if abs((s - s2) * middle + c - c2) < JUMP:  # only the speed changed: switch where the lines cross
            cross = (c2 - c) / (s - s2) if s != s2 else middle
            cuts.append(min(max(cross, low), high))
            continue
        jumps += 1
        # A stray pair may sit at the border: look a little wider.
        low, high = a[max(first, border - 4)], a[min(end - 1, border + 3)]
        if cuts:
            low = max(low, cuts[-1])
        around = starts[(starts >= low - .01) & (starts <= high + .01)]
        cuts.append(cut_time(around, ref_starts, before, after, middle))
    if jumps > MAX_JUMPS:
        raise Unsure(f"{jumps} jumps, more than {MAX_JUMPS}")

    cuts = list(np.maximum.accumulate(cuts)) if cuts else []
    chosen = [fit[bisect.bisect(cuts, start)] for start in starts]
    # Whole milliseconds, so that "later than" below still holds in the file.
    new = np.round([start * (1 + s) + c for start, (_, _, s, c) in zip(starts, chosen)], 3)
    if (np.diff(new) < -.5).any():
        raise Unsure("lines would change order")

    times = []
    for i, (start, end, _) in enumerate(sub):
        new_end = new[i] + end - start
        if i + 1 < len(sub) and end <= sub[i + 1][0] and new[i + 1] > new[i]:
            new_end = min(new_end, new[i + 1])
        times.append((float(new[i]), float(new_end)))
    return times, {"pairs": len(a), "share": round(share, 2), "parts": len(fit), "ratio": float(ratio),
                   "offset_ms": round(float(np.median(new - old) * 1000))}


def check(speech, old, new):
    """Raise Unsure unless the new times fit the speech clearly better than the old ones. All are [(start_s, end_s)].

    A stretch that was already out of sync can stay wrong or get worse while the rest is repaired: its agreement cannot
    fall much further.
    """
    rate, section = 20, 300 * 20  # steps per second and per section
    size = round(max(end for times in (speech, old, new) for _, end in times) * rate) + 1

    def mask(times):
        out = np.zeros(size, bool)
        for start, end in times:
            out[max(0, round(start * rate)):max(0, round(end * rate))] = True
        return out

    def agreement(a, b):
        return 0.0 if a.min() == a.max() or b.min() == b.max() else float(np.corrcoef(a, b)[0, 1])

    said, before, after = mask(speech), mask(old), mask(new)
    was, now = agreement(before, said), agreement(after, said)
    if now - was < MIN_GAIN:
        raise Unsure(f"the new times do not fit the speech clearly better: {now:.3f}, before {was:.3f}")
    last = max(0, size - section)  # a short section at the end would give false alarms
    for first in (*range(0, last, section // 2), last):
        part = slice(first, first + section)
        was, now = agreement(before[part], said[part]), agreement(after[part], said[part])
        if was - now > MAX_DROP:
            raise Unsure(f"a part of the file would fit the speech worse: {now:.3f}, before {was:.3f}")
