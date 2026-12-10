"""Hand edits applied to a seeded SEG list (exec'd at the end of a spec file).
bridge(SEG, a, b, typ='armco', note): drop every segment inside [a, b] and join the barrier ending at a to the one
    starting at b with a straight line (track-over-road decks: the parapet line; detection holes; spikes).
retype(SEG, a, b, typ): set the type of the segments starting in [a, b)."""


def _end_e(seg):
    w = seg[4]
    return (w[-1][1] + w[-1][2]) / 2 if seg[3] == 'ridge' else w[-1][1]


def _start_e(seg):
    w = seg[4]
    return (w[0][1] + w[0][2]) / 2 if seg[3] == 'ridge' else w[0][1]


def bridge(SEG, a, b, typ='armco'):
    before = [s for s in SEG if s[1] <= a + 0.01]
    after = [s for s in SEG if s[0] >= b - 0.01]
    inside = [s for s in SEG if s not in before and s not in after]
    assert all(a - 0.01 <= s[0] and s[1] <= b + 0.01 for s in inside), ('bridge cuts a segment', a, b, [s[:2] for s in inside])
    ea = _end_e(before[-1]) if before else _start_e(after[0])
    eb = _start_e(after[0]) if after else ea
    SEG[:] = before + [(a, b, typ, 'pts', [(a, round(ea, 2)), (b, round(eb, 2))])] + after


def retype(SEG, a, b, typ):
    for k, s in enumerate(SEG):
        if a <= s[0] < b:
            SEG[k] = (s[0], s[1], typ) + tuple(s[3:])
