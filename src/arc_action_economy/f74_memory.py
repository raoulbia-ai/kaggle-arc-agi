"""F74 (2026-09-07): generic click-consequence memory / hidden-state observable.

Two independent games (cd82 L2, r11l L3) proved that decisive game state can be
invisible to pixel observables and constructed by the agent's own interaction
history.  F74 gives the agent a compact causal-history feature:

  every click is aggregated into MULTI-SCALE SPATIAL BUCKETS derived from the
  board (coarse tiles, row bands, column bands, quadrants, whole board); after
  a delayed harmful outcome (death), the learner searches for the (bucket,
  count) pair that is CONSTANT across harmful histories and never reached in
  safe ones — yielding rules of the form:

      "interactions in region R have tolerance N; the (N+1)-th is harmful"

  exposed to the policy as a veto/risk query.  No game coordinates, thresholds
  or prefixes are encoded; rules are learned online from experience.
"""
import collections


def buckets_of(cell, w=64, h=64, G=None, rare_classes=()):
    """multi-scale bucket ids for a click cell: absolute rectangles plus
    ENTITY-RELATIVE buckets (near a rare-class cell) when a grid is given."""
    x, y = cell
    out = [("tile44", x * 4 // w, y * 4 // h),
           ("row4", y * 4 // h), ("col4", x * 4 // w),
           ("row8", y * 8 // h), ("col8", x * 8 // w),
           ("half_y", y * 2 // h), ("half_x", x * 2 // w),
           ("board",)]
    if G is not None:
        import numpy as _np
        for c in rare_classes:
            cells = _np.argwhere(G == c)
            if len(cells):
                d = int(_np.abs(cells - [y, x]).max(axis=1).min())
                if d <= 2:
                    out.append(("near", c, "d2"))
                if d <= 5:
                    out.append(("near", c, "d5"))
                out.append(("clicked", c) if d == 0 else ("notme", c))
    return [tuple(map(str, b)) for b in out]


class EventMemory:
    def __init__(self, w=64, h=64):
        self.w, self.h = w, h
        self.counts = collections.Counter()     # bucket -> clicks this life
        self.history = []                       # this life's click cells
        self.lethal_profiles = []               # per observed death: {bucket: count}
        self.safe_profiles = []                 # per survived life: {bucket: count}
        self.rules = {}                         # bucket -> tolerance (max safe count)

    # ---- recording -------------------------------------------------------
    def record_click(self, cell, G=None, rare_classes=()):
        self.history.append(tuple(cell))
        for b in buckets_of(cell, self.w, self.h, G, rare_classes):
            self.counts[b] += 1

    def predict_lethal_g(self, cell, G=None, rare_classes=()):
        for b in buckets_of(cell, self.w, self.h, G, rare_classes):
            tol = self.rules.get(b)
            if tol is not None and self.counts[b] >= tol:
                return True
        return False

    def life_ended(self, death):
        prof = dict(self.counts)
        (self.lethal_profiles if death else self.safe_profiles).append(prof)
        self.counts = collections.Counter()
        self.history = []
        if death:
            self._learn()

    # ---- learning --------------------------------------------------------
    def _learn(self):
        """Deaths can have DIFFERENT hidden causes, so rules come from modal clustering:
        a (bucket, count) rule qualifies when >=3 deaths share the same count c (>=2) in
        that bucket and no safe life ever reached c there.  Non-matching deaths are simply
        attributed to other causes and do not veto the rule."""
        self.rules = {}
        candidates = set().union(*[p.keys() for p in self.lethal_profiles]) \
            if self.lethal_profiles else set()
        for b in candidates:
            counts = collections.Counter(p.get(b, 0) for p in self.lethal_profiles
                                         if p.get(b, 0) >= 2)
            if not counts:
                continue
            c, support = counts.most_common(1)[0]
            if support < 3 or c < 4:
                continue                        # weak clusters and tiny tolerances are noise
            if all(p.get(b, 0) < c for p in self.safe_profiles):
                self.rules[b] = c - 1           # tolerance = modal death count - 1

    # ---- prediction / veto ----------------------------------------------
    def predict_lethal(self, cell):
        """True if this click would exceed a learned tolerance."""
        for b in buckets_of(cell, self.w, self.h):
            tol = self.rules.get(b)
            if tol is not None and self.counts[b] >= tol:
                return True
        return False

    def sharpest_rule(self):
        """the most specific learned rule (for reporting)."""
        if not self.rules:
            return None
        return min(self.rules.items(), key=lambda kv: kv[1])
