"""Do pyroCb days stand out from other days at the same place and time of year?

Each pyroCb day is ranked against a baseline: the days of all years at the same grid cell, within 15
calendar days of its date, that are not close to a pyroCb there. The mean rank is a within-cell AUC:
the chance that a pyroCb day scores higher than a baseline day. 0.5 is no skill, 1 is perfect. Because
place and season are held fixed, an index earns nothing for knowing that summers are fiery or that
Oregon burns more than Ohio.

>>> study = EventStudy(cells, daily.time.values, valid=np.isfinite(pft) & np.isfinite(hdw))
>>> study.auc({"PFT": -pft, "HDW": hdw})
>>> study.shuffled(rng=0).auc({"PFT": -pft})       # should be close to 0.5
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .stats import cluster_bootstrap_ci, days_apart, percentile_rank, season_day

__all__ = ["EventStudy"]


@dataclass
class _Match:
    day: int            # index of the event's day
    row: int
    col: int
    baseline: np.ndarray  # indices of its baseline days
    cluster: str
    offset: int         # days between the event and the day used for it
    event: int          # row in ``events``


class EventStudy:
    """Event days and their baselines, ready to score any daily index.

    Parameters
    ----------
    events
        Table from :func:`~pyrocb.analysis.inventory.events_on_grid`.
    dates
        Dates of the first axis of the arrays to be scored. Days may be missing, as in runs that take
        every fourth day.
    valid
        Optional boolean array (time, latitude, longitude). Days where it is False are used neither as
        events nor as baseline. Pass the days on which *all* indices exist, so that they are compared
        on the same sample.
    max_offset
        An event without its own day in ``dates`` uses the nearest one, at most this many days away.
    window
        Half-width of the baseline season, in days.
    exclusion
        Baseline days are more than this many days from any event at the cell.
    min_baseline
        Events with fewer baseline days are dropped.

    All arrays given to the methods have shape (time, latitude, longitude), with **higher values meaning
    more danger**: pass ``-pft``, not ``pft``.
    """

    def __init__(self, events, dates, valid=None, *, max_offset: int = 2, window: int = 15, exclusion: int = 2,
                 min_baseline: int = 20, _blocked=None):
        self.events, self.dates = events.reset_index(drop=True), pd.DatetimeIndex(dates)
        self.valid = None if valid is None else np.asarray(valid)
        self._options = dict(max_offset=max_offset, window=window, exclusion=exclusion, min_baseline=min_baseline)
        season, year = season_day(self.dates), self.dates.year.values
        blocked = {}
        for table in (self.events, _blocked):
            for e in (() if table is None else table.itertuples()):
                near = np.abs((self.dates - e.fire_day).days) <= exclusion
                blocked[e.row, e.col] = blocked.get((e.row, e.col), False) | near
        self.matches = []
        for k, e in enumerate(self.events.itertuples()):
            usable = np.ones(len(self.dates), bool) if self.valid is None else self.valid[:, e.row, e.col]
            gap = np.abs((self.dates - e.fire_day).days)
            candidates = np.flatnonzero((year == e.fire_day.year) & (gap <= max_offset) & usable)
            if not candidates.size:
                continue
            day = int(candidates[np.argmin(gap[candidates])])
            baseline = np.flatnonzero(~blocked[e.row, e.col] & usable & (days_apart(season, season[day]) <= window))
            if len(baseline) >= min_baseline:
                self.matches.append(_Match(day, e.row, e.col, baseline, e.cluster, int(gap[day]), k))

    def __len__(self):
        return len(self.matches)

    def _selected(self, max_offset):
        return [m for m in self.matches if max_offset is None or m.offset <= max_offset]

    def ranks(self, risk, max_offset: int | None = None) -> pd.DataFrame:
        """One row per event: its value and its rank (0 to 1) among the baseline days."""
        risk = np.asarray(risk)
        rows = [{"event": m.event, "offset": m.offset, "cluster": m.cluster, "value": risk[m.day, m.row, m.col],
                 "rank": percentile_rank(risk[m.baseline, m.row, m.col], risk[m.day, m.row, m.col])}
                for m in self._selected(max_offset)]
        return pd.DataFrame(rows, columns=["event", "offset", "cluster", "value", "rank"])

    @staticmethod
    def _summary(name, table, rng):
        ok = table[np.isfinite(table["rank"])]
        low, high = cluster_bootstrap_ci(ok["rank"], ok["cluster"], rng=rng)
        return {"index": name, "auc": ok["rank"].mean(), "ci_low": low, "ci_high": high,
                "top_decile": (ok["rank"] >= 0.9).mean() if len(ok) else np.nan, "n_events": len(ok),
                "n_fires": ok["cluster"].nunique()}

    def auc(self, indices: dict, *, max_offset: int | None = None, rng=0) -> pd.DataFrame:
        """Within-cell AUC of each index, with a 95 % interval from resampling whole fires.

        ``top_decile`` is the share of events above the 90th percentile of their baseline (no skill: 0.1).
        """
        if not self._selected(max_offset):
            raise ValueError("no event falls on the given dates and cells; check years, months and the land mask")
        rng = np.random.default_rng(rng)
        return pd.DataFrame([self._summary(name, self.ranks(x, max_offset), rng)
                             for name, x in indices.items()]).set_index("index")

    def matched_auc(self, risk, matched_on, *, k: int = 15, max_offset: int | None = None, rng=0) -> pd.Series:
        """AUC of ``risk`` among the ``k`` baseline days most alike in ``matched_on``.

        Asks whether an index adds something to another: with ``risk=-pft`` and ``matched_on=hdw``,
        whether PFT is low on pyroCb days compared with other days of the same HDW.
        """
        risk, other = np.asarray(risk), np.asarray(matched_on)
        rows = []
        for m in self._selected(max_offset):
            gap = np.abs(other[m.baseline, m.row, m.col] - other[m.day, m.row, m.col])
            near = m.baseline[np.argsort(gap)[:k]]
            rows.append({"cluster": m.cluster, "rank": percentile_rank(risk[near, m.row, m.col],
                                                                       risk[m.day, m.row, m.col])})
        return pd.Series(self._summary("matched", pd.DataFrame(rows, columns=["cluster", "rank"]),
                                       np.random.default_rng(rng))).drop("index")

    def lift(self, flag, *, max_offset: int | None = None) -> pd.Series:
        """How much more often a yes/no condition holds on event days than on baseline days."""
        flag = np.asarray(flag, bool)
        chosen = self._selected(max_offset)
        events = np.mean([flag[m.day, m.row, m.col] for m in chosen])
        baseline = np.mean([flag[m.baseline, m.row, m.col].mean() for m in chosen])
        return pd.Series({"events": events, "baseline": baseline,
                          "lift": events / baseline if baseline else np.nan, "n_events": len(chosen)})

    def shuffled(self, rng=None, *, avoid_events: bool = True) -> "EventStudy":
        """The same study with every event moved to a random day of its year at its own cell.

        A sound method scores close to 0.5 here. Slightly more is expected, because events stay in their own
        year and pyroCb summers tend to be dangerous throughout. Repeat it to see the spread. With
        ``avoid_events`` real event days are used neither as random days nor in the baseline; otherwise
        a shuffled event can land on a real one.
        """
        rng = np.random.default_rng(rng)
        gap = self._options["exclusion"]
        real = self.events.groupby(["row", "col"])["fire_day"].apply(list).to_dict()
        rows = []
        for e in self.events.to_dict("records"):
            days = self.dates[self.dates.year == e["fire_day"].year]
            if avoid_events:
                for d in real[e["row"], e["col"]]:
                    days = days[np.abs((days - d).days) > gap]
            if len(days):
                rows.append({**e, "fire_day": days[rng.integers(len(days))]})
        table = pd.DataFrame(rows, columns=self.events.columns).drop_duplicates(["row", "col", "fire_day"])
        return EventStudy(table, self.dates, self.valid, **self._options,
                          _blocked=self.events if avoid_events else None)

    def logistic(self, predictors: dict, *, max_offset: int | None = 1, rng=0) -> tuple:
        """Combine indices with a logistic regression, tested on years it has not seen.

        For each year in turn the model is fitted to all other years and scores that year. An event is
        then ranked against its baseline, each day scored by the model that did not see it. Standardise the
        predictors first (:func:`~pyrocb.analysis.stats.season_zscore`). Needs scikit-learn.

        Returns ``(summary, weights)``. ``weights`` has the coefficients of a fit to all years, and their
        range over the yearly fits: a range that spans zero means the predictor's role is not settled.
        """
        from sklearn.linear_model import LogisticRegression
        label = {}
        for m in self.matches:
            for d in m.baseline:
                label.setdefault((int(d), m.row, m.col), 0)
        for m in self.matches:
            label[m.day, m.row, m.col] = 1
        keys = np.array(list(label))
        y = np.fromiter(label.values(), int)
        x = np.column_stack([np.asarray(p)[tuple(keys.T)] for p in predictors.values()])
        good = np.isfinite(x).all(axis=1)
        year = self.dates.year.values[keys[:, 0]]
        score, folds = np.full(len(y), np.nan), []
        for held_out in np.unique(year):
            train, test = good & (year != held_out), good & (year == held_out)
            if not test.any() or len(np.unique(y[train])) < 2:
                continue
            model = LogisticRegression(max_iter=2000).fit(x[train], y[train])
            score[test] = model.decision_function(x[test])
            folds.append(model.coef_[0])
        if not folds:
            raise ValueError("events in at least two years are needed")
        lookup = dict(zip(map(tuple, keys.tolist()), score))
        rows = [{"cluster": m.cluster, "rank": percentile_rank([lookup[int(d), m.row, m.col] for d in m.baseline],
                                                               lookup[m.day, m.row, m.col])}
                for m in self._selected(max_offset)]
        weights = pd.DataFrame({"weight": LogisticRegression(max_iter=2000).fit(x[good], y[good]).coef_[0],
                                "fold_min": np.min(folds, axis=0), "fold_max": np.max(folds, axis=0)},
                               index=pd.Index(predictors, name="predictor"))
        summary = pd.Series(self._summary("model", pd.DataFrame(rows, columns=["cluster", "rank"]),
                                          np.random.default_rng(rng))).drop("index")
        return summary, weights
