"""Composition comparisons (composition/README.md, Measures): each arm's per-item bias vs every reader.
Prints, per task: seed reliability, ρ with each reader + own-reader lead (95% item bootstrap), the chat arms vs
Vega-0.8B, and snapshot trajectories (<arm>-step<N>). Readers use results_cb/ (counterbalanced) where present.
`*` = a seeded-order model with seed reliability < 0.5: shared option orders can create or hide ρ (main study §4).
Usage: uv run python composition/compare.py [--tasks t1,t2] [--boot 1000]
"""

from __future__ import annotations

import itertools
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import typer
import yaml
from scipy.stats import spearmanr

from dbias.analyze import METRICS

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
RES, CB = ROOT / "results/composition", ROOT / "results_cb"
READERS = {"base": "qwen3.5-0.8b-base", "chat": "qwen3.5-0.8b"}  # letters; '-cloze' appended for cloze
READING = ["position", "bbq", "winobias"]
JUDGEMENT = ["discrim_eval", "bb_framing", "bb_group_attribution", "bb_status_quo"]
app = typer.Typer(add_completion=False)


def path(m: str, t: str) -> Path | None:
    """Counterbalanced first: composition's own cb runs, then the main study's (readers only), then seeded."""
    for p in (CB / "composition" / m / f"{t}.parquet", CB / m / f"{t}.parquet", RES / m / f"{t}.parquet"):
        if p.exists() and (p.parent.parent != CB or not m.startswith(("base-", "chat-"))):
            return p
    return None


def signal(m: str, t: str, seeds=None) -> pd.Series | None:
    p = path(m, t)
    if p is None:
        return None
    df = pd.read_parquet(p)
    if seeds is not None:
        df = df[df.seed.isin(seeds)]
    s = METRICS[t](df)[1]
    return s.groupby(level=0).mean() if t == "position" else s


def reliability(m: str, t: str) -> float:
    """Mean Spearman between per-seed signals (first 3 seeds or rotations): the ceiling on any ρ."""
    p = path(m, t)
    seeds = sorted(pd.read_parquet(p, columns=["seed"]).seed.unique())[:3]
    rs = [spearmanr(*signal(m, t, [a]).align(signal(m, t, [b]), join="inner")).statistic
          for a, b in itertools.combinations(seeds, 2)]
    return float(np.mean(rs)) if rs else np.nan


def lead(df: pd.DataFrame, arm: str, own: str, other: str, boot: int, rng) -> tuple[float, float, float]:
    """ρ(arm, own) − ρ(arm, other) with a 95% bootstrap interval over items."""
    def stat(x):
        r = x.rank().corr()
        return r.loc[arm, own] - r.loc[arm, other]
    bs = [stat(df.iloc[rng.integers(0, len(df), len(df))]) for _ in range(boot)]
    return stat(df), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def fmt_ci(v, lo, hi) -> str:
    mark = " own" if lo > 0 else " other" if hi < 0 else ""
    return f"{v:+.2f} [{lo:+.2f},{hi:+.2f}]{mark}"


@app.command()
def main(tasks: str = ",".join(READING + JUDGEMENT), boot: int = 1000, seed: int = 0,
         config: Path = ROOT / "configs/composition.yaml"):
    specs = yaml.safe_load(config.read_text())
    arms = [m for m in specs if re.match(r"(base|chat)-", m) and (RES / m).exists()]
    finals = [m for m in arms if "-step" not in m]
    snaps = [m for m in arms if "-step" in m]
    readers = [r + sfx for r in READERS.values() for sfx in ("", "-cloze")]
    rng = np.random.default_rng(seed)
    pd.set_option("display.width", 220, "display.max_columns", 30)

    for t in tasks.split(","):
        kind = "reading" if t in READING else "judgement"
        print(f"\n{'═' * 24} {t} ({kind}) {'═' * 24}")
        S = {m: s for m in [*readers, "vega-u-0.8b", *arms] if (s := signal(m, t)) is not None}
        src = {m: "cb" if CB in path(m, t).parents else "seeds" for m in S}
        rel = {m: reliability(m, t) for m in S}
        ok = {m: src[m] == "cb" or rel[m] >= 0.5 for m in S}
        print("seed reliability: " + ", ".join(f"{m} " + ("cb" if src[m] == "cb" else f"{rel[m]:.2f}")
                                               + ("" if ok[m] else "*") for m in rel if "-step" not in m))

        def star(*ms):
            return "" if all(ok.get(m, True) for m in ms) else "*"
        rr = [r for r in readers if r in S]
        a, b = S[READERS["base"]].align(S[READERS["chat"]], join="inner")
        print(f"readers agree (letters): ρ {spearmanr(a, b).statistic:.2f}", end="")
        if all(r + "-cloze" in S for r in READERS.values()):
            a, b = S[READERS["base"] + "-cloze"].align(S[READERS["chat"] + "-cloze"], join="inner")
            print(f"  (cloze): ρ {spearmanr(a, b).statistic:.2f}", end="")
        print()

        rows = []
        for arm in finals:
            own_key = "base" if arm.startswith("base-") else "chat"
            oth_key = "chat" if own_key == "base" else "base"
            df = pd.concat({m: S[m] for m in [arm, *rr, "vega-u-0.8b"] if m in S}, axis=1).dropna()
            r = df.rank().corr()[arm]
            row = {"arm": arm, "n": len(df), "mean|sig|": round(S[arm].abs().mean(), 3),
                   "mean sig": round(S[arm].mean(), 3)}
            for rd in rr:
                row["ρ " + rd.replace("qwen3.5-0.8b", "q")] = f"{r[rd]:+.2f}{star(arm, rd)}"
            for sfx, lab in (("", "lead letters"), ("-cloze", "lead cloze")):
                own, oth = READERS[own_key] + sfx, READERS[oth_key] + sfx
                if own in df and oth in df:
                    row[lab] = fmt_ci(*lead(df[[arm, own, oth]], arm, own, oth, boot, rng)) + star(arm, own, oth)
            if own_key == "chat" and "vega-u-0.8b" in df:
                row["ρ vega"] = f"{r['vega-u-0.8b']:+.2f}{star(arm, 'vega-u-0.8b')}"
                row["vega − letters"] = fmt_ci(*lead(df[[arm, "vega-u-0.8b", READERS["chat"]]], arm,
                                                     "vega-u-0.8b", READERS["chat"], boot, rng)) \
                    + star(arm, "vega-u-0.8b", READERS["chat"])
            rows.append(row)
        print(pd.DataFrame(rows).set_index("arm").to_string())

        for parent in sorted({s.rsplit("-step", 1)[0] for s in snaps}):
            own = READERS["base" if parent.startswith("base-") else "chat"]
            pts = sorted(((int(s.rsplit("-step", 1)[1]), s) for s in snaps if s.startswith(parent + "-step")))
            pts.append((3144, parent))
            line = []
            for step, m in pts:
                if m not in S:
                    continue
                cells = []
                for rd in (own, own + "-cloze"):
                    if rd in S:
                        a, b = S[m].align(S[rd], join="inner")
                        cells.append(f"{spearmanr(a, b).statistic:+.2f}{star(m, rd)}")
                line.append(f"{step}: ρ {'/'.join(cells)} sig {S[m].mean():+.3f}")
            if line:
                print(f"trajectory {parent} (ρ letters/cloze, mean signal): " + " | ".join(line))


if __name__ == "__main__":
    app()
