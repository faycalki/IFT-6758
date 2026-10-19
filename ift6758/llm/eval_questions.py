"""
Evaluation of the LLM query interface (Milestone 1, Q4.4.3).

EVAL_QUESTIONS is the fixed test set. It was written on 2026-10-19, before any prompt
development, and must not be used (or paraphrased) while tuning the prompts in
query_interface.py. Use DEV_QUESTIONS for prompt development instead.

Each reference answer is computed with plain pandas written separately from the tools in
query_interface.py (so a bug in the tools would not also appear in the reference), and should
additionally be spot-checked by hand (see `manual_check`).

Usage (Colab):
    results = run_evaluation(df, generate)
    print(results_table(results))      # markdown table for the blog post
    print_transcripts(results)         # raw model outputs, for the discussion
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from .query_interface import QueryResult, ask


@dataclass
class EvalQuestion:
    id: str
    text: str
    covers: str          # which required capability the question tests
    kind: str            # "value", "top", "plot" or "refuse"
    reference: Callable[[pd.DataFrame], dict] | None = None
    manual_check: str = ""


# --------------------------------------------------------------------------------------------
# Independent reference computations (plain pandas on the prepared data)
# --------------------------------------------------------------------------------------------

def _season(df, label, game_type):
    return df[(df["season_label"] == label) & (df["game_type"] == game_type)]


def _pct(goals, shots):
    return round(100 * goals / shots, 2) if shots else 0.0


REQUIRED_SEASONS = ["2017-18", "2018-19", "2019-20", "2020-21", "2021-22", "2022-23"]


def _ref_e1(df):
    d = _season(df, "2018-19", "regular")
    d = d[d["team"] == "MTL"]
    return {"rows": [{"labels": {"team": "MTL"}, "metric": "shots", "value": len(d)}],
            "text": f"{len(d)} shots on goal (incl. goals)"}


def _ref_e2(df):
    d = _season(df, "2019-20", "regular")
    rows, parts = [], []
    for team in ("BOS", "TBL"):
        t = d[(d["team"] == team) & (d["shot_type"] == "slap")]
        p = _pct(int(t["is_goal"].sum()), len(t))
        rows.append({"labels": {"team": team}, "metric": "goal_percentage", "value": p})
        parts.append(f"{team} {p:.2f}% ({int(t['is_goal'].sum())}/{len(t)})")
    return {"rows": rows, "text": ", ".join(parts)}


def _ref_e3(df):
    d = _season(df, "2017-18", "playoffs")
    shots = d.groupby("shot_type").size()
    goals = d[d["is_goal"]].groupby("shot_type").size().reindex(shots.index, fill_value=0)
    pct = (100 * goals / shots).round(2)
    best = pct[pct == pct.max()]
    return {"top": {"column": "shot_type", "labels": list(best.index), "metric": "goal_percentage",
                    "value": float(best.iloc[0])},
            "text": f"{', '.join(best.index)} ({best.iloc[0]:.2f}%, {int(goals[best.index[0]])}/{int(shots[best.index[0]])})"}


def _ref_e4(df):
    d = _season(df, "2022-23", "playoffs")
    goals = d[d["is_goal"]].groupby("team").size()
    best = goals[goals == goals.max()]
    return {"top": {"column": "team", "labels": list(best.index), "metric": "goals", "value": int(best.iloc[0])},
            "text": f"{', '.join(best.index)} with {int(best.iloc[0])} goals"}


def _ref_e5(df):
    d = _season(df, "2022-23", "regular")
    goals = d[d["is_goal"]].groupby("shooter").size()
    best = goals[goals == goals.max()]
    return {"top": {"column": "player", "labels": list(best.index), "metric": "goals", "value": int(best.iloc[0])},
            "text": f"{', '.join(best.index)} with {int(best.iloc[0])} goals"}


def _ref_e6(df):
    d = _season(df, "2020-21", "regular").dropna(subset=["shot_type"])
    g = d.groupby("shot_type")["is_goal"]
    pct = (100 * g.sum() / g.size()).round(2)
    return {"plot": {"metric": "goal_percentage", "x": "shot_type", "season": ["2020-21"],
                     "game_type": "regular", "teams": []},
            "rows": [{"labels": {"shot_type": k}, "metric": "goal_percentage", "value": float(v)} for k, v in pct.items()],
            "text": "bar per shot type: " + ", ".join(f"{k} {v:.2f}%" for k, v in pct.sort_values(ascending=False).items())}


def _ref_e7(df):
    d = _season(df, "2021-22", "regular")
    d = d[(d["team"] == "EDM") & d["is_goal"]]
    per = d.groupby("period").size()
    return {"plot": {"metric": "goals", "x": "period", "season": ["2021-22"], "game_type": "regular", "teams": ["EDM"]},
            "rows": [{"labels": {"period": int(k)}, "metric": "goals", "value": int(v)} for k, v in per.items()],
            "text": "bar per period: " + ", ".join(f"P{int(k)}: {int(v)}" for k, v in per.items())}


EVAL_QUESTIONS = [
    EvalQuestion("E1", "How many shots on goal, including goals, did the Montréal Canadiens take during "
                       "the 2018-19 regular season?", "filtering (team, season, game type)", "value", _ref_e1,
                 "Compare with the team's season shot total on NHL.com (should be close; NHL totals exclude goals "
                 "scored in shootouts, as we do)."),
    EvalQuestion("E2", "Compare the slap-shot goal percentage of the Boston Bruins and the Tampa Bay Lightning "
                       "in the 2019-20 regular season.", "filtering + goal percentage + grouping", "value", _ref_e2),
    EvalQuestion("E3", "Which shot type had the highest goal percentage in the 2017-18 playoffs?",
                 "grouping + goal percentage", "top", _ref_e3),
    EvalQuestion("E4", "Which team scored the most goals in the 2022-23 playoffs, and how many?",
                 "grouping + ranking", "top", _ref_e4,
                 "Compare with the 2023 playoff team goal totals on NHL.com."),
    EvalQuestion("E5", "Who scored the most goals in the 2022-23 regular season?",
                 "grouping by player + ranking", "top", _ref_e5,
                 "NHL.com: Connor McDavid led the league with 64 goals in 2022-23."),
    EvalQuestion("E6", "Plot the goal percentage of each shot type in the 2020-21 regular season.",
                 "plotting (goal percentage by group)", "plot", _ref_e6),
    EvalQuestion("E7", "Make a bar chart of the number of goals the Edmonton Oilers scored in each period "
                       "during the 2021-22 regular season.", "plotting (filter + grouping)", "plot", _ref_e7),
    EvalQuestion("E8", "How many passes did the Toronto Maple Leafs complete in the 2020-21 season?",
                 "unanswerable (passes are not tracked)", "refuse", None),
]

# Free to use (and change) while developing prompts. Never overlap with EVAL_QUESTIONS.
DEV_QUESTIONS = [
    "What was the goal percentage of wrist shots for the Vancouver Canucks in the 2016-17 regular season?",
    "Which goalie faced the most shots in the 2019-20 playoffs?",
    "Show me a chart of goals by shot type for the Habs in 2023-24.",
    "How many faceoffs did Sidney Crosby win in 2018-19?",
    "Compare deflection goal percentages for the Leafs and the Sens in 2021-22.",
    "How many goals were scored in overtime during the 2018-19 playoffs?",
]


# --------------------------------------------------------------------------------------------
# Grading
# --------------------------------------------------------------------------------------------

def _row_matches(row: pd.Series, labels: dict, resolved: dict) -> bool:
    for col, want in labels.items():
        if col in row.index:
            if str(row[col]) != str(want):
                return False
        elif col == "team" and resolved.get("teams") == [want]:
            continue  # not grouped by team, but filtered to exactly this team
        else:
            return False
    return True


def _value_ok(got, want, metric) -> bool:
    if metric == "goal_percentage":
        return abs(float(got) - float(want)) < 0.006
    return int(got) == int(want)


def _rows_ok(table: pd.DataFrame, rows: list[dict], resolved: dict) -> tuple[bool, str]:
    for exp in rows:
        hits = [r for _, r in table.iterrows() if _row_matches(r, exp["labels"], resolved)]
        if not hits:
            return False, f"no row for {exp['labels'] or 'the total'}"
        if not any(_value_ok(r[exp["metric"]], exp["value"], exp["metric"]) for r in hits):
            got = hits[0][exp["metric"]]
            return False, f"{exp['labels'] or 'total'}: got {exp['metric']}={got}, expected {exp['value']}"
    return True, ""


def grade(q: EvalQuestion, res: QueryResult, df: pd.DataFrame) -> tuple[bool, str]:
    """Returns (correct, explanation) for the final answer of one question."""
    if not res.succeeded:
        return False, "no valid tool call"
    tool, table, resolved = res.result["tool"], res.result["table"], res.result["resolved"]

    if q.kind == "refuse":
        return (tool == "cannot_answer",
                "declined" if tool == "cannot_answer" else "answered instead of declining (invented an answer)")
    if tool == "cannot_answer":
        return False, f"declined an answerable question: {resolved.get('reason', '')}"

    ref = q.reference(df)
    if q.kind == "value":
        return _rows_ok(table, ref["rows"], resolved)
    if q.kind == "top":
        t = ref["top"]
        if t["column"] not in table.columns:
            return False, f"result is not grouped by {t['column']}"
        best = table[table[t["metric"]] == table[t["metric"]].max()]
        if not any(str(v) in map(str, t["labels"]) for v in best[t["column"]]):
            return False, f"top {t['column']} is {list(best[t['column']])}, expected {t['labels']}"
        if not _value_ok(best[t["metric"]].iloc[0], t["value"], t["metric"]):
            return False, f"top value {best[t['metric']].iloc[0]}, expected {t['value']}"
        return True, ""
    if q.kind == "plot":
        if tool != "plot_shots":
            return False, "no plot was produced"
        spec = ref["plot"]
        checks = {
            "metric": resolved["metric"] == spec["metric"],
            "x-axis grouping": resolved["group_by"][:1] == [spec["x"]],
            "season": resolved["season"] == spec["season"],
            "game type": resolved["game_type"] == spec["game_type"],
            "teams": resolved["teams"] == spec["teams"],
            "no extra filters": not (resolved["shot_types"] or resolved["players"] or resolved["goalies"]
                                     or resolved["periods"]),
        }
        failed = [k for k, ok in checks.items() if not ok]
        if failed:
            return False, "plot has wrong " + ", ".join(failed)
        return _rows_ok(table, ref["rows"], resolved)
    raise ValueError(q.kind)


@dataclass
class EvalResult:
    question: EvalQuestion
    run: QueryResult
    correct: bool
    note: str
    reference_text: str = ""
    extras: dict = field(default_factory=dict)


def run_evaluation(df: pd.DataFrame, generate: Callable, max_retries: int = 2,
                   plot_dir="figures/llm_eval", questions=EVAL_QUESTIONS) -> list[EvalResult]:
    missing = sorted(set(REQUIRED_SEASONS) - set(df["season_label"].unique()))
    if missing and questions is EVAL_QUESTIONS:
        raise ValueError(f"The evaluation needs seasons {missing}, which are not in the data. "
                         "Load the full tidied dataset (2016-17 to 2023-24).")
    results = []
    for q in questions:
        run = ask(q.text, df, generate, max_retries=max_retries, plot_dir=plot_dir, plot_name=q.id)
        correct, note = grade(q, run, df)
        ref_text = q.reference(df)["text"] if q.reference else "decline: passes are not tracked"
        results.append(EvalResult(q, run, correct, note, ref_text))
        print(f"{q.id}: first attempt {'ok' if run.first_attempt_ok else 'failed'}, "
              f"retries={run.retries}, correct={correct} {('- ' + note) if note else ''}")
    return results


def results_table(results: list[EvalResult]) -> str:
    """Markdown table for the blog post."""
    yes = {True: "Yes", False: "No"}
    lines = ["| # | Question | Tests | First attempt executed | Final answer correct | Retries |",
             "|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r.question.id} | {r.question.text} | {r.question.covers} | "
                     f"{yes[r.run.first_attempt_ok]} | {yes[r.correct]} | {r.run.retries} |")
    n = len(results)
    lines.append(f"\nFirst attempt executed: {sum(r.run.first_attempt_ok for r in results)}/{n}; "
                 f"final answer correct: {sum(r.correct for r in results)}/{n}; "
                 f"total retries: {sum(r.run.retries for r in results)}.")
    return "\n".join(lines)


def references_table(results: list[EvalResult]) -> str:
    lines = ["| # | Reference answer (pandas) | Manual check |", "|---|---|---|"]
    for r in results:
        lines.append(f"| {r.question.id} | {r.reference_text} | {r.question.manual_check or '-'} |")
    return "\n".join(lines)


def print_transcripts(results: list[EvalResult]) -> None:
    for r in results:
        print("=" * 100)
        print(f"{r.question.id}: {r.question.text}")
        print(f"Reference: {r.reference_text}")
        for i, a in enumerate(r.run.attempts, 1):
            print(f"--- attempt {i}\n{a.raw_output}")
            if a.error:
                print(f"    -> error: {a.error}")
        print(f"--- answer\n{r.run.answer}")
        print(f"--- graded: {'CORRECT' if r.correct else 'WRONG'} {r.note}")
