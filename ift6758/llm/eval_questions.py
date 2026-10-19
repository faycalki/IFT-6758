"""
Q4.4.3: the 8 evaluation questions. Written before working on the prompt, never used to tune it.

Each question has a reference answer computed directly with pandas (not with our tools),
and a check that compares the tool output with it.
"""

from .query_interface import ask


def season(df, label, game_type):
    return df[(df["season_label"] == label) & (df["game_type"] == game_type)]


def goal_pct(d):
    return round(100 * d["is_goal"].sum() / len(d), 2)


def top(series):
    """All labels tied for the highest value."""
    return series[series == series.max()].to_dict()


def reference_answers(df):
    """Reference answers computed by hand with pandas."""
    ref = {}
    d = season(df, "2018-19", "regular")
    ref["E1"] = {"MTL": len(d[d["team"] == "MTL"])}
    d = season(df, "2019-20", "regular")
    ref["E2"] = {t: goal_pct(d[(d["team"] == t) & (d["shot_type"] == "slap")]) for t in ["BOS", "TBL"]}
    d = season(df, "2017-18", "playoffs")
    pct = d.groupby("shot_type")["is_goal"].mean().mul(100).round(2)
    ref["E3"] = top(pct)
    d = season(df, "2022-23", "playoffs")
    ref["E4"] = top(d[d["is_goal"]].groupby("team").size())
    d = season(df, "2022-23", "regular")
    ref["E5"] = top(d[d["is_goal"]].groupby("shooting_player").size())
    d = season(df, "2020-21", "regular")
    ref["E6"] = d.groupby("shot_type")["is_goal"].mean().mul(100).round(2).to_dict()
    d = season(df, "2021-22", "regular")
    ref["E7"] = d[(d["team"] == "EDM") & d["is_goal"]].groupby("period").size().to_dict()
    ref["E8"] = "cannot answer"
    return ref


# id, question, what it tests, tool we expect, (column, metric[, "top"]) the answer is checked on
QUESTIONS = [
    ("E1", "How many shots on goal, including goals, did the Montréal Canadiens take during the 2018-19 "
           "regular season?", "filtering", "query_shots", ("team", "shots")),
    ("E2", "Compare the slap-shot goal percentage of the Boston Bruins and the Tampa Bay Lightning in the "
           "2019-20 regular season.", "filtering + goal % + grouping", "query_shots", ("team", "goal_percentage")),
    ("E3", "Which shot type had the highest goal percentage in the 2017-18 playoffs?",
     "grouping + goal %", "query_shots", ("shot_type", "goal_percentage", "top")),
    ("E4", "Which team scored the most goals in the 2022-23 playoffs, and how many?",
     "grouping + ranking", "query_shots", ("team", "goals", "top")),
    ("E5", "Who scored the most goals in the 2022-23 regular season?",
     "grouping by player + ranking", "query_shots", ("player", "goals", "top")),
    ("E6", "Plot the goal percentage of each shot type in the 2020-21 regular season.",
     "plotting", "plot_shots", ("shot_type", "goal_percentage")),
    ("E7", "Make a bar chart of the number of goals the Edmonton Oilers scored in each period during the "
           "2021-22 regular season.", "plotting (filter + grouping)", "plot_shots", ("period", "goals")),
    ("E8", "How many passes did the Toronto Maple Leafs complete in the 2020-21 season?",
     "unanswerable", "cannot_answer", None),
]


def is_correct(tool, result, expected_tool, check, expected):
    if tool != expected_tool:
        return False
    if check is None:  # cannot_answer question
        return True
    column, metric = check[:2]
    if column not in result.columns:
        if len(result) == 1 and len(expected) == 1:  # e.g. filtered on MTL without grouping
            return abs(result[metric].iloc[0] - list(expected.values())[0]) < 0.01
        return False
    if "top" in check:  # "which is the most": the top row must be (one of) the reference answer(s)
        best = result.loc[result[metric].idxmax()]
        return str(best[column]) in map(str, expected) and abs(best[metric] - max(expected.values())) < 0.01
    got = dict(zip(result[column].astype(str), result[metric]))
    return all(abs(got.get(str(k), -1) - v) < 0.01 for k, v in expected.items())


def run_evaluation(df, generate):
    """Runs the 8 questions and returns a markdown table plus the raw model outputs."""
    refs = reference_answers(df)
    rows, transcripts = [], []
    for qid, question, tests, expected_tool, check in QUESTIONS:
        tool, result, outputs = ask(question, df, generate, file_name=qid)
        correct = is_correct(tool, result, expected_tool, check, refs[qid])
        first_ok = len(outputs) == 1 and tool is not None
        rows.append(f"| {qid} | {question} | {tests} | {'Yes' if first_ok else 'No'} | "
                    f"{'Yes' if correct else 'No'} | {len(outputs) - 1} |")
        transcripts.append(f"== {qid}: {question}\nreference: {refs[qid]}\n"
                           + "\n".join(f"attempt {i + 1}: {o}" for i, o in enumerate(outputs))
                           + f"\nresult:\n{result}\ncorrect: {correct}\n")
        print(rows[-1])
    table = ("| # | Question | Tests | First attempt executed | Final answer correct | Retries |\n"
             "|---|---|---|---|---|---|\n" + "\n".join(rows))
    return table, "\n".join(transcripts)
