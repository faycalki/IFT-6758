"""
Plain-English questions over the tidied NHL shot data (Milestone 1, Q4.4, IFT6758 only).

Design: validated function calls, not generated code
-----------------------------------------------------
The LLM (Qwen3-4B-Instruct-2507) never writes or runs Python. It receives the question plus
three tool definitions and answers by emitting ONE tool call as JSON:

    query_shots    -> counts of shots / goals and goal percentage, with filters and grouping
    plot_shots     -> the same query, drawn as a bar or line chart (PNG saved to disk)
    cannot_answer  -> the question needs data that is not in the dataset

We then validate every argument against the data (season format and availability, team names
and nicknames, shot types, player names, ...), run our own pandas code, and return the table.
If the call cannot be parsed or validated, the error message is sent back to the model as a
tool response and it gets another attempt (up to `max_retries`). Because nothing the model
writes is executed, no sandbox is needed, and a wrong answer can only come from wrong (but
valid) arguments, which the evaluation in `eval_questions.py` checks against reference answers.

Conventions (also explained to the model in the system prompt):
    * "shots" means shots on goal, goals included (missed and blocked shots are not in the data).
    * goal percentage = 100 * goals / shots.
    * Shootout attempts are excluded everywhere: they are not shots taken during play.

Typical use (on Colab, with the model loaded by `ift6758.llm.load_model`):

    df = prepare_data(load_tidy_data("tidy_games.csv"))
    generate = make_qwen_generate(model, tokenizer)
    result = ask("Compare wrist-shot goal percentages for Montréal and Toronto in 2020-21",
                 df, generate)
    print(result.answer)
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")  # plots are saved to files; works without a display
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# ---------------------------------------------------------------------------------------------
# Static reference data
# ---------------------------------------------------------------------------------------------

# NHL API team ids (``details.eventOwnerTeamId``) -> (abbreviation, place name, nickname).
# Checked against the homeTeam/awayTeam blocks of the raw 2018-19 play-by-play files.
TEAMS = {
    1: ("NJD", "New Jersey", "Devils"),
    2: ("NYI", "New York", "Islanders"),
    3: ("NYR", "New York", "Rangers"),
    4: ("PHI", "Philadelphia", "Flyers"),
    5: ("PIT", "Pittsburgh", "Penguins"),
    6: ("BOS", "Boston", "Bruins"),
    7: ("BUF", "Buffalo", "Sabres"),
    8: ("MTL", "Montréal", "Canadiens"),
    9: ("OTT", "Ottawa", "Senators"),
    10: ("TOR", "Toronto", "Maple Leafs"),
    12: ("CAR", "Carolina", "Hurricanes"),
    13: ("FLA", "Florida", "Panthers"),
    14: ("TBL", "Tampa Bay", "Lightning"),
    15: ("WSH", "Washington", "Capitals"),
    16: ("CHI", "Chicago", "Blackhawks"),
    17: ("DET", "Detroit", "Red Wings"),
    18: ("NSH", "Nashville", "Predators"),
    19: ("STL", "St. Louis", "Blues"),
    20: ("CGY", "Calgary", "Flames"),
    21: ("COL", "Colorado", "Avalanche"),
    22: ("EDM", "Edmonton", "Oilers"),
    23: ("VAN", "Vancouver", "Canucks"),
    24: ("ANA", "Anaheim", "Ducks"),
    25: ("DAL", "Dallas", "Stars"),
    26: ("LAK", "Los Angeles", "Kings"),
    28: ("SJS", "San Jose", "Sharks"),
    29: ("CBJ", "Columbus", "Blue Jackets"),
    30: ("MIN", "Minnesota", "Wild"),
    52: ("WPG", "Winnipeg", "Jets"),
    53: ("ARI", "Arizona", "Coyotes"),
    54: ("VGK", "Vegas", "Golden Knights"),
    55: ("SEA", "Seattle", "Kraken"),
}
ABBREV_TO_ID = {abbrev: team_id for team_id, (abbrev, _, _) in TEAMS.items()}

# Common nicknames, French names and short forms that fans use.
EXTRA_TEAM_ALIASES = {
    "habs": "MTL", "les canadiens": "MTL", "canadiens de montreal": "MTL", "montreal canadiens": "MTL",
    "leafs": "TOR", "buds": "TOR",
    "bolts": "TBL", "tampa": "TBL",
    "sens": "OTT", "pens": "PIT", "caps": "WSH", "hawks": "CHI", "wings": "DET",
    "nucks": "VAN", "avs": "COL", "preds": "NSH", "jackets": "CBJ", "cbj": "CBJ",
    "yotes": "ARI", "knights": "VGK", "las vegas": "VGK", "golden knights": "VGK",
    "canes": "CAR", "isles": "NYI", "nyi": "NYI", "nyr": "NYR", "blueshirts": "NYR",
    "la": "LAK", "la kings": "LAK", "l.a.": "LAK", "sj": "SJS", "jersey": "NJD",
    "winnipeg jets": "WPG", "flyers": "PHI", "kraken": "SEA",
}
AMBIGUOUS_TEAM_ALIASES = {"new york": ["NYI", "NYR"]}

SHOT_TYPE_ALIASES = {
    "wrister": "wrist", "wrist shot": "wrist", "wristshot": "wrist",
    "slapshot": "slap", "slap shot": "slap", "slapper": "slap", "one-timer": "slap",
    "snapshot": "snap", "snap shot": "snap",
    "backhander": "backhand", "backhand shot": "backhand",
    "tip": "tip-in", "tipin": "tip-in", "tip in": "tip-in", "tipped": "tip-in",
    "deflection": "deflected", "deflect": "deflected", "deflections": "deflected",
    "wraparound": "wrap-around", "wrap around": "wrap-around", "wrap": "wrap-around",
}

METRICS = ["shots", "goals", "goal_percentage"]
GROUP_COLUMNS = {  # name the model uses -> column in the prepared DataFrame
    "team": "team",
    "shot_type": "shot_type",
    "player": "shooter",
    "goalie": "goalie",
    "period": "period",
    "season": "season_label",
    "game_type": "game_type",
}


# ---------------------------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------------------------

def load_tidy_data(path) -> pd.DataFrame:
    """Reads the tidied shots/goals table from a .csv, .csv.gz or .parquet file."""
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, low_memory=False)


def _first_present(df: pd.DataFrame, *names: str):
    for name in names:
        if name in df.columns:
            return name
    return None


def _team_abbrev(value):
    """Team id (int or numeric string) or name/abbreviation -> abbreviation, else None."""
    if pd.isna(value):
        return None
    try:
        return TEAMS[int(float(value))][0]
    except (ValueError, KeyError):
        pass
    try:
        return resolve_team(str(value))
    except ToolError:
        return None


def prepare_data(raw: pd.DataFrame) -> pd.DataFrame:
    """
    Normalises the tidied data into the columns the tools use. Works with the output of
    ``ift6758.data_collection.data_processing.tidy_games()`` and with similar CSVs (it accepts
    ``season`` or ``season_id``, a team id or team abbreviation in ``team``, etc.).

    Returns one row per shot on goal or goal with: season (int, e.g. 20202021), season_label
    ("2020-21"), game_type ("regular"/"playoffs"), game_id, period, team (abbreviation),
    shot_type, is_goal (bool), shooter, goalie. Preseason/all-star games and shootout
    attempts are removed.
    """
    df = raw.copy()
    out = pd.DataFrame(index=df.index)

    season_col = _first_present(df, "season", "season_id")
    game_col = _first_present(df, "game_id", "gameId", "game")
    if season_col is None:
        raise ValueError("The data needs a 'season' or 'season_id' column.")
    out["season"] = pd.to_numeric(df[season_col], errors="coerce").astype("Int64")
    out["game_id"] = df[game_col] if game_col else pd.NA

    # Game type: 2 = regular season, 3 = playoffs (column, or digits 5-6 of the game id).
    gt_col = _first_present(df, "game_type", "gameType")
    if gt_col is not None:
        gt = df[gt_col].astype(str).str.strip().str.lower()
    elif game_col is not None:
        gt = df[game_col].astype(str).str[4:6]
    else:
        raise ValueError("Need a 'game_type' or 'game_id' column to tell regular season from playoffs.")
    gt = gt.replace({"2": "regular", "02": "regular", "2.0": "regular", "r": "regular",
                     "regular season": "regular", "3": "playoffs", "03": "playoffs", "3.0": "playoffs",
                     "p": "playoffs", "playoff": "playoffs"})
    out["game_type"] = gt

    period_col = _first_present(df, "period", "period_number")
    out["period"] = pd.to_numeric(df[period_col], errors="coerce").astype("Int64") if period_col else pd.NA

    team_col = _first_present(df, "team_id", "team", "event_owner_team_id")
    if team_col is None:
        raise ValueError("Need a 'team' or 'team_id' column (the shooting team).")
    if team_col == "team_id" and "team" in df.columns and df["team"].dtype == object:
        team_col = "team"  # prefer an existing abbreviation/name column
    out["team"] = df[team_col].map(_team_abbrev)

    shot_col = _first_present(df, "shot_type", "shotType")
    out["shot_type"] = df[shot_col].astype("string").str.strip().str.lower() if shot_col else pd.NA

    if "is_goal" in df.columns:
        goal = df["is_goal"]
        if goal.dtype == object or str(goal.dtype) in ("string", "str"):
            goal = goal.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "goal"])
        out["is_goal"] = goal.fillna(False).astype(bool)
    elif "event_type" in df.columns:
        out["is_goal"] = df["event_type"].astype(str).str.lower().eq("goal")
    else:
        raise ValueError("Need an 'is_goal' or 'event_type' column.")

    shooter_col = _first_present(df, "shooting_player", "shooter", "shooter_name", "player")
    goalie_col = _first_present(df, "goalie", "goalie_name", "goalie_in_net")
    out["shooter"] = df[shooter_col].astype("string") if shooter_col else pd.NA
    out["goalie"] = df[goalie_col].astype("string") if goalie_col else pd.NA

    # Drop shootout attempts and games that are neither regular season nor playoffs.
    ptype_col = _first_present(df, "period_type", "periodType")
    if ptype_col is not None:
        shootout = df[ptype_col].astype(str).str.upper().eq("SO")
    else:  # regular-season shootouts are recorded as period 5
        shootout = out["game_type"].eq("regular") & (out["period"].fillna(0) >= 5)
    out = out[~shootout & out["game_type"].isin(["regular", "playoffs"])]

    out = out.dropna(subset=["season"])
    s = out["season"].astype(int).astype(str)
    out["season_label"] = s.str[:4] + "-" + s.str[6:8]
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# Argument validation
# ---------------------------------------------------------------------------------------------

class ToolError(Exception):
    """A tool call that cannot be run as given. The message is shown to the LLM."""


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-z0-9.\- ]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def _team_alias_table() -> dict:
    table = {}
    for abbrev, place, nickname in TEAMS.values():
        for alias in (abbrev, nickname, f"{place} {nickname}", place):
            table[_norm(alias)] = abbrev
        table[_norm(nickname).replace(" ", "")] = abbrev
    table[_norm("St Louis")] = "STL"
    table[_norm("St Louis Blues")] = "STL"
    for alias, abbrev in EXTRA_TEAM_ALIASES.items():
        table[_norm(alias)] = abbrev
    for alias in AMBIGUOUS_TEAM_ALIASES:
        table.pop(_norm(alias), None)
    return table


_TEAM_ALIASES = _team_alias_table()


def resolve_team(name: str) -> str:
    key = _norm(name)
    if key in _TEAM_ALIASES:
        return _TEAM_ALIASES[key]
    if key in AMBIGUOUS_TEAM_ALIASES:
        options = AMBIGUOUS_TEAM_ALIASES[key]
        raise ToolError(f"'{name}' is ambiguous: use one of {options}.")
    # e.g. "the Toronto Maple Leafs", "Montreal's Canadiens"
    for alias, abbrev in sorted(_TEAM_ALIASES.items(), key=lambda kv: -len(kv[0])):
        if len(alias) > 3 and re.search(rf"\b{re.escape(alias)}\b", key):
            return abbrev
    raise ToolError(f"Unknown team '{name}'. Use a team abbreviation such as "
                    f"{', '.join(sorted(ABBREV_TO_ID)[:6])}, ... or a full team name.")


def resolve_season(value, available: list[str]) -> str:
    """'2020-21', '2020-2021', '20202021' or 20202021 -> '2020-21' (must be in the data)."""
    text = str(value).strip().replace("–", "-").replace("/", "-")
    m = re.fullmatch(r"(\d{4})(\d{4})", text) or re.fullmatch(r"(\d{4})-(\d{2}|\d{4})", text)
    if not m:
        raise ToolError(f"Season '{value}' is not in the form YYYY-YY (for example 2020-21). "
                        f"Available seasons: {', '.join(available)}.")
    start, end = int(m.group(1)), int(m.group(2)[-2:])
    if end != (start + 1) % 100:
        raise ToolError(f"Season '{value}' is not valid: a season spans two consecutive years, "
                        f"e.g. {start}-{(start + 1) % 100:02d}.")
    label = f"{start}-{end:02d}"
    if label not in available:
        raise ToolError(f"Season {label} is not in the dataset. Available seasons: {', '.join(available)}.")
    return label


def resolve_shot_type(value: str, available: list[str]) -> str:
    key = str(value).strip().lower()
    key = SHOT_TYPE_ALIASES.get(key, key)
    if key not in available:
        raise ToolError(f"Unknown shot type '{value}'. Available shot types: {', '.join(available)}.")
    return key


def resolve_player(name: str, names: pd.Series, role: str) -> str:
    """Matches a full or last name (accents and case ignored) to exactly one player."""
    unique = pd.Series(names.dropna().unique())
    normed = unique.map(_norm)
    key = _norm(name)
    exact = unique[normed == key]
    if len(exact) == 1:
        return exact.iloc[0]
    partial = unique[normed.str.contains(rf"\b{re.escape(key)}\b", regex=True)]
    if len(partial) == 1:
        return partial.iloc[0]
    if len(partial) > 1:
        raise ToolError(f"'{name}' matches several {role}s: {', '.join(sorted(partial)[:8])}. Use a full name.")
    raise ToolError(f"No {role} named '{name}' in the selected data.")


def _as_list(value) -> list:
    if value is None or value == "" or value == []:
        return []
    return value if isinstance(value, list) else [value]


# ---------------------------------------------------------------------------------------------
# The tools (our own, verified pandas code)
# ---------------------------------------------------------------------------------------------

def _filter(df: pd.DataFrame, args: dict) -> tuple[pd.DataFrame, dict]:
    """Applies the validated filters. Returns the filtered data and the resolved filters."""
    seasons_available = sorted(df["season_label"].unique())
    resolved = {}

    seasons = _as_list(args.get("season"))
    if any(str(s).strip().lower() == "all" for s in seasons):
        seasons = []
    seasons = [resolve_season(s, seasons_available) for s in seasons]
    if seasons:
        df = df[df["season_label"].isin(seasons)]
    resolved["season"] = seasons or "all"

    game_type = str(args.get("game_type") or "all").strip().lower()
    game_type = {"regular season": "regular", "playoff": "playoffs", "postseason": "playoffs",
                 "both": "all"}.get(game_type, game_type)
    if game_type not in ("regular", "playoffs", "all"):
        raise ToolError("game_type must be 'regular', 'playoffs' or 'all'.")
    if game_type != "all":
        df = df[df["game_type"] == game_type]
    resolved["game_type"] = game_type

    teams = [resolve_team(t) for t in _as_list(args.get("teams"))]
    if teams:
        df = df[df["team"].isin(teams)]
    resolved["teams"] = teams

    shot_types_available = sorted(df["shot_type"].dropna().unique())
    shot_types = [resolve_shot_type(s, shot_types_available) for s in _as_list(args.get("shot_types"))]
    if shot_types:
        df = df[df["shot_type"].isin(shot_types)]
    resolved["shot_types"] = shot_types

    players = [resolve_player(p, df["shooter"], "player") for p in _as_list(args.get("players"))]
    if players:
        df = df[df["shooter"].isin(players)]
    resolved["players"] = players

    goalies = [resolve_player(g, df["goalie"], "goalie") for g in _as_list(args.get("goalies"))]
    if goalies:
        df = df[df["goalie"].isin(goalies)]
    resolved["goalies"] = goalies

    periods = []
    for p in _as_list(args.get("periods")):
        if str(p).strip().lower() in ("ot", "overtime"):
            p = 4
        try:
            periods.append(int(p))
        except (TypeError, ValueError):
            raise ToolError(f"Period '{p}' must be a number (1, 2, 3; 4 or more is overtime).")
    if periods:
        df = df[df["period"].isin(periods)]
    resolved["periods"] = periods

    if df.empty:
        raise ToolError(f"No shots match these filters: {json.dumps(resolved, ensure_ascii=False)}. "
                        "Check the season, game type, team and other filters.")
    return df, resolved


def query_shots(df: pd.DataFrame, metric: str = "goals", group_by=None, sort: str = "desc",
                top_n=None, **filters) -> tuple[pd.DataFrame, dict]:
    """
    Counts shots on goal (goals included) and goals, and computes goal percentage, for the
    filtered data, optionally grouped. Returns (table, resolved_arguments).
    The table always has the columns shots, goals and goal_percentage.
    """
    if metric not in METRICS:
        raise ToolError(f"metric must be one of {METRICS}.")
    group_by = _as_list(group_by)
    unknown = [g for g in group_by if g not in GROUP_COLUMNS]
    if unknown:
        raise ToolError(f"Cannot group by {unknown}. Allowed: {list(GROUP_COLUMNS)}.")
    if len(group_by) > 2:
        raise ToolError("Group by at most two columns.")

    data, resolved = _filter(df, filters)
    cols = [GROUP_COLUMNS[g] for g in group_by]
    if cols:
        table = (data.dropna(subset=cols).groupby(cols, observed=True)["is_goal"]
                 .agg(shots="size", goals="sum").reset_index())
        table = table.rename(columns={c: g for g, c in zip(group_by, cols)})
    else:
        table = pd.DataFrame({"shots": [len(data)], "goals": [int(data["is_goal"].sum())]})
    table["goals"] = table["goals"].astype(int)
    table["goal_percentage"] = (100 * table["goals"] / table["shots"]).round(2)

    if group_by:
        ascending = str(sort).lower() == "asc"
        if group_by == ["period"] or group_by == ["season"]:
            table = table.sort_values(group_by[0])  # natural order reads better
        else:
            table = table.sort_values([metric, "shots"], ascending=[ascending, False])
        if top_n not in (None, "", 0):
            try:
                table = table.head(int(top_n))
            except (TypeError, ValueError):
                raise ToolError("top_n must be a whole number.")
    resolved.update(metric=metric, group_by=group_by)
    return table.reset_index(drop=True), resolved


def plot_shots(df: pd.DataFrame, metric: str = "goals", group_by=None, chart: str = "bar",
               title: str | None = None, out_dir: str | Path = "figures/llm", file_name: str | None = None,
               **filters) -> tuple[pd.DataFrame, dict]:
    """Runs query_shots and draws the result. Returns (table, spec) where spec['path'] is the PNG."""
    group_by = _as_list(group_by)
    if not 1 <= len(group_by) <= 2:
        raise ToolError("A plot needs one group_by column for the x-axis (and optionally a second one for colour).")
    if chart not in ("bar", "line"):
        raise ToolError("chart must be 'bar' or 'line'.")
    table, resolved = query_shots(df, metric=metric, group_by=group_by, **filters)

    x = group_by[0]
    fig, ax = plt.subplots(figsize=(9, 5))
    if len(group_by) == 1:
        if chart == "bar":
            ax.bar(table[x].astype(str), table[metric], color="#4C72B0")
        else:
            ax.plot(table[x].astype(str), table[metric], marker="o")
    else:
        wide = table.pivot(index=x, columns=group_by[1], values=metric)
        wide.plot(kind=chart, ax=ax, **({"marker": "o"} if chart == "line" else {}))
        ax.legend(title=group_by[1])
    label = {"shots": "Shots on goal", "goals": "Goals", "goal_percentage": "Goal percentage (%)"}[metric]
    ax.set_ylabel(label)
    ax.set_xlabel(x.replace("_", " ").capitalize())
    seasons = resolved["season"] if resolved["season"] != "all" else ["all seasons"]
    context = [", ".join(seasons), {"regular": "regular season", "playoffs": "playoffs",
                                    "all": "regular season + playoffs"}[resolved["game_type"]]]
    if resolved["teams"]:
        context.append(", ".join(resolved["teams"]))
    if resolved["shot_types"]:
        context.append(", ".join(resolved["shot_types"]))
    ax.set_title(title or f"{label} by {x.replace('_', ' ')} ({'; '.join(context)})")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if file_name is None:
        file_name = re.sub(r"[^a-z0-9]+", "_", f"{metric}_by_{'_'.join(group_by)}_{'_'.join(seasons)}".lower())
    path = out_dir / f"{file_name}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    resolved.update(chart=chart, path=str(path))
    return table, resolved


# ---------------------------------------------------------------------------------------------
# Tool definitions given to the model (JSON Schema, OpenAI/Qwen function-calling format)
# ---------------------------------------------------------------------------------------------

_FILTER_PROPERTIES = {
    "season": {
        "type": "array", "items": {"type": "string"},
        "description": "Season(s) as YYYY-YY, e.g. ['2020-21']. Use ['all'] only if the question asks about every season.",
    },
    "game_type": {
        "type": "string", "enum": ["regular", "playoffs", "all"],
        "description": "'regular' (regular season), 'playoffs', or 'all' if the question does not say.",
    },
    "teams": {"type": "array", "items": {"type": "string"},
              "description": "Shooting team(s): abbreviation or full name, e.g. ['MTL', 'TOR']. Empty for all teams."},
    "shot_types": {"type": "array", "items": {"type": "string"},
                   "description": "Shot type(s) to keep, e.g. ['wrist']. Empty for all shot types."},
    "players": {"type": "array", "items": {"type": "string"},
                "description": "Shooter name(s) to keep. Empty for all players."},
    "goalies": {"type": "array", "items": {"type": "string"},
                "description": "Goalie name(s) facing the shot. Empty for all goalies."},
    "periods": {"type": "array", "items": {"type": "integer"},
                "description": "Period number(s) to keep (1, 2, 3; 4+ is overtime). Empty for all periods."},
}
_METRIC_PROPERTY = {"type": "string", "enum": METRICS,
                    "description": "'shots' (shots on goal, goals included), 'goals', or 'goal_percentage' (100*goals/shots)."}
_GROUP_PROPERTY = {"type": "array", "items": {"type": "string", "enum": list(GROUP_COLUMNS)},
                   "description": "Column(s) to group by (at most 2). 'player' is the shooter."}

TOOLS = [
    {"type": "function", "function": {
        "name": "query_shots",
        "description": "Count shots on goal and goals, and compute goal percentage, in the NHL shot data, "
                       "with optional filters and grouping. Use it for numbers, comparisons and rankings.",
        "parameters": {"type": "object", "properties": {
            "metric": _METRIC_PROPERTY,
            "group_by": _GROUP_PROPERTY,
            **_FILTER_PROPERTIES,
            "sort": {"type": "string", "enum": ["desc", "asc"], "description": "Order of the groups by metric."},
            "top_n": {"type": "integer", "description": "Keep only the first N groups after sorting (optional)."},
        }, "required": ["metric", "season", "game_type"]},
    }},
    {"type": "function", "function": {
        "name": "plot_shots",
        "description": "Draw a chart of shots, goals or goal percentage. Use it only when the question asks "
                       "for a plot, chart, graph or figure.",
        "parameters": {"type": "object", "properties": {
            "metric": _METRIC_PROPERTY,
            "group_by": {**_GROUP_PROPERTY, "description": "x-axis column first; optional second column for colour."},
            "chart": {"type": "string", "enum": ["bar", "line"]},
            **_FILTER_PROPERTIES,
            "sort": {"type": "string", "enum": ["desc", "asc"]},
            "top_n": {"type": "integer", "description": "Plot only the first N groups (optional)."},
            "title": {"type": "string"},
        }, "required": ["metric", "group_by", "season", "game_type"]},
    }},
    {"type": "function", "function": {
        "name": "cannot_answer",
        "description": "Use when the question needs information that is not in the dataset.",
        "parameters": {"type": "object", "properties": {
            "reason": {"type": "string", "description": "Which information is missing from the dataset."},
        }, "required": ["reason"]},
    }},
]


def build_system_prompt(df: pd.DataFrame) -> str:
    seasons = ", ".join(sorted(df["season_label"].unique()))
    shot_types = ", ".join(sorted(df["shot_type"].dropna().unique()))
    teams = "; ".join(f"{a} = {p} {n}" for a, p, n in sorted(TEAMS.values()))
    return f"""You answer questions about NHL play-by-play data by calling exactly one tool.
Never answer from memory and never invent numbers: the tool computes the answer.

THE DATASET contains one row per shot on goal or goal, with:
season, regular season or playoffs, game, period, shooting team, shot type, whether it was a goal,
shooter name and goalie name.
Seasons available: {seasons}.
Shot types: {shot_types}.
Teams: {teams}.

NOT in the dataset (call cannot_answer for these): passes, hits, faceoffs, takeaways, giveaways,
penalties, missed or blocked shots, assists, time on ice, player positions or ages, salaries,
standings, wins or losses, attendance, and anything about games before 2016-17.

CONVENTIONS
- "shots" means shots on goal, goals included. Goal percentage = 100 * goals / shots.
- Seasons are written YYYY-YY, e.g. "2020-21".
- If the question does not say regular season or playoffs, use game_type "all".
- "Which team/player/shot type has the most/highest ..." -> group_by that column, sort "desc".
- "Compare A and B" -> put both in the filter and group_by the thing being compared.
- Use plot_shots only when a plot, chart, graph or figure is requested.

EXAMPLES (question -> tool call)
Q: What was the goal percentage of backhand shots by the Calgary Flames in the 2016-17 regular season?
A: {{"name": "query_shots", "arguments": {{"metric": "goal_percentage", "season": ["2016-17"], "game_type": "regular", "teams": ["CGY"], "shot_types": ["backhand"]}}}}
Q: Which goalie faced the most shots in the 2023-24 playoffs?
A: {{"name": "query_shots", "arguments": {{"metric": "shots", "group_by": ["goalie"], "season": ["2023-24"], "game_type": "playoffs", "sort": "desc", "top_n": 5}}}}
Q: Draw a line chart of goals per season for the Winnipeg Jets.
A: {{"name": "plot_shots", "arguments": {{"metric": "goals", "group_by": ["season"], "chart": "line", "season": ["all"], "game_type": "all", "teams": ["WPG"]}}}}
Q: How many hits did the Ottawa Senators record in 2017-18?
A: {{"name": "cannot_answer", "arguments": {{"reason": "Hits are not tracked in this dataset; it only contains shots on goal and goals."}}}}
"""


# ---------------------------------------------------------------------------------------------
# Talking to the model
# ---------------------------------------------------------------------------------------------

def make_qwen_generate(model, tokenizer, max_new_tokens: int = 300) -> Callable:
    """Returns generate(messages, tools) -> text, using greedy decoding so runs are reproducible."""
    import torch

    def generate(messages: list[dict], tools: list[dict]) -> str:
        inputs = tokenizer.apply_chat_template(
            messages, tools=tools, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(model.device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                    temperature=None, top_p=None, top_k=None)
        text = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False)
        return re.sub(r"<\|[^|>]+\|>", "", text).strip()  # drop <|im_end|> etc., keep <tool_call>

    return generate


def parse_tool_call(text: str) -> dict:
    """Extracts {'name': ..., 'arguments': {...}} from the model output."""
    match = re.search(r"<tool_call>\s*(.*?)\s*(</tool_call>|$)", text, re.S)
    candidate = match.group(1) if match else text
    candidate = re.sub(r"^```(?:json)?|```$", "", candidate.strip(), flags=re.M).strip()
    start = candidate.find("{")
    if start == -1:
        raise ToolError("Your reply did not contain a tool call. Answer by calling exactly one tool, "
                        "as JSON with 'name' and 'arguments'.")
    try:
        call, _ = json.JSONDecoder().raw_decode(candidate[start:])
    except json.JSONDecodeError as err:
        raise ToolError(f"The tool call is not valid JSON ({err.msg}). Call the tool again.")
    if "function" in call and isinstance(call["function"], dict):  # OpenAI-style wrapper
        call = call["function"]
    args = call.get("arguments", call.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            raise ToolError("The 'arguments' of the tool call must be a JSON object.")
    if call.get("name") not in {t["function"]["name"] for t in TOOLS}:
        raise ToolError(f"Unknown tool '{call.get('name')}'. Use query_shots, plot_shots or cannot_answer.")
    return {"name": call["name"], "arguments": args or {}}


def run_tool_call(call: dict, df: pd.DataFrame, plot_dir="figures/llm", plot_name=None) -> dict:
    """Validates and executes one tool call. Raises ToolError for anything the model should fix."""
    name, args = call["name"], dict(call["arguments"])
    if name == "cannot_answer":
        return {"tool": name, "table": None, "resolved": {"reason": args.get("reason", "")}}
    allowed = set(TOOLS[0 if name == "query_shots" else 1]["function"]["parameters"]["properties"])
    unknown = set(args) - allowed
    if unknown:
        raise ToolError(f"Unknown argument(s) {sorted(unknown)} for {name}. Allowed: {sorted(allowed)}.")
    if "season" not in args:
        raise ToolError("Give the season(s), e.g. ['2020-21'], or ['all'].")
    if name == "query_shots":
        table, resolved = query_shots(df, **args)
    else:
        table, resolved = plot_shots(df, out_dir=plot_dir, file_name=plot_name, **args)
    return {"tool": name, "table": table, "resolved": resolved}


def describe_result(result: dict) -> str:
    """Turns a tool result into a short plain-English answer (no LLM involved, so no invented numbers)."""
    if result["tool"] == "cannot_answer":
        return f"I can't answer that from this dataset: {result['resolved']['reason']}"
    table, r = result["table"], result["resolved"]
    scope = [", ".join(r["season"]) if r["season"] != "all" else "all seasons",
             {"regular": "regular season", "playoffs": "playoffs", "all": "regular season + playoffs"}[r["game_type"]]]
    for key in ("teams", "shot_types", "players", "goalies"):
        if r[key]:
            scope.append(", ".join(map(str, r[key])))
    if r["periods"]:
        scope.append("period " + ", ".join(map(str, r["periods"])))
    header = f"({'; '.join(scope)})"
    metric = r["metric"]
    def fmt(value):
        return f"{value:.2f}%" if metric == "goal_percentage" else f"{int(value)}"

    if not r["group_by"]:
        shots, goals, pct = int(table["shots"].iloc[0]), int(table["goals"].iloc[0]), table["goal_percentage"].iloc[0]
        text = f"{header}: {shots} shots on goal, {goals} goals, goal percentage {pct:.2f}%."
    else:
        best = table.loc[table[metric].idxmax()]
        label = ", ".join(str(best[g]) for g in r["group_by"])
        text = (f"{header}: highest {metric.replace('_', ' ')} is {label} ({fmt(best[metric])}).\n"
                + table.head(15).to_string(index=False))
    if result["tool"] == "plot_shots":
        text += f"\nPlot saved to {r['path']}"
    return text


@dataclass
class Attempt:
    raw_output: str
    call: dict | None = None
    error: str | None = None


@dataclass
class QueryResult:
    question: str
    attempts: list[Attempt] = field(default_factory=list)
    result: dict | None = None  # output of run_tool_call for the final successful attempt
    answer: str = ""

    @property
    def first_attempt_ok(self) -> bool:
        return bool(self.attempts) and self.attempts[0].error is None

    @property
    def retries(self) -> int:
        return max(len(self.attempts) - 1, 0)

    @property
    def succeeded(self) -> bool:
        return self.result is not None


def ask(question: str, df: pd.DataFrame, generate: Callable, max_retries: int = 2,
        plot_dir="figures/llm", plot_name=None, system_prompt: str | None = None) -> QueryResult:
    """Asks the model one question; validation/execution errors are fed back for up to max_retries retries."""
    messages = [{"role": "system", "content": system_prompt or build_system_prompt(df)},
                {"role": "user", "content": question}]
    out = QueryResult(question)
    for _ in range(max_retries + 1):
        raw = generate(messages, TOOLS)
        attempt = Attempt(raw)
        out.attempts.append(attempt)
        try:
            attempt.call = parse_tool_call(raw)
            out.result = run_tool_call(attempt.call, df, plot_dir=plot_dir, plot_name=plot_name)
            out.answer = describe_result(out.result)
            return out
        except ToolError as err:
            attempt.error = str(err)
        except Exception as err:  # a bug in our code should not look like a model failure silently
            attempt.error = f"{type(err).__name__}: {err}"
        messages.append({"role": "assistant", "content": raw})
        messages.append({"role": "tool", "content": f"Error: {attempt.error} Fix the call and try again."})
    out.answer = f"No valid tool call after {len(out.attempts)} attempts. Last error: {out.attempts[-1].error}"
    return out
