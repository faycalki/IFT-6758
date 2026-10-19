"""
Q4.4: ask questions about the tidy NHL data in plain English.

The LLM doesn't write code. It picks one of our tools (query_shots, plot_shots, cannot_answer)
and gives the arguments as JSON. We check the arguments, run our own pandas code and, if
something is wrong, send the error back so the model can try again.
"""
import json
import re

import matplotlib.pyplot as plt
import pandas as pd

# NHL team ids -> abbreviation and full name
TEAMS = {
    1: ("NJD", "New Jersey Devils"), 2: ("NYI", "New York Islanders"), 3: ("NYR", "New York Rangers"),
    4: ("PHI", "Philadelphia Flyers"), 5: ("PIT", "Pittsburgh Penguins"), 6: ("BOS", "Boston Bruins"),
    7: ("BUF", "Buffalo Sabres"), 8: ("MTL", "Montreal Canadiens"), 9: ("OTT", "Ottawa Senators"),
    10: ("TOR", "Toronto Maple Leafs"), 12: ("CAR", "Carolina Hurricanes"), 13: ("FLA", "Florida Panthers"),
    14: ("TBL", "Tampa Bay Lightning"), 15: ("WSH", "Washington Capitals"), 16: ("CHI", "Chicago Blackhawks"),
    17: ("DET", "Detroit Red Wings"), 18: ("NSH", "Nashville Predators"), 19: ("STL", "St. Louis Blues"),
    20: ("CGY", "Calgary Flames"), 21: ("COL", "Colorado Avalanche"), 22: ("EDM", "Edmonton Oilers"),
    23: ("VAN", "Vancouver Canucks"), 24: ("ANA", "Anaheim Ducks"), 25: ("DAL", "Dallas Stars"),
    26: ("LAK", "Los Angeles Kings"), 28: ("SJS", "San Jose Sharks"), 29: ("CBJ", "Columbus Blue Jackets"),
    30: ("MIN", "Minnesota Wild"), 52: ("WPG", "Winnipeg Jets"), 53: ("ARI", "Arizona Coyotes"),
    54: ("VGK", "Vegas Golden Knights"), 55: ("SEA", "Seattle Kraken"),
}
# extra names people use for teams (lowercase, no accents)
NICKNAMES = {"habs": "MTL", "montreal": "MTL", "leafs": "TOR", "toronto": "TOR", "bolts": "TBL",
             "sens": "OTT", "pens": "PIT", "caps": "WSH", "avs": "COL", "edmonton": "EDM", "boston": "BOS"}
SHOT_TYPES_SYNONYMS = {"wrister": "wrist", "slapshot": "slap", "slap shot": "slap", "wrist shot": "wrist",
                       "deflection": "deflected", "tip": "tip-in", "wraparound": "wrap-around"}
GROUP_COLUMNS = {"team": "team", "shot_type": "shot_type", "player": "shooting_player",
                 "period": "period", "season": "season_label"}


class ToolError(Exception):
    """Error message that is sent back to the LLM."""


def prepare_data(df):
    """Takes the output of tidy_games() and adds readable season / game type / team columns."""
    df = df[df["period_type"] != "SO"].copy()  # shootouts are not real shots
    df["season_label"] = df["season"].astype(str).str[:4] + "-" + df["season"].astype(str).str[6:]
    df["game_type"] = df["game_type"].map({2: "regular", 3: "playoffs"})
    df["team"] = df["team"].map(lambda t: TEAMS[t][0])
    return df.dropna(subset=["game_type"])


def find_team(name):
    name = name.lower().replace("é", "e").strip()
    for abbrev, full in TEAMS.values():
        if name in (abbrev.lower(), full.lower(), full.lower().split()[-1]):
            return abbrev
    if name in NICKNAMES:
        return NICKNAMES[name]
    raise ToolError(f"Unknown team '{name}'. Use an abbreviation like MTL or TOR.")


def filter_shots(df, season, game_type="all", teams=(), shot_types=(), players=()):
    """Checks the arguments and returns the matching rows."""
    if isinstance(season, str):
        season = [season]
    for s in season:
        if s != "all" and s not in df["season_label"].values:
            raise ToolError(f"Season '{s}' not found. Write it like 2020-21. "
                            f"Available: {sorted(df['season_label'].unique())}")
    if "all" not in season:
        df = df[df["season_label"].isin(season)]
    if game_type != "all":
        df = df[df["game_type"] == game_type]
    if teams:
        df = df[df["team"].isin([find_team(t) for t in teams])]
    if shot_types:
        shot_types = [SHOT_TYPES_SYNONYMS.get(s.lower(), s.lower()) for s in shot_types]
        bad = [s for s in shot_types if s not in df["shot_type"].values]
        if bad:
            raise ToolError(f"Unknown shot type {bad}. Options: {sorted(df['shot_type'].dropna().unique())}")
        df = df[df["shot_type"].isin(shot_types)]
    if players:
        df = df[df["shooting_player"].str.lower().isin([p.lower() for p in players])]
    if df.empty:
        raise ToolError("No shots match these filters.")
    return df


def query_shots(df, metric, season, game_type="all", group_by=(), sort="desc", top_n=None, **filters):
    """Shots on goal, goals and goal percentage for the filtered data (optionally grouped)."""
    if metric not in ("shots", "goals", "goal_percentage"):
        raise ToolError("metric must be shots, goals or goal_percentage")
    data = filter_shots(df, season, game_type, **filters)
    cols = [GROUP_COLUMNS[g] for g in group_by]
    if cols:
        table = data.groupby(cols)["is_goal"].agg(shots="size", goals="sum").reset_index()
        table = table.rename(columns={GROUP_COLUMNS[g]: g for g in group_by})
    else:
        table = pd.DataFrame({"shots": [len(data)], "goals": [data["is_goal"].sum()]})
    table["goal_percentage"] = (100 * table["goals"] / table["shots"]).round(2)
    if group_by and group_by[0] not in ("period", "season"):
        table = table.sort_values(metric, ascending=(sort == "asc"))
    if top_n:
        table = table.head(top_n)
    return table.reset_index(drop=True)


def plot_shots(df, metric, group_by, season, game_type="all", chart="bar", file_name="plot", **filters):
    """Same as query_shots but saves a bar/line chart."""
    season = [season] if isinstance(season, str) else season
    table = query_shots(df, metric, season, game_type, group_by=group_by[:1], **filters)
    x = table[group_by[0]].astype(str)
    plt.figure(figsize=(8, 4))
    plt.bar(x, table[metric]) if chart == "bar" else plt.plot(x, table[metric], marker="o")
    plt.xlabel(group_by[0])
    plt.ylabel(metric)
    plt.title(f"{metric} by {group_by[0]} ({', '.join(season)}, {game_type})")
    plt.savefig(f"{file_name}.png", bbox_inches="tight")
    plt.close()
    return table


def schema(name, description, properties, required):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": required}}}


FILTERS = {
    "metric": {"type": "string", "enum": ["shots", "goals", "goal_percentage"]},
    "season": {"type": "array", "items": {"type": "string"}, "description": "e.g. ['2020-21'] or ['all']"},
    "game_type": {"type": "string", "enum": ["regular", "playoffs", "all"]},
    "teams": {"type": "array", "items": {"type": "string"}},
    "shot_types": {"type": "array", "items": {"type": "string"}},
    "players": {"type": "array", "items": {"type": "string"}},
    "group_by": {"type": "array", "items": {"type": "string", "enum": list(GROUP_COLUMNS)}},
}
TOOLS = [
    schema("query_shots", "Count shots on goal, goals and goal percentage, with filters and grouping.",
           {**FILTERS, "sort": {"type": "string", "enum": ["desc", "asc"]}, "top_n": {"type": "integer"}},
           ["metric", "season", "game_type"]),
    schema("plot_shots", "Draw a chart. Only use it when the question asks for a plot or chart.",
           {**FILTERS, "chart": {"type": "string", "enum": ["bar", "line"]}},
           ["metric", "group_by", "season", "game_type"]),
    schema("cannot_answer", "Use when the question needs data that is not in the dataset.",
           {"reason": {"type": "string"}}, ["reason"]),
]

SYSTEM_PROMPT = """You answer questions about NHL play-by-play data by calling exactly one tool.
Never answer from memory and never invent numbers.

The dataset has one row per shot on goal or goal (seasons 2016-17 to 2023-24, regular season and playoffs)
with: season, game type, period, shooting team, shot type, whether it was a goal, shooter and goalie.
It does NOT have passes, hits, faceoffs, missed or blocked shots, assists, penalties, time on ice,
standings or salaries. Call cannot_answer for those.

Rules:
- "shots" means shots on goal, goals included. Goal percentage = 100 * goals / shots.
- Write seasons like "2020-21". If regular season or playoffs is not specified, use game_type "all".
- "Which X has the most ..." -> group_by X, sort "desc".
- "Compare A and B" -> filter on A and B and group_by what is being compared.
- Use plot_shots only if a plot or chart is asked for.

Examples:
Q: What was the goal percentage of backhand shots by the Calgary Flames in the 2016-17 regular season?
A: {"name": "query_shots", "arguments": {"metric": "goal_percentage", "season": ["2016-17"], "game_type": "regular", "teams": ["CGY"], "shot_types": ["backhand"]}}
Q: How many hits did the Ottawa Senators have in 2017-18?
A: {"name": "cannot_answer", "arguments": {"reason": "Hits are not in the dataset."}}
"""


def make_generate(model, tokenizer):
    """Wraps Qwen so it takes a list of messages and returns the reply text (greedy decoding)."""
    def generate(messages):
        inputs = tokenizer.apply_chat_template(messages, tools=TOOLS, add_generation_prompt=True,
                                               return_tensors="pt", return_dict=True).to(model.device)
        out = model.generate(**inputs, max_new_tokens=300, do_sample=False)
        return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return generate


def run_tool(text, df, file_name="plot"):
    """Reads the JSON tool call in the model's reply and runs the right function."""
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ToolError("Answer by calling one tool, as JSON with 'name' and 'arguments'.")
    try:
        call = json.loads(match.group())
    except json.JSONDecodeError:
        raise ToolError("The tool call is not valid JSON.")
    name, args = call.get("name"), call.get("arguments", {})
    try:
        if name == "query_shots":
            return name, query_shots(df, **args)
        if name == "plot_shots":
            return name, plot_shots(df, file_name=file_name, **args)
        if name == "cannot_answer":
            return name, args.get("reason", "")
    except TypeError as e:  # wrong or missing arguments
        raise ToolError(str(e))
    raise ToolError(f"Unknown tool '{name}'.")


def ask(question, df, generate, max_retries=2, file_name="plot"):
    """Asks the question. Returns (tool name, result, list of raw model outputs)."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
    outputs = []
    for _ in range(max_retries + 1):
        text = generate(messages)
        outputs.append(text)
        try:
            tool, result = run_tool(text, df, file_name)
            return tool, result, outputs
        except (ToolError, KeyError) as e:
            messages += [{"role": "assistant", "content": text},
                         {"role": "tool", "content": f"Error: {e}. Fix the call and try again."}]
    return None, None, outputs
