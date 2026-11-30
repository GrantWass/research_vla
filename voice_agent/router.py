"""Route a spoken command straight to trained skill prompts; send anything unclear to Claude (2026-11-30).

Most commands name one skill ("grab the rubber duck", "push the cube left"). Planning those with Claude costs a
call (~5 s, ~$0.10) and adds a variable to live A/Bs. route() is a strict parser: it pulls the verb, the objects in
order and the direction out of the text and builds a prompt from skills.PROMPTS. It only answers when every content
word is accounted for; otherwise (unknown word, no direction for a push, an object that isn't on the rig, an
unparsed clause) it returns None and RouterBrain asks the fallback brain (Claude) to plan.
"""
from __future__ import annotations

import re

from . import skills

FILLER = {"please", "can", "could", "would", "you", "robot", "arm", "now", "go", "ahead", "and", "the", "a", "an",
          "it", "for", "me", "just", "ok", "okay", "hey", "then", "to", "up", "of", "out", "in", "into", "on",
          "inside", "top", "from", "table", "down", "next", "beside", "by", "next", "will", "i", "want", "need",
          "let's", "lets", "some", "again", "that", "this"}
# word sequences -> canonical object (longest first when matching)
OBJ_WORDS = {
    "rubik's cube": "rubik's cube", "rubiks cube": "rubik's cube", "rubix cube": "rubik's cube",
    "rubik cube": "rubik's cube", "cube": "rubik's cube", "rubik's": "rubik's cube",
    "yellow rubber duck": "duck", "rubber duck": "duck", "yellow duck": "duck", "ducky": "duck", "duck": "duck",
    "blue needoh": "blue needoh", "needoh": "blue needoh", "need oh": "blue needoh", "nee doh": "blue needoh",
    "squishy ball": "blue needoh", "stress ball": "blue needoh", "blue ball": "blue needoh", "squishy": "blue needoh",
    "orange": "orange", "bowl": "bowl",
}
DIR_WORDS = {"left": "left", "right": "right", "forward": "forward", "forwards": "forward", "ahead": None,
             "back": "back", "backward": "back", "backwards": "back"}
VERBS = {
    "pick": "pick", "grab": "pick", "lift": "pick", "get": "get", "take": "take", "remove": "take",
    "put": "put", "place": "put", "drop": "put", "set": "put", "move": "put", "stack": "stack",
    "push": "push", "shove": "push", "slide": "push", "nudge": "push",
}
SPLIT = re.compile(r"\s*(?:;|,\s*then\b|\band then\b|\bthen\b)\s*")


def _tokens(text: str) -> str:
    t = text.lower().replace("’", "'")
    t = re.sub(r"[^a-z' ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _objects(t: str) -> tuple[list[str], str]:
    """Ordered objects in t, and t with their words removed."""
    found = []
    keys = sorted(OBJ_WORDS, key=len, reverse=True)
    pat = re.compile(r"\b(" + "|".join(re.escape(k) for k in keys) + r")\b")
    for m in pat.finditer(t):
        found.append(OBJ_WORDS[m.group(1)])
    return found, pat.sub(" ", t)


def route_one(text: str) -> str | None:
    """One clause -> a prompt in skills.PROMPTS, or None."""
    t = _tokens(text)
    if not t:
        return None
    objs, rest = _objects(t)
    words = rest.split()
    verbs = [VERBS[w] for w in words if w in VERBS]
    dirs = [w for w in words if w in DIR_WORDS]
    unknown = [w for w in words if w not in FILLER and w not in VERBS and w not in DIR_WORDS]
    if unknown or len(set(verbs)) > 2:
        return None
    verb = verbs[0] if verbs else None
    has = lambda *ws: any(w in t.split() for w in ws)  # noqa: E731
    stacked = "on top" in t
    if stacked:  # "put X in the bowl and then put Y on top of it" / "stack Y on X in the bowl"
        movable = [o for o in objs if o != "bowl"]
        if len(movable) != 2 or "bowl" not in objs:
            return None
        # "put X in the bowl and then put Y on top of it": X first; "put Y on top of the X (in the bowl)": X second
        bottom, top = movable if "on top of it" in t else movable[::-1]
        cand = f"put the {bottom} in the bowl and then put the {top} on top of it"
        return cand if cand in skills.PROMPTS else None
    if verb == "put" and dirs and "move" in words:  # "move the duck left" = push
        verb = "push"
    if verb == "push":
        if len(objs) != 1 or len(dirs) != 1 or DIR_WORDS[dirs[0]] is None:
            return None
        cand = f"push the {objs[0]} {DIR_WORDS[dirs[0]]}"
        return cand if cand in skills.PROMPTS else None
    if dirs:
        return None
    if verb in ("take", "get") and has("out", "from") and objs[-1:] == ["bowl"] and len(objs) == 2:
        return f"take the {objs[0]} out of the bowl"
    if verb in ("pick", "get", "take") and len(objs) == 1 and objs[0] != "bowl" and not has("out", "in", "into"):
        if verb in ("get", "take") and not has("up"):
            return None
        return f"pick up the {objs[0]}"
    if verb == "put" and len(objs) == 2 and objs[1] == "bowl" and has("in", "into", "inside"):
        return f"put the {objs[0]} in the bowl"
    if verb == "put" and len(objs) == 2 and objs[1] != "bowl" and objs[0] != "bowl" and has("next", "beside", "by"):
        cand = f"put the {objs[0]} next to the {objs[1]}"
        return cand if cand in skills.PROMPTS else None
    if verb == "put" and len(objs) == 1 and objs[0] != "bowl" and (has("down") or words[:1] == ["drop"]) \
            and not has("in", "into", "next"):
        return f"put down the {objs[0]}"
    return None


def route(command: str) -> list[str] | None:
    """Whole command -> ordered prompts, or None (let Claude plan)."""
    t = _tokens(command.replace(";", " ; "))
    if "on top" in t:  # a stack is one skill even though it says "and then"
        parts = [command]
    else:
        parts = [p for p in SPLIT.split(command.lower()) if p.strip()]
    out = []
    for p in parts:
        r = route_one(p)
        if r is None:
            return None
        out.append(r)
    return out or None
