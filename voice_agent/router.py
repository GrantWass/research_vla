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
    # it is a translucent blue cube: "blue cube" is the NeeDoh, a bare "cube" stays the Rubik's cube
    # (longest match wins). "blue cub": how Whisper sometimes hears "blue cube".
    "blue squishy": "blue needoh", "blue squishy cube": "blue needoh", "squishy cube": "blue needoh",
    "blue cube": "blue needoh", "blue cub": "blue needoh",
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


# Words that change what should happen: never ignore these, let Claude plan.
MEANING = {"not", "don't", "dont", "no", "never", "unless", "if", "except", "without", "but", "all", "every",
           "everything", "each", "both", "any", "other", "another", "others", "twice", "times", "near", "behind",
           "under", "below", "beneath", "above", "over", "front", "between", "around", "away", "toward", "towards",
           "closer", "far", "farther", "further", "edge", "corner", "side", "middle", "center", "centre", "when",
           "after", "before", "while", "until", "instead", "or", "same", "whatever", "something", "anything",
           "them", "they", "those", "these", "things", "stuff"}
MAX_IGNORED = 3  # more unexplained words than this: the command probably says something the parser misses


def _objects(t: str) -> list[tuple[int, str]]:
    """(character offset, canonical object) for each object mention, in order."""
    keys = sorted(OBJ_WORDS, key=len, reverse=True)
    pat = re.compile(r"\b(" + "|".join(re.escape(k) for k in keys) + r")\b")
    return [(m.start(), OBJ_WORDS[m.group(1)]) for m in pat.finditer(t)], pat.sub(" ", t)


def _after(t: str, mentions, *cues) -> str | None:
    """The first object mentioned right after any cue phrase ("next to", "on top of", ...)."""
    best = None
    for c in cues:
        for m in re.finditer(r"\b" + re.escape(c) + r"\b", t):
            nxt = [(pos, o) for pos, o in mentions if pos > m.end() and pos - m.end() <= 12]
            if nxt and (best is None or nxt[0][0] < best[0]):
                best = nxt[0]
    return best[1] if best else None


def route_one(text: str, prev_obj: str | None = None, ignored: list | None = None) -> str | None:
    """One clause -> a prompt in skills.PROMPTS, or None. Word order is free: roles come from cue words
    ("next to X", "on top of X", "out of the bowl"). Unknown words are ignored (and listed in `ignored`)
    unless they change the meaning (MEANING) or there are too many of them."""
    t = _tokens(text)
    if not t:
        return None
    mentions, rest = _objects(t)
    words = rest.split()
    if not mentions and prev_obj and "it" in words:  # "pick up the duck then put it down"
        mentions = [(t.index(" it") + 1 if " it" in t else 0, prev_obj)]
    objs = [o for _, o in mentions]
    if any(w in MEANING for w in words):
        return None
    verbs = [VERBS[w] for w in words if w in VERBS]
    dirs = [w for w in words if w in DIR_WORDS]
    unknown = [w for w in words if w not in FILLER and w not in VERBS and w not in DIR_WORDS]
    if len(unknown) > MAX_IGNORED or len(set(verbs)) > 2:
        return None
    if ignored is not None:
        ignored.extend(unknown)
    verb = verbs[0] if verbs else None
    has = lambda *ws: any(w in t.split() for w in ws)  # noqa: E731
    movable = [o for o in objs if o != "bowl"]
    if "on top" in t or verb == "stack":
        if len(set(movable)) != 2 or "bowl" not in objs:
            return None
        under = None if "on top of it" in t else _after(t, [m for m in mentions if m[1] != "bowl"], "on top of", "onto", "on")
        bottom, top = (movable if under is None else (under, [o for o in movable if o != under][0]))
        cand = f"put the {bottom} in the bowl and then put the {top} on top of it"
        return cand if cand in skills.PROMPTS else None
    if verb == "put" and dirs and "move" in words:  # "move the duck left" = push
        verb = "push"
    if verb == "push":
        if len(objs) != 1 or len(set(dirs)) != 1 or DIR_WORDS[dirs[0]] is None:
            return None
        cand = f"push the {objs[0]} {DIR_WORDS[dirs[0]]}"
        return cand if cand in skills.PROMPTS else None
    if dirs:
        return None
    if verb in ("take", "get") and has("out", "from") and "bowl" in objs and len(movable) == 1 and len(objs) == 2:
        return f"take the {movable[0]} out of the bowl"
    if verb in ("pick", "get", "take") and len(objs) == 1 and movable and not has("out", "in", "into", "from"):
        if verb in ("get", "take") and not has("up"):
            return None
        return f"pick up the {objs[0]}"
    if verb == "put" and len(objs) == 2 and "bowl" in objs and len(movable) == 1 and has("in", "into", "inside"):
        return f"put the {movable[0]} in the bowl"
    if verb == "put" and len(movable) == 2 and len(objs) == 2 and has("next", "beside", "by"):
        ref = _after(t, mentions, "next to", "beside", "by")
        if ref is None:
            return None
        mover = [o for o in movable if o != ref]
        cand = f"put the {mover[0]} next to the {ref}" if mover else None
        return cand if cand in skills.PROMPTS else None
    if verb == "put" and len(objs) == 1 and movable and (has("down") or words[:1] == ["drop"]) \
            and not has("in", "into", "next"):
        return f"put down the {objs[0]}"
    return None


def route_detail(command: str) -> tuple[list[str] | None, list[str]]:
    """Whole command -> (ordered prompts or None to let Claude plan, words that were ignored)."""
    t = _tokens(command.replace(";", " ; "))
    if "on top" in t:  # a stack is one skill even though it says "and then"
        parts = [command]
    else:
        parts = [p for p in SPLIT.split(command.lower()) if p.strip()]
    out, ignored, prev = [], [], None
    for p in parts:
        r = route_one(p, prev, ignored)
        if r is None:
            return None, ignored
        out.append(r)
        objs = [o for _, o in _objects(_tokens(r))[0] if o != "bowl"]
        prev = objs[0] if objs else prev
    return (out or None), ignored


def route(command: str) -> list[str] | None:
    return route_detail(command)[0]
