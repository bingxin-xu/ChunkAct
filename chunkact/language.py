"""Instruction parsing for the chunk tools: ordered sub-goals of the task instruction with a KIND, and word classes.
Uses the instruction parser that ships with RPent; reads no memory file.

kinds:  place   put/pick X in|on R                 (chunk: pick_and_place)
        open    open the <which> drawer            (chunk: open_drawer)
        close   close it / close the <which> drawer (chunk: close_drawer / microwave_close)
        turn_on turn on|off the stove              (chunk: turn_stove)
        push    push X to the front of the stove   (chunk: push_front)
        beside  put X to the right|left of R       (chunk: pick_and_place with a lateral target)
"""
import re
from robots.libero.flash.relations import extract_goal_relations, extract_long_relations

_REL = r"\s+(?:next to|on|in|between|near|behind|in front of|at|to the|inside|under|from)\b"
_CLASSES = (("bowl", ("bowl",)), ("tall", ("bottle", "ketchup", "dressing", "bbq", "juice", "milk", "wine")),
            ("box", ("cheese", "butter", "pudding", "book", "box")), ("can", ("soup", "sauce", "can")),
            ("cup", ("mug", "cup", "ramekin")), ("pot", ("pot", "moka", "pan", "frypan", "skillet")), ("plate", ("plate",)))
_NOCHUNK_RECV = ()                   # receptacle words that no chunk covers (none: every receptacle class has a chunk)
_KIND = {"in": "place", "on": "place", "open": "open", "close": "close", "turn_on": "turn_on", "turn_off": "turn_on",
         "in_front_of": "push", "right_of": "beside", "left_of": "beside"}


def short_phrase(phrase):
    """'black bowl next to the plate' -> 'black bowl'."""
    p = re.split(_REL, phrase or "", 1)[0].strip()
    return p[:-4] if p.endswith(" not") else p


def words(p):
    """the content words of a phrase, lower-cased, without articles and 'pick up'."""
    return set(re.sub(r"[^a-z ]", " ", str(p).lower()).split()) - {"the", "a", "an", "up", "pick", "of"}


def obj_class(name):
    """the grasp class of an object name: bowl / tall / box / can / cup / pot / plate / other."""
    n = (name or "").lower()
    for cls, kws in _CLASSES:
        if any(k in n for k in kws):
            return cls
    return "other"


def recv_class(phrase):
    """the receptacle class named in a phrase: microwave / caddy / rack / drawer / cabinet / stove / basket / plate / bowl / other."""
    p = (phrase or "").lower()
    for k in ("microwave", "caddy", "rack", "drawer", "cabinet", "stove", "basket", "plate", "bowl"):
        if k in p:
            return k
    return "other"


def drawer_which(phrase):
    """which drawer a phrase names: top / middle / bottom (top when unnamed)."""
    p = (phrase or "").lower()
    for w in ("top", "middle", "bottom"):
        if w in p:
            return w
    return "top"


def _covered(kind, g):
    """True when a chunk exists for this sub-goal."""
    obj, subj = (g.get("object") or "").lower(), (g.get("subject") or "").lower()
    if kind == "place":
        return bool(obj) and not any(k in obj for k in _NOCHUNK_RECV)
    if kind == "close":
        return True                                   # drawers (close_drawer) and the microwave door (microwave_close)
    if kind == "open":
        return "drawer" in subj
    if kind == "turn_on":
        return "stove" in subj
    if kind == "push":
        return bool(obj)
    if kind == "beside":
        return bool(obj)
    return False


def _bad(gs):
    """parser output that needs the long-horizon parser: 'both X and Y', 'R and put ...', unknown predicate."""
    return (not gs) or any((g.get("subject") or "").startswith("both ") or " and put " in f" {g.get('subject') or ''} "
                           or " and " in f" {g.get('object') or ''} ".replace(" and white ", " ") or g["predicate"] not in _KIND for g in gs)


def all_goals(lang):
    """ordered sub-goals [{predicate, kind, subject, object, chunk}]."""
    try:
        single = extract_goal_relations(lang).as_dict()["goals"]
    except Exception:
        single = []
    gs = single
    if _bad(single):
        try:
            gs = extract_long_relations(lang).as_dict()["goals"] or single
        except Exception:
            gs = single
    out = []
    for g in gs:
        kind = _KIND.get(g["predicate"], "other")
        out.append({"predicate": g["predicate"], "kind": kind, "subject": g.get("subject"), "object": g.get("object"),
                    "chunk": _covered(kind, g)})
    return out


def placement_goals(lang):
    """the covered in/on sub-goals only."""
    return [g for g in all_goals(lang) if g["kind"] == "place" and g["chunk"]]


def has_other_goal(lang):
    """True when the instruction contains a sub-goal that no chunk covers."""
    return any(not g["chunk"] for g in all_goals(lang))
