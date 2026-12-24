import json

_CHAR = r"""char ::= [^"\\\x7F\x00-\x1F] | [\\] (["\\bfnrt] | "u" [0-9a-fA-F]{4})"""
_IMPORTANCE = r"""importance ::= "\"importance\"" space ":" space ("1" | "2" | "3") space"""
_ROOT = r'''root ::= "{" space "\"facts\"" space ":" space "[" space (fact ("," space fact)*)? "]" space "}"'''
_SPACE = r"""space ::= | " " | "\n"{1,2} [ \t]{0,20}"""
_STRING = r"""string ::= "\"" char* "\"" space"""

# GBNF for {"facts": [{"fact": string, "importance": 1-3}, ...]}
FACTS_GRAMMAR = "\n".join([
    _CHAR,
    r"""fact ::= "{" space "\"fact\"" space ":" space string "," space importance "}" space""",
    _IMPORTANCE,
    _ROOT,
    _SPACE,
    _STRING,
])


def reconcile_grammar(existing_count: int) -> str:
    """GBNF for a reconcile decision. Only the numbers of facts that exist can be named, so the
    model can't make up a fact to update or delete."""
    if existing_count < 1:
        return 'root ::= "ADD"'
    ids = " | ".join(f'"{n}"' for n in range(1, existing_count + 1))
    return "\n".join([
        'root ::= "ADD" | "NOOP " id | "UPDATE " id ": " text | "DELETE " id',
        f"id ::= {ids}",
        r"text ::= [^\n]+",
    ])


# What an old fact and a new one are about
TOPICS_GRAMMAR = r"""root ::= "Old: " topic " | News: " topic
topic ::= [^|\n]+"""


# What a fact that isn't about one person is about
GROUP = "the group"


def knowledge_grammar(speakers: list[str], people: list[str] = ()) -> str:
    """GBNF for {"facts": [{"fact": string, "said_by": speaker, "about": person or GROUP, "importance": 1-3}, ...]}. Only the given speakers can
    be named, so nothing the assistant said can be passed off as someone's statement."""
    return "\n".join([
        r"""about ::= "\"about\"" space ":" space (speaker | other) space""",
        _CHAR,
        r"""fact ::= "{" space "\"fact\"" space ":" space string "," space said-by "," space about "," space importance "}" space""",
        _IMPORTANCE,
        _speaker_rule([GROUP, *people], "other"),
        _ROOT,
        r"""said-by ::= "\"said_by\"" space ":" space speaker space""",
        _SPACE,
        _speaker_rule(speakers),
        _STRING,
    ])


# At most two episodes per conversation, so small talk isn't padded out into events
def episodes_grammar(speakers: list[str]) -> str:
    """GBNF for {"episodes": [{"episode": string, "people": [speaker, ...], "importance": 1-3}, ...]}"""
    return "\n".join([
        _CHAR,
        r'''episode ::= "{" space "\"episode\"" space ":" space string "," space people "," space importance "}" space''',
        _IMPORTANCE,
        r'''people ::= "\"people\"" space ":" space "[" space speaker space ("," space speaker space)* "]" space''',
        r'''root ::= "{" space "\"episodes\"" space ":" space "[" space (episode ("," space episode)?)? "]" space "}"''',
        _SPACE,
        _speaker_rule(speakers),
        _STRING,
    ])


# What an opinion that isn't of one person is about
ANYTHING_ELSE = "something else"
# What an opinion can be a reaction to. The model has one about nearly anything, but can tell when it's
# only about everyday talk.
EVERYDAY = "everyday talk"
REACTIONS = ["a brag", "a taste", "a deed", "an insult to you", "a compliment to you", EVERYDAY]


# At most three opinions per conversation, so small talk doesn't leave the bot with a view on everything
def opinions_grammar(people: list[str], name: str) -> str:
    """GBNF for {"opinions": [{"about": person or ANYTHING_ELSE, "to": reaction, "opinion": string, "importance": 1-3}, ...]}.
    Every opinion starts with the bot's name, so it can't be taken for a fact."""
    return "\n".join([
        r"""about ::= "\"about\"" space ":" space person space""",
        _CHAR,
        _IMPORTANCE,
        r"""opinion ::= "{" space about "," space to "," space "\"opinion\"" space ":" space view "," space importance "}" space""",
        _speaker_rule([*people, ANYTHING_ELSE], "person"),
        r'''root ::= "{" space "\"opinions\"" space ":" space "[" space (opinion ("," space opinion){0,2})? "]" space "}"''',
        _SPACE,
        _speaker_rule(REACTIONS, "reaction"),
        r"""to ::= "\"to\"" space ":" space reaction space""",
        f'view ::= "\\"{_literal(name)} " char+ "\\"" space',
    ])


# What an old opinion and a new one are about
OPINION_TOPICS_GRAMMAR = TOPICS_GRAMMAR.replace("News", "New")


def rethink_grammar(existing_count: int, name: str) -> str:
    """GBNF for what happened in a conversation, and then which opinion of the bot's that changes, if any"""
    ids = " | ".join(f'"{n}"' for n in range(1, existing_count + 1))
    literal = name.replace("\\", "\\\\").replace('"', '\\"')
    return "\n".join([
        r'root ::= "What happened: " text "\nDecision: " ("KEEP" | "CHANGE " id ": ' + literal + ' " text)',
        f"id ::= {ids}",
        r"text ::= [^\n]+",
    ])


# Free text on one line, without the brackets a chat prompt may use for its own notes
LINE_GRAMMAR = r"root ::= [^\n\[\]]+"


def _speaker_rule(speakers: list[str], rule: str = "speaker") -> str:
    # each speaker as a JSON string, escaped again for a GBNF literal
    names = " | ".join(f'"\\"{_literal(name)}\\""' for name in speakers)
    return f"{rule} ::= {names}"


def _literal(text: str) -> str:
    """text as it is inside a JSON string, escaped for a GBNF literal"""
    return json.dumps(text, ensure_ascii=False)[1:-1].replace("\\", "\\\\").replace('"', '\\"')
