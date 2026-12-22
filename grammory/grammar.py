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


def knowledge_grammar(speakers: list[str]) -> str:
    """GBNF for {"facts": [{"fact": string, "said_by": speaker, "importance": 1-3}, ...]}. Only the given speakers can
    be named, so nothing the assistant said can be passed off as someone's statement."""
    # each speaker as a JSON string, escaped again for a GBNF literal
    names = " | ".join(
        '"' + json.dumps(name, ensure_ascii=False).replace("\\", "\\\\").replace('"', '\\"') + '"' for name in speakers
    )
    return "\n".join([
        _CHAR,
        r"""fact ::= "{" space "\"fact\"" space ":" space string "," space said-by "," space importance "}" space""",
        _IMPORTANCE,
        _ROOT,
        r"""said-by ::= "\"said_by\"" space ":" space speaker space""",
        _SPACE,
        f"speaker ::= {names}",
        _STRING,
    ])
