import json

# GBNF for {"facts": [string, ...]}. Generated once by koboldcpp's /api/extra/json_to_grammar from
# this JSON schema and kept as a constant, so extraction doesn't have to ask kobold for it every run:
#   {"type": "object", "properties": {"facts": {"type": "array", "items": {"type": "string"}}},
#    "required": ["facts"]}
FACTS_GRAMMAR = r'''char ::= [^"\\\x7F\x00-\x1F] | [\\] (["\\bfnrt] | "u" [0-9a-fA-F]{4})
facts ::= "[" space (string ("," space string)*)? space "]"
facts-kv ::= "\"facts\"" space ":" space facts
root ::= "{" space facts-kv space "}"
space ::= | " " | "\n"{1,2} [ \t]{0,20}
string ::= "\"" char* "\""'''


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
    """GBNF for {"facts": [{"fact": string, "said_by": speaker}, ...]}. Only the given speakers can
    be named, so nothing the assistant said can be passed off as someone's statement."""
    # each speaker as a JSON string, escaped again for a GBNF literal
    names = " | ".join(
        '"' + json.dumps(name, ensure_ascii=False).replace("\\", "\\\\").replace('"', '\\"') + '"' for name in speakers
    )
    return "\n".join([
        r'''char ::= [^"\\\x7F\x00-\x1F] | [\\] (["\\bfnrt] | "u" [0-9a-fA-F]{4})''',
        r'''fact ::= "{" space "\"fact\"" space ":" space string "," space "\"said_by\"" space ":" space speaker space "}" space''',
        r'''root ::= "{" space "\"facts\"" space ":" space "[" space (fact ("," space fact)*)? "]" space "}"''',
        r'''space ::= | " " | "\n"{1,2} [ \t]{0,20}''',
        f"speaker ::= {names}",
        r'''string ::= "\"" char* "\"" space''',
    ])
