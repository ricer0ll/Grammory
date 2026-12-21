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
