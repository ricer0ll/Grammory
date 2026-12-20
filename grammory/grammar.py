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
