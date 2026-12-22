"""Checks text against a GBNF grammar without a model, by turning the grammar into a regular
expression. Only for grammars whose rules don't refer to themselves, which all of Grammory's are."""

import re

_TOKEN = re.compile(r'''\s*("(?:[^"\\]|\\.)*"|\[(?:[^\]\\]|\\.)*\]|\{\d+,?\d*\}|[a-z-]+|[()|?*+])''')


def matches(grammar: str, text: str) -> bool:
    rules = dict(line.split(" ::= ", 1) for line in grammar.splitlines())

    def regex(name: str) -> str:
        out, body, at = "", rules[name], 0
        while body[at:].strip():
            token = _TOKEN.match(body, at)
            assert token, f"can't read {body[at:]!r}"
            at = token.end()
            part = token[1]
            if part[0] == '"':
                literal = re.sub(r"\\(.)", lambda m: {"n": "\n"}.get(m[1], m[1]), part[1:-1])
                out += f"(?:{re.escape(literal)})"
            elif part[0].isalpha():
                out += f"(?:{regex(part)})"
            else:
                out += part
        return out

    return re.fullmatch(regex("root"), text) is not None
