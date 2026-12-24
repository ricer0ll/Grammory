# Grammory

Grammory augments AI agents, assistants, and chatbots with an efficient and powerful memory layer, enabling personalized AI interactions. It helps AI remember user preferences and information, continuously learn, and stay in context with the user.

## Features

- **Persistent memory** — stores and retrieves user preferences, facts, and context across sessions.
- **Efficient retrieval** — powered by [ChromaDB](https://www.trychroma.com/) as the underlying vector store for fast semantic search.
- **Grammar-constrained output** — uses GBNF grammars to force the LLM to consistently produce valid JSON, removing the need for output parsing/retry logic.
- **Works on any LLM** — including small, quantized local models, as long as they run under [KoboldCpp](https://github.com/LostRuins/koboldcpp) with GBNF grammar support.
- **Lightweight integration** — designed to be dropped into existing agent/chatbot pipelines with minimal setup.

## How It Works

Grammory sits between your application and your LLM, intercepting relevant turns to extract, store, and recall memories.

1. A conversation is passed to Grammory, with every speaker in it.
2. For each person to learn about, Grammory makes one call to the LLM (via KoboldCpp) with the conversation as context, asking for facts about that person only. Replies like "yeah, me too" keep their meaning, and jokes, hypotheticals and sarcasm are skipped. A GBNF grammar guarantees valid, structured JSON output.
3. Each new fact is compared with that person's most similar stored facts, and the LLM decides to add it, reword a stored fact (a newer fact replaces one it contradicts, which is kept as its `previous`), or drop it as already known. Facts are stored in ChromaDB against the person's ID, so memories stay current instead of piling up duplicates.
4. On future turns, relevant memories are retrieved via semantic search and injected back into context.

## Basic Usage

```python
from datetime import datetime
import chromadb
from grammory import Grammory, KoboldClient, KoboldError, Message

client = chromadb.Client()
collection = client.create_collection(name="memories")
grammory = Grammory(collection=collection, kobold_client=KoboldClient("http://127.0.0.1:5001"))

now = datetime.now()
messages = [
    # Message(user_id, name, content, sent_at): the LLM only sees the name; facts are stored under user_id
    Message("8f3a01", "riceroll", "I'm studying computer science at Portland State University.", now),
    Message("bot", "Miko", "nerd. what do you do for fun then?", now),
    Message("8f3a01", "riceroll", "Piano lately, and video games with friends on weekends.", now),
]

try:
    # user_ids: who to learn about (default: everyone who speaks). Leave the bot out.
    changes = grammory.add_user_fact(messages, user_ids=["8f3a01"], source="discord")
    for change in changes:
        print(change.action, change.fact, change.old, change.new)  # ADD / UPDATE / NOOP
except KoboldError:
    ...  # kobold was unreachable or failed; retry the batch later (facts already stored come back as NOOP)

search_result = grammory.search("what does riceroll usually do?", filters={"user_id": "8f3a01"})
print(search_result.results)
```

- `sent_at` is optional. The date of the last message that has one resolves relative times like "yesterday", so a batch that runs after midnight still dates things correctly. Without it, today's date is used.
- Long conversations are read in windows of `window_size` messages (default 40), with one LLM call per person who says something new in each window. Windows overlap by a few messages, and one that goes over several days shows the date of each.
- Each fact is rated by how much it matters, from 1 (trivia) to 3 (matters a lot), in the same LLM call. `prune` and `delete_idle` drop trivia sooner and what matters later. Repeating a fact can raise its rating, never lower it, and counts as recalling it. Repeating it on another day also adds to its `repeats`, which make it last longer: up to twice as long after 4.
- Output that was cut short or isn't valid is logged and gives no facts for that person, since a retry wouldn't fix it.
- Each new fact is reconciled against the person's `reconcile_candidates` (default 5) most similar facts. A fact stored word for word already, or a person's first fact, skips the LLM call. Decisions are logged at INFO.

## Managing memories

```python
memories = grammory.get_all("8f3a01")             # every fact about a user, oldest first
grammory.update(memories[0].id, "riceroll studies CS at PSU")
grammory.delete(memories[0].id)                   # KeyError if it doesn't exist
grammory.delete_all("8f3a01")                     # forget a user; returns how many facts
grammory.mark_recalled([m.id for m in search_result.results])  # facts you put in a prompt
grammory.prune("8f3a01", 100)                     # keep the 100 most recently recalled facts
grammory.delete_idle(before=int(time.time()) - 180 * 86400)  # forget facts unused for 180 days (trivia 90, what matters 360)
```

Each `Memory` carries `created_at`, `updated_at` and `last_recalled_at` as epoch seconds, plus its `importance` and the `source` it came from, so they can be filtered on with Chroma `where` clauses (e.g. to prune facts that haven't been recalled in months).

## Impressions

An impression is 2-3 sentences on who a user is overall, kept apart from their facts:

```python
# messages: only theirs. One LLM call, given their stored facts and the previous impression too.
grammory.update_impression([m for m in messages if m.user_id == "8f3a01"], "8f3a01")
grammory.impression("8f3a01")        # a Memory, or None
grammory.drop_impression("8f3a01")   # e.g. when they had a fact deleted, which it may repeat
```

`search`, `get_all` and `prune` leave impressions out. `delete_all`, `delete_idle` and `mark_recalled` cover them.

## Knowledge base

`KnowledgeBase` keeps facts that aren't about one person: places, plans, rules, shared projects, names for things. It's one base for the whole group, in a collection of its own, and works like the person memories: one LLM call per window extracts facts, and each is reconciled against the most similar stored ones.

```python
from grammory import KnowledgeBase

knowledge = KnowledgeBase(client.create_collection(name="knowledge"), KoboldClient("http://127.0.0.1:5001"))

# user_ids: whose word counts. Nothing the bot says is learned.
changes = knowledge.add(messages, user_ids=["8f3a01"], source="discord")
knowledge.search("where's the base?", n_results=3)   # closest first, each with its distance
knowledge.get_all()                                  # oldest first
knowledge.prune(500)                                 # delete, delete_idle and mark_recalled work as above
knowledge.forget_speaker("8f3a01")                   # forget what only this person stated
```

Each `KnowledgeFact` lists who stated it as it now reads in `stated_by`: someone repeating a fact is added, and someone changing it replaces the others. What it said before is kept in `previous`, with the time in `previous_until`, until who stated that is forgotten.

### What people say about each other

Given a `Grammory` as `memories`, the same LLM call also picks up news somebody tells about somebody else ("sam got a new job", said by alice). It's kept with that person's memories as hearsay, with who told it in `Memory.told_by`:

```python
knowledge = KnowledgeBase(collection, kobold, memories=grammory)
# people: names used in the conversation for people who don't speak in it, to their user_ids
knowledge.add(messages, user_ids=["8f3a01"], source="discord", people={"sam": "77c2"})
```

Hearsay never updates or deletes what the person said themselves, and becomes their own once they say it. `forget_speaker` also forgets the hearsay that person told.

### Web searches

`add_web(query, results, searched_on)` keeps a short, dated note of what a web search found, if it will still be useful in a few weeks. Notes have `kind` set to `"web"` and count as trivia. No fact is ever compared with one, so a search can't change what people said; searching for the same thing again replaces the note.

### Episodes

`add_episodes` writes down what happened in a conversation, if it's worth remembering, as at most two dated entries for every 100 messages: "On Sunday, December 20, 2026: ...". They're kept, searched, pruned and deleted with the facts, with `kind` set to `"episode"` and the people involved in `stated_by`.

```python
knowledge.add_episodes(messages, user_ids=["8f3a01"], source="discord")
# days (first, last) is optional; search(..., episodes=False) leaves episodes out
knowledge.search_episodes("lava", days=(date(2026, 12, 19), date(2026, 12, 20)))
```

Episodes are never reconciled, so add each conversation only once. `forget_speaker` deletes every episode the person is in.

## Opinions

`OpinionBase` keeps what a bot thinks: of people, of what they say, and its own tastes. Give it a collection of its own.

```python
from grammory import OpinionBase

opinions = OpinionBase(client.create_collection(name="opinions"), KoboldClient("http://127.0.0.1:5001"))
# name is what the bot goes by in messages, feelings how it feels about people. Per window of
# 40 messages, one LLM call to go over what it thinks of the people there and one to form new opinions,
# then up to 2 for each that's close to a stored one.
opinions.form(messages, ["8f3a01"], "Miko", "You're blunt and sarcastic.", {"8f3a01": "You like alice."})
opinions.search("who's smart", about="8f3a01")   # about="" for anything that isn't a person
opinions.forget_person("8f3a01")
```

Opinions are never compared with facts, so they can't change what people said. Each is worded as the bot's ("Miko doesn't buy that alice is the best builder on the planet"). The bot only changes its mind when a conversation shows it was wrong, or a new opinion gives a reason the old one didn't have. Everyday talk and passing thoughts leave none.

Give `update_impression` a person's opinions to let them color the impression.

## Checking the prompt against a real model

Unit tests use fakes. To see what a real model makes of the extraction prompt, run the cases in `tools/llmcases.py` against a live KoboldCpp:

```bash
uv run python -m tools.promptcheck --url http://127.0.0.1:5001
```

With `--record`, the responses are saved to `tests/testdata/recordings.json`, and `tests/test_replay.py` then checks the parsing against them with no model running. Re-record after changing the prompt: replay cases whose prompt changed are skipped.

## Installation

<!-- TODO: add installation instructions -->

```bash
pip install git+https://github.com/ricer0ll/Grammory.git
```

## Requirements

- [KoboldCpp](https://github.com/LostRuins/koboldcpp) with GBNF grammar support enabled
- [ChromaDB](https://www.trychroma.com/)
- Python 3.14+

## Grammory vs. mem0ai

Both Grammory and [mem0ai](https://github.com/mem0ai/mem0) aim to give LLM applications a persistent, personalized memory layer, but they differ significantly in how they achieve reliable output and which models they support.

| | **Grammory** | **mem0ai** |
|---|---|---|
| Structured output method | GBNF grammar-constrained generation — guarantees valid JSON every time | Relies on the model's own instruction-following ability to produce valid JSON |
| Model compatibility | Works on **any** LLM, including small quantized local models | Effectively requires large, capable models (e.g., Claude, GPT-4/ChatGPT) to reliably follow JSON formatting instructions |
| Backend runtime | [KoboldCpp](https://github.com/LostRuins/koboldcpp) (with GBNF support) | Typically cloud-hosted large-model APIs |
| Vector store | ChromaDB | Configurable (varies by provider) |
| Local / offline use | Yes — designed for local inference | Limited, depends on model provider |

**The key difference:** mem0ai depends on large, instruction-tuned models to reliably return well-formed JSON, which means it's effectively limited to frontier models like Claude or ChatGPT. Grammory instead uses GBNF grammars to constrain generation at the token level, forcing valid JSON output regardless of model size. This means Grammory works consistently even on small, quantized models, as long as they're served through KoboldCpp with GBNF grammar support, making it viable for fully local, low-resource, or offline setups where mem0ai would struggle.