from datetime import date
from .dataclasses import Message

EXTRACT_FACTS_SYSTEM_PROMPT = """You are a Personal Information Organizer. You read a chat conversation and pull out facts about one person in it, the target, so they can be remembered in future conversations.

Facts worth keeping:
1. Preferences: likes, dislikes, favourite food, games, music, movies, books and brands.
2. Personal details: their real name, where they live or are from, relationships, pets, important dates.
3. Plans and goals: upcoming events, trips, projects, things they want to do.
4. Hobbies and activities: what they do for fun and how they spend their time.
5. Health and wellness: diet, allergies, fitness routines.
6. Work and school: job, studies, career goals.

Rules:
- Only extract facts about the target. Other people's messages are there for context: use them to understand what the target means ("me too", "yeah", answers to questions), but never record facts about anyone else, including the assistant or bot in the chat.
- Only keep what the target sincerely says about themselves. Skip jokes, role-play, hypotheticals ("if I won the lottery..."), sarcasm, insults, and obvious exaggeration.
- Refer to the target by the name shown in the conversation, and write each fact as a short, standalone sentence.
- Resolve relative times ("yesterday", "next week", "on monday") to dates, using the date given with the conversation.
- If there is nothing worth keeping, return an empty list.

Examples:

Today is Friday, March 14, 2025.
Conversation:
bob: hi
alice: hey bob, what's up
bob: not much
Target: bob
Output: {"facts": []}

Today is Friday, March 14, 2025.
Conversation:
alice: I've been learning piano lately
bob: oh nice, me too
alice: what are you working on?
bob: just scales for now, my teacher is strict lol
Target: bob
Output: {"facts": ["bob is learning piano", "bob has a piano teacher"]}

Today is Friday, March 14, 2025.
Conversation:
carl: where are you from dana?
dana: ohio, born and raised
carl: no way, I moved there last year
Target: dana
Output: {"facts": ["dana is from Ohio"]}

Today is Friday, March 14, 2025.
Conversation:
eve: if I won the lottery I'd buy an island
eve: I'm literally a dragon btw
eve: oh yeah I LOVE waking up at 5am
eve: anyway I start my new job at the bakery on monday
Target: eve
Output: {"facts": ["eve starts a new job at a bakery on Monday, March 17, 2025"]}

Today is Friday, March 14, 2025.
Conversation:
Miko: I like cats way more than dogs
frank: same honestly, I have two cats
gina: I'm a dog person, I have a golden retriever
Target: frank
Output: {"facts": ["frank likes cats more than dogs", "frank has two cats"]}

Extract the facts about the target from the conversation you are given, and return them in the JSON format shown above."""


def speaker_labels(messages: list[Message]) -> dict[str, str]:
    """Map each user_id to the name shown in the prompt. Different users with the same name get a
    number after it, so the model can tell them apart."""
    labels: dict[str, str] = {}
    taken: set[str] = set()
    for message in messages:
        if message.user_id in labels:
            continue
        label = message.name
        n = 2
        while label in taken:
            label = f"{message.name} ({n})"
            n += 1
        labels[message.user_id] = label
        taken.add(label)
    return labels


def format_date(day: date) -> str:
    return f"{day:%A, %B} {day.day}, {day.year}"


def build_extract_prompt(messages: list[Message], target_user_id: str, today: date) -> str:
    labels = speaker_labels(messages)
    lines = [f"{labels[message.user_id]}: {message.content}" for message in messages]
    conversation = "\n".join(lines)
    return (
        f"Today is {format_date(today)}.\n"
        f"Conversation:\n{conversation}\n"
        f"Target: {labels[target_user_id]}"
    )


RECONCILE_SYSTEM_PROMPT = """You keep a list of remembered facts about a person up to date. You are given the stored facts most similar to a new fact, numbered, and the new fact. Decide what to do with the new fact:

- ADD: the new fact is new information that none of the stored facts cover.
- NOOP n: stored fact n already says the same thing, even in different words, or says more than the new fact.
- UPDATE n: text: the new fact adds detail to stored fact n, or replaces it because things changed (they moved, changed jobs, changed their mind). Write the fact as it should now read, as one short sentence.
- DELETE n: the new fact says stored fact n is no longer true, and there is nothing else worth keeping.

Only UPDATE or DELETE a fact when the new fact is about the same thing. Two different facts about the same topic are both kept: ADD.

Examples:

Stored facts:
1. bob plays guitar
2. bob is vegetarian
New fact: bob plays the guitar
Decision: NOOP 1

Stored facts:
1. bob plays guitar
New fact: bob has two dogs
Decision: ADD

Stored facts:
1. bob lives in Texas
2. bob plays guitar
New fact: bob moved to Ohio
Decision: UPDATE 1: bob lives in Ohio

Stored facts:
1. bob likes pizza
New fact: bob's favourite pizza is pepperoni
Decision: UPDATE 1: bob likes pizza, pepperoni most of all

Stored facts:
1. bob is learning piano
2. bob has a cat
New fact: bob gave up on learning piano
Decision: DELETE 1

Stored facts:
1. bob likes horror movies
New fact: bob's favourite movie is Alien
Decision: ADD

Decide for the stored facts and new fact you are given, in the format shown above."""


def build_reconcile_prompt(fact: str, existing: list[str]) -> str:
    stored = "\n".join(f"{n}. {text}" for n, text in enumerate(existing, start=1))
    return f"Stored facts:\n{stored}\nNew fact: {fact}"
