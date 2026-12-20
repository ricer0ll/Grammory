from dataclasses import dataclass
from datetime import datetime


@dataclass
class Message:
    """One chat message.

    user_id is only used to store facts against; the LLM never sees it. name is how the speaker
    appears in the prompt. sent_at, when given, is used to resolve relative times ("yesterday").
    """

    user_id: str
    name: str
    content: str
    sent_at: datetime | None = None
