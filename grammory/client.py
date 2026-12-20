import uuid
from datetime import datetime

import chromadb

from .dataclasses import Memory, Message, SearchResults
from .kobold import KoboldInterface

DEFAULT_WINDOW_SIZE = 40


class Grammory:
    def __init__(
        self,
        collection: chromadb.Collection,
        kobold_client: KoboldInterface,
        window_size: int = DEFAULT_WINDOW_SIZE,
    ):
        if window_size < 1:
            raise ValueError("window_size must be at least 1")
        self.collection = collection
        self.kobold_client = kobold_client
        self.window_size = window_size

    def add_user_fact(
        self, messages: list[Message], user_ids: list[str] | None = None
    ) -> dict[str, list[str]]:
        """Learn facts about the people in a conversation and store them.

        messages is the conversation in order, with every speaker in it: the other messages give
        each person's words their meaning. It's read in windows of window_size messages, with one
        kobold call per target user who speaks in a window.

        user_ids are the people to learn about, by default everyone who speaks. Pass only the
        people to skip an assistant or bot that takes part in the conversation.

        Returns the facts stored, by user_id. Raises KoboldError if kobold fails, and stores
        nothing in that case, so the same batch can be retried.
        """
        if user_ids is None:
            user_ids = [message.user_id for message in messages]
        targets = list(dict.fromkeys(user_ids))

        learned: dict[str, list[str]] = {}
        for start in range(0, len(messages), self.window_size):
            window = messages[start : start + self.window_size]
            speakers = {message.user_id for message in window}
            for user_id in targets:
                if user_id not in speakers:
                    continue
                facts = self.kobold_client.extract_facts(window, user_id)
                if facts:
                    learned.setdefault(user_id, []).extend(facts)

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict] = []
        created_at = str(datetime.now())
        for user_id, facts in learned.items():
            for fact in facts:
                ids.append(str(uuid.uuid7()))
                documents.append(fact)
                metadatas.append({"user_id": user_id, "created_at": created_at})

        if ids:
            self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        return learned

    def search(self, query: str, filters: dict[str, str] | None = None, n_results: int = 3) -> SearchResults:
        search_result_list: list[Memory] = []

        result = self.collection.query(
            query_texts=query,
            where=filters,
            n_results=n_results
        )

        for ids, documents, metadatas, distances in zip(result["ids"], result["documents"], result["metadatas"], result["distances"]):
            for id, document, metadata, distance in zip(ids, documents, metadatas, distances):
                search_result_list.append(Memory(
                    id=id,
                    user_id=metadata.get("user_id", ""),
                    memory=document,
                    created_at=metadata.get("created_at", ""),
                    distance=distance
                ))

        return SearchResults(results=search_result_list)
