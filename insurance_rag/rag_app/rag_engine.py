from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from .document_loader import load_document
from .ollama_client import OllamaClient
from .ontology_engine import OntologyEngine
from .vector_store import VectorStore

ProgressCallback = Callable[[str], None]
ONTOLOGY_SOURCE_PREFIX = "__ONTOLOGY__::"


class RagEngine:
    def __init__(self, db_path: str | Path, config: dict[str, Any]):
        self.store = VectorStore(db_path)
        self.config = config
        self.client = OllamaClient(config.get("ollama_url", "http://localhost:11434"))

    def _embed_in_batches(
        self, items: list[dict[str, Any]], model: str, progress: ProgressCallback | None = None
    ) -> list[list[float]]:
        vectors: list[list[float]] = []
        batch_size = 24
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            vectors.extend(self.client.embed([item["text"] for item in batch], model))
            if progress:
                progress(f"Creating embeddings: {min(start + len(batch), len(items))}/{len(items)} chunks")
        return vectors

    def index_knowledge_base(self, progress: ProgressCallback | None = None) -> dict[str, Any]:
        embedding_model = str(self.config["embedding_model"]).strip()
        chunk_size = int(self.config.get("chunk_size", 1100))
        overlap = int(self.config.get("chunk_overlap", 160))
        indexed_documents = 0
        document_chunks = 0
        warnings: list[str] = []

        sources = self.store.list_sources(kind="document")
        if not sources:
            if progress:
                progress("No documents selected. The ontology will still be indexed.")

        for source_item in sources:
            source = source_item["source"]
            if progress:
                progress(f"Reading document: {Path(source).name}")
            try:
                items = load_document(source, chunk_size, overlap)
                vectors = self._embed_in_batches(items, embedding_model, progress)
                count = self.store.replace_source(source, "document", items, vectors, embedding_model)
                indexed_documents += 1
                document_chunks += count
            except Exception as exc:
                warnings.append(f"{Path(source).name}: {exc}")

        ontology_path = Path(str(self.config.get("ontology_path", ""))).expanduser()
        ontology_chunks = 0
        if ontology_path.exists():
            if progress:
                progress(f"Reading ontology: {ontology_path.name}")
            engine = OntologyEngine(ontology_path)
            ontology_items = engine.build_entries()
            vectors = self._embed_in_batches(ontology_items, embedding_model, progress)
            ontology_source = ONTOLOGY_SOURCE_PREFIX + str(ontology_path.resolve())
            ontology_chunks = self.store.replace_source(
                ontology_source, "ontology", ontology_items, vectors, embedding_model
            )
            for old in self.store.list_sources(kind="ontology"):
                if old["source"] != ontology_source:
                    self.store.remove_source(old["source"])
        else:
            warnings.append(f"Ontology file not found: {ontology_path}")

        if progress:
            progress("Knowledge-base indexing finished.")
        return {
            "documents_indexed": indexed_documents,
            "document_chunks": document_chunks,
            "ontology_chunks": ontology_chunks,
            "warnings": warnings,
            "total_chunks": self.store.count_chunks(),
        }

    def ask(
        self,
        question: str,
        mode: str = "Extended reasoning",
        history: list[dict[str, str]] | None = None,
        progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        question = question.strip()
        if not question:
            raise ValueError("Please enter a question.")
        embedding_model = str(self.config["embedding_model"]).strip()
        chat_model = str(self.config["chat_model"]).strip()
        if self.store.count_chunks() == 0:
            raise RuntimeError("The knowledge base is empty. Add documents and index the knowledge base first.")
        if progress:
            progress("Searching documents and ontology...")
        query_vector = self.client.embed([question], embedding_model)[0]
        retrieved = self.store.search(query_vector, embedding_model, limit=max(16, int(self.config.get("top_k", 8)) * 3))
        doc_hits = [item for item in retrieved if item["kind"] == "document"][:6]
        ontology_hits = [item for item in retrieved if item["kind"] == "ontology"][:5]

        context_blocks: list[str] = []
        source_cards: list[dict[str, Any]] = []
        source_number = 1
        for item in doc_hits:
            source_id = f"D{source_number}"
            source_number += 1
            filename = Path(item["source"]).name
            page = item["metadata"].get("page")
            location = f", page {page}" if page else ""
            context_blocks.append(
                f"[{source_id}] DOCUMENT: {filename}{location}\n{item['text']}"
            )
            source_cards.append(
                {"id": source_id, "kind": "Document", "name": filename + location,
                 "score": item["score"], "preview": item["text"][:240]}
            )

        ontology_seeds: list[str] = []
        for number, item in enumerate(ontology_hits, start=1):
            source_id = f"O{number}"
            context_blocks.append(f"[{source_id}] ONTOLOGY ENTITY\n{item['text']}")
            entity_uri = item["metadata"].get("entity_uri")
            if entity_uri:
                ontology_seeds.append(entity_uri)
            source_cards.append(
                {"id": source_id, "kind": "Ontology entity", "name": item["metadata"].get("entity_name", "Ontology"),
                 "score": item["score"], "preview": item["text"][:240]}
            )

        ontology_path = Path(str(self.config.get("ontology_path", ""))).expanduser()
        if ontology_path.exists() and ontology_seeds:
            if progress:
                progress("Expanding related ontology relationships...")
            ontology_engine = OntologyEngine(ontology_path)
            graph_facts = ontology_engine.context_for_seeds(ontology_seeds, max_facts=36)
            if graph_facts:
                graph_text = []
                for number, fact in enumerate(graph_facts, start=1):
                    source_id = f"G{number}"
                    graph_text.append(f"[{source_id}] {fact}")
                    source_cards.append(
                        {"id": source_id, "kind": "Ontology graph fact", "name": fact,
                         "score": None, "preview": fact}
                    )
                context_blocks.append("RELATED ONTOLOGY GRAPH FACTS\n" + "\n".join(graph_text))

        if not context_blocks:
            context_blocks.append("No matching document or ontology passages were retrieved.")

        if mode == "Source-grounded only":
            policy = (
                "Answer only using the supplied document and ontology context. You may perform logical reasoning "
                "over those facts, but do not use general pretrained world knowledge to fill missing details. "
                "If the context does not support an answer, say that the knowledge base does not contain enough information."
            )
        else:
            policy = (
                "Use the supplied documents and ontology as the primary evidence. You MAY also use your pretrained "
                "general knowledge and reasoning to explain concepts or reach a plausible deduction beyond the files. "
                "Whenever you do this, explicitly label it as 'Model knowledge / inference (not found in the sources)'. "
                "Never present model knowledge as though it came from a document or ontology. If an answer depends on "
                "a fact not established by the sources, clearly state that it is an assumption or general explanation."
            )

        system_prompt = f"""You are a private, locally running Retrieval-Augmented Generation assistant.
{policy}

Rules:
- Answer in the same language as the user's question.
- Use only the context below for claims about the specific insurance-pyramid example.
- Cite factual statements from documents with [D1], [D2], etc.
- Cite ontology entities with [O1], [O2], etc., and ontology graph facts with [G1], [G2], etc.
- Do not invent citations or refer to IDs that are not in the context.
- Distinguish an explicit ontology assertion from a logical inference where relevant.
- If sources disagree, point out the conflict instead of silently choosing one.
- Be direct and explain the reasoning in understandable steps when the user asks how something follows.
- Do not claim that you searched the live internet; this application is offline apart from the local Ollama endpoint.

Format your answer with these headings:
## Answer
## Evidence from documents
## Evidence from the ontology
## Reasoning and model knowledge
## Limitations
For unused evidence categories, write 'No relevant evidence retrieved.' Keep the sections concise but useful."""

        conversation = (history or [])[-6:]
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(
            {"role": item["role"], "content": item["content"]}
            for item in conversation
            if item.get("role") in {"user", "assistant"}
        )
        user_prompt = (
            "RETRIEVED CONTEXT\n\n" + "\n\n".join(context_blocks)
            + "\n\nUSER QUESTION\n" + question
        )
        messages.append({"role": "user", "content": user_prompt})
        if progress:
            progress(f"Generating answer with local model: {chat_model}")
        answer = self.client.chat(chat_model, messages)
        if not answer:
            raise RuntimeError("The local model returned an empty answer.")
        return {"answer": answer, "sources": source_cards, "mode": mode, "model": chat_model}
