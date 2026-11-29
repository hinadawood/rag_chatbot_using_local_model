"""ChromaDB access, shared by ingest and retrieval."""
import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings as ChromaSettings

from .config import Settings


def _client(settings: Settings) -> chromadb.ClientAPI:
    return chromadb.PersistentClient(
        path=str(settings.chroma_path),
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def get_collection(settings: Settings) -> Collection:
    # cosine distance matches how nomic embeddings are compared
    return _client(settings).get_or_create_collection(
        settings.collection_name, metadata={"hnsw:space": "cosine"}
    )


def reset_collection(settings: Settings) -> Collection:
    """Drop and recreate the collection so a re-ingest never leaves stale chunks."""
    client = _client(settings)
    try:
        client.delete_collection(settings.collection_name)
    except Exception:  # collection did not exist yet
        pass
    return client.create_collection(
        settings.collection_name, metadata={"hnsw:space": "cosine"}
    )
