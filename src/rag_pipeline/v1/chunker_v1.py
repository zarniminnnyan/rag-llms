import uuid
from pathlib import Path
from typing import Any
from collections import defaultdict

from langchain_opendataloader_pdf import OpenDataLoaderPDFLoader
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import (

    RecursiveCharacterTextSplitter,  # Recursive & hierarchical chunking
    CharacterTextSplitter,  # Fixed size chunking
    
)
from langchain_experimental.text_splitter import SemanticChunker  # Semantic chunking
from configs.config import FILE_TYPES


class ChunkingStrategies:
    """Apply different chunking strategies based on document style."""

    @staticmethod
    def fixed_size_chunker(
        documents: list[Any],
        chunk_size: int,
        overlap_size: int
    ):
        """Split documents using fixed-size chunks."""

        text_splitter = CharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap_size,
            separator="\n"
        )

        return text_splitter.split_documents(documents)

    @staticmethod
    def hierarchical_chunker(
        documents: list[Any],
        parent_chunk_size: int,
        parent_overlap_size: int,
        child_overlap_size_percent: float
    ):
        """Split documents into parent and child chunks."""

        parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_chunk_size,
            chunk_overlap=parent_overlap_size,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )

        child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_chunk_size // 2,
            chunk_overlap=int((parent_chunk_size // 2) * child_overlap_size_percent),
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )

        parent_chunk_docs = parent_splitter.split_documents(documents)
        all_child_chunk_docs = []

        for parent_chunk in parent_chunk_docs:
            # Unique id so children can point back to their parent
            parent_chunk.metadata["id"] = str(uuid.uuid4().hex[:8])
            child_chunk_docs = child_splitter.split_documents([parent_chunk])

            for child_chunk in child_chunk_docs:
                # Children copy the parent's metadata, so drop the inherited id
                child_chunk.metadata.pop("id", None)
                child_chunk.metadata["parent_id"] = parent_chunk.metadata["id"]

            all_child_chunk_docs.extend(child_chunk_docs)

        return parent_chunk_docs, all_child_chunk_docs

    @staticmethod
    def recursive_chunker(
        documents: list[Any],
        chunk_size: int,
        overlap_size: int
    ):
        """Split documents recursively."""

        recursive_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap_size,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )

        return recursive_splitter.split_documents(documents)

    @staticmethod
    def semantic_chunker(
        documents: list[Any],
        breakpoint_amount: int
    ):
        """Split documents based on semantic similarity."""

        text_splitter = SemanticChunker(
            OpenAIEmbeddings(),
            breakpoint_threshold_type="percentile",
            breakpoint_threshold_amount=breakpoint_amount
        )

        return text_splitter.split_documents(documents)


class FileClassifier:
    @staticmethod
    def group_documents_by_metadata(
        documents: list[Any]
    ) -> dict[str, Document]:
        """Merge pages of the same source into one document."""

        grouped_docs = defaultdict(list)

        for doc in documents:
            doc_source = doc.metadata.get("source")

            if not doc_source:
                raise ValueError("metadata is missing")
            grouped_docs[doc_source].append(doc)

        docs_by_metadata = {}

        for source, pages in grouped_docs.items():
            docs_by_metadata[source] = Document(
                metadata=pages[0].metadata.copy(),
                page_content="\n\n".join(
                    page.page_content for page in pages
                )
            )

        return docs_by_metadata

    @staticmethod
    def choose_chunking_strategy(
        files: dict[str, list[str]],
        docs_by_metadata: dict
    ) -> dict[str, str]:
        """Return {source: strategy} for every source."""

        strategy_map = {
            "book": "hierarchical",
            "faq": "fixed_size",
            "technical_post": "semantic",
        }

        # Files not listed in FILE_TYPES fall back to recursive
        files_strategy = {source: "recursive" for source in docs_by_metadata}

        for file_type, file_names in files.items():
            for source in docs_by_metadata:
                # Compare by file name, since source may be a full path
                if Path(source).name in file_names:
                    files_strategy[source] = strategy_map.get(file_type, "recursive")

        return files_strategy


class LangchainProcessor:
    """Load and split documents using LangChain."""

    def __init__(
        self,
        chunk_size: int = 1000,
        overlap_size: int = 100,
    ):
        self.chunk_size = chunk_size
        self.overlap_size = overlap_size
        self.parent_chunk_size = 1024
        self.parent_overlap_size = 200
        self.child_overlap_percent = 0.2
        self.breakpoint_amount = 95

    def load_documents(
        self,
        doc_directory: str,
        file_type: str,
    ) -> list:
        """Load documents and convert them to LangChain Document objects."""

        all_documents = []

        document_directory = Path(doc_directory)
        documents_list = list(document_directory.glob(f"**/*.{file_type}"))

        print(f"Processing {len(documents_list)} {file_type} files")

        for doc in documents_list:
            loader = OpenDataLoaderPDFLoader(file_path=doc)
            documents = loader.load()
            all_documents.extend(documents)

        print(
            f"Converted {len(documents_list)} {file_type} files "
            f"into {len(all_documents)} LangChain document objects"
        )

        return all_documents

    def split_documents(
        self,
        documents: list[Any],
    ) -> dict:
        """
        Split documents into chunks,
        using a chunking strategy per source file.
        Returns {source: {"strategy": str, "chunks": ...}}
        """

        chunks = {}

        grouped_documents = FileClassifier.group_documents_by_metadata(documents)
        file_strategy = FileClassifier.choose_chunking_strategy(
            FILE_TYPES, grouped_documents
        )

        print(f"File strategies used: {file_strategy}")

        try:
            for source, strategy in file_strategy.items():
                doc = [grouped_documents[source]]

                if strategy == "hierarchical":
                    result = ChunkingStrategies.hierarchical_chunker(
                        doc,
                        self.parent_chunk_size,
                        self.parent_overlap_size,
                        self.child_overlap_percent
                    )
                elif strategy == "fixed_size":
                    result = ChunkingStrategies.fixed_size_chunker(
                        doc,
                        self.chunk_size,
                        self.overlap_size
                    )
                elif strategy == "semantic":
                    result = ChunkingStrategies.semantic_chunker(
                        doc,
                        self.breakpoint_amount
                    )
                else:
                    result = ChunkingStrategies.recursive_chunker(
                        doc,
                        self.chunk_size,
                        self.overlap_size
                    )

                # Keyed by source so same-strategy files don't overwrite each other
                chunks[source] = {"strategy": strategy, "chunks": result}

        except (ValueError, RuntimeError) as e:
            raise Exception(f"Cannot proceed due to {e}") from e

        if not chunks:
            raise ValueError("Failed to split documents.")

        print(f"Split {len(grouped_documents)} documents into chunks")
        return chunks