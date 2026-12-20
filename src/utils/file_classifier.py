from configs.config import STRATEGY_MAP
from pathlib import Path
from typing import Any
from collections import defaultdict
from langchain_core.documents import Document

class FileClassifier:

    """Helper function for choosing chunking strategies. Applied to Version 1 and Version 2"""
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


        # Files not listed in FILE_TYPES fall back to recursive
        files_strategy = {source: "recursive" for source in docs_by_metadata}

        for file_type, file_names in files.items():
            for source in docs_by_metadata:
                # Compare by file name, since source may be a full path
                if Path(source).name in file_names:
                    files_strategy[source] = STRATEGY_MAP.get(file_type, "recursive")

        return files_strategy