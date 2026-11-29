from pathlib import Path
from typing import Any
from langchain_opendataloader_pdf import OpenDataLoaderPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


class LangchainProcessor:
    """Load and split documents using LangChain."""

    def __init__(
        self,
        chunk_size: int = 1000,
        overlap_size: int = 100,
    ):
        self.chunk_size = chunk_size
        self.overlap_size = overlap_size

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
    ) -> list:
        """Split documents into chunks."""

        print(
            f"----------chunk size & overlap size info----\n\n"
            f"Used chunk size:{self.chunk_size}\n"
            f"Used overlap size:{self.overlap_size}\n\n"
            )
        
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.overlap_size,
            length_function=len,
            separators=["\n\n", "\n", " ", ""],
        )

        chunk_docs = splitter.split_documents(documents)

        if not chunk_docs:
            raise ValueError("Failed to split documents.")

        print(
            f"Split {len(documents)} documents into "
            f"{len(chunk_docs)} chunks"
        )
        return chunk_docs