from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from transformers import AutoTokenizer

from docling_core.transforms.chunker.hierarchical_chunker import (
    ChunkingDocSerializer,
    ChunkingSerializerProvider,
)
from docling_core.transforms.serializer.markdown import MarkdownTableSerializer

from v2.docling_ocr import V2DocumentProcessor


class MarkdownTables(ChunkingSerializerProvider):
        """
        Convert Docling tables into markdown format so row-column
        relationships are preserved during chunking and embedding.
        """
        def get_serializer(self, doc):
             return ChunkingDocSerializer(
                   doc=doc,
                   table_serializer=MarkdownTableSerializer()
                     )


class V2Chunker:

    def __init__(self):
        """Chunk the docling processed documents"""

        self.tokenizer = HuggingFaceTokenizer(
             tokenizer=AutoTokenizer.from_pretrained(
                 "sentence-transformers/all-MiniLM-L6-v2"
                 ),
             max_tokens=254
            )

    def chunk_documents(
              self,
              docs_path:str,
              file_type:str,
              extract_image:bool=False
              ):

        """Chunk DoclingDocuments"""
        chunker = HybridChunker(
             tokenizer=self.tokenizer,
             serializer_provider=MarkdownTables()
             )

        document_processor=V2DocumentProcessor()

        for _,doc in document_processor.convert_documents(
             docs_path,
             file_type,
             extract_images=extract_image ):
            
            for chunk in chunker.chunk(doc):
                
                # Add document context (headings, hierarchy, table context)
                # to improve retrieval before embedding

                text= chunker.contextualize(chunk) 
                #page number
                pages = sorted(
                    {
                        p.page_no for item in chunk.meta.doc_items for p in item.prov
                        }
                        )

                print(f"context: {text}\n")
                print(f"Page: {pages}\n")


if __name__ == "__main__":
    chunker = V2Chunker()
    chunker.chunk_documents(r"../../docs/scan","jpg",extract_image=True)
    
    
     