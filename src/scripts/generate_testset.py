import argparse
import os
from pathlib import Path

import httpx
import openai
from langchain_core.documents import Document
from ragas.embeddings import OpenAIEmbeddings as RagasOpenAIEmbeddings
from ragas.llms import llm_factory
from ragas.run_config import RunConfig
from ragas.testset import TestsetGenerator
from ragas.testset.graph import KnowledgeGraph, Node, NodeType
from ragas.testset.synthesizers import default_query_distribution
from ragas.testset.transforms import apply_transforms, default_transforms_for_prechunked
from ragas.testset.transforms import CustomNodeFilter

from utils.helper_utils import documents_processor,chunks_filter_for_testset



class GenerateTestset:
    """For Generating the Groundtruth dataset"""

    def __init__(self, openai_model_name: str):
        # Disable keep-alive connection pooling so stale connections don't carry across closed event loops
        http_client = openai.DefaultAsyncHttpxClient(
            limits=httpx.Limits(max_keepalive_connections=0)
        )
        async_client = openai.AsyncOpenAI(
            api_key=os.environ["OPENAI_API_KEY"],
            http_client=http_client,
            timeout=180,   
            max_retries=5,  
        )

        self.generator_llm = llm_factory(openai_model_name, client=async_client)
        self.generator_embeddings = RagasOpenAIEmbeddings(
            model="text-embedding-3-small",
            client=async_client,
        )
        self.run_config = RunConfig(
            max_workers=4,
            timeout=180,
            max_wait=60,
            max_retries=5
            )

    def build_knowledge_nodes(self, docs: list[Document]) -> KnowledgeGraph:
        """To build KnowledgeGraph with pre-chunked nodes"""
        kg = KnowledgeGraph()

        for doc in docs:
            if doc.page_content and doc.page_content.strip():
                kg.nodes.append(
                    Node(
                        type=NodeType.CHUNK,
                        properties={
                            "page_content": doc.page_content,
                            "document_metadata": doc.metadata,
                        },
                    )
                )

        return kg

    def build_relationship(self, docs: list[Document]) -> KnowledgeGraph:
        """Build the node relationships to generate meaningful questions and testsets"""
        rel_kg = self.build_knowledge_nodes(docs=docs)
        print(f"Building kg with {len(rel_kg.nodes)} chunks . . . \n")

        # Apply transforms to pre-chunked nodes directly
        trans = default_transforms_for_prechunked(
            llm=self.generator_llm,
            embedding_model=self.generator_embeddings,
        )

        #remove CustomNodeFilter 
        transform = [
            t for t in trans
            if not isinstance(t, CustomNodeFilter)
        ]
        try:
            apply_transforms(
                rel_kg,
                transform,
                run_config=self.run_config
                )
        except Exception as e:
            print(f"\nError type: {type(e).__name__}")
            print(f"Error message: {e}")
            raise  # Stop execution instead of passing an incomplete graph downstream

        return rel_kg

    def generate_testset(
        self,
        docs: list[Document],
        min_words:int,
        testset_size: int,
        testset_store_path: str,
    ):
        """Generate testset with RAGAS"""
        Path(testset_store_path).mkdir(parents=True, exist_ok=True)

        #filtered prechunks 
        filtered_chunks=chunks_filter_for_testset(docs,min_words)
        #build the relationship 
        rel_knowledge_graph = self.build_relationship(filtered_chunks)

        # Save the enriched graph to inspect or reuse later
        rel_knowledge_graph.save(f"{testset_store_path}/knowledge_graph.json")

        query_distribution = default_query_distribution(self.generator_llm)

        generator = TestsetGenerator(
            llm=self.generator_llm,
            embedding_model=self.generator_embeddings,
            knowledge_graph=rel_knowledge_graph,
        )

        testset = generator.generate(
            testset_size=testset_size,
            query_distribution=query_distribution,
            run_config=self.run_config,
        )
        return testset.to_pandas().to_json(
            f"{testset_store_path}/testset.jsonl",
            orient="records",
            lines=True,
            force_ascii=False,
        )


def configure_params():
    """Arguments Configurations"""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--V",
        type=int,
        choices=[1, 2],
        required=True,
        help="Choose version",
    )

    parser.add_argument(
        "--testset_path",
        type=str,
        required=True,
        help="Define testset path. Recommended to define seperate testset path for V1 and V2",
    )

    parser.add_argument(
        "--doc_path",
        type=str,
        required=True,
        help="Documents to chunk path",
    )

    parser.add_argument(
        "--chunk_size",
        type=int,
        default=512,
        help="Chunk size for BM25 or ChromaDB VectorStore",
    )
    parser.add_argument(
                "--min_words",
                type=int,
                default=50,
                help="Words count for filtering chunks",
            )

    parser.add_argument(
        "--testset_size",
        type=int,
        default=10,
        help="Testset size for RAGAS test data",
    )

    parser.add_argument(
        "--overlap_size",
        type=int,
        default=100,
        help="Overlap size for BM25 or ChromaDB VectorStore",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = configure_params()
    chunks = documents_processor(
        rag_version=args.V,
        doc_path=args.doc_path,
        chunk_size=args.chunk_size,
        overlap_size=args.overlap_size,
    )

    testset_generator = GenerateTestset(openai_model_name="gpt-4o")
    testset_generator.generate_testset(
        docs=chunks,
        min_words=args.min_words,
        testset_size=args.testset_size,
        testset_store_path=args.testset_path,
    )
