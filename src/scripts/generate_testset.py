from ragas.llms import LangchainLLMWrapper
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings

from langchain_core.documents import Document
from ragas.testset.graph import Node, NodeType
from ragas.testset.graph import KnowledgeGraph
from ragas.testset.transforms import default_transforms, apply_transforms
from ragas.testset.synthesizers import default_query_distribution
from ragas.testset import TestsetGenerator
from pathlib import Path 
from utils.helper_utils import documents_processor
from ragas.run_config import RunConfig

import openai
import os
import argparse 


Openai_key=os.environ["OPENAI_API_KEY"]
openai_client = openai.OpenAI(api_key=Openai_key)

class GenerateTestset: 

    """For Generating the Groundtruth dataset"""

    def __init__(
            self,
            openai_model_name:str
            ):
        self.generator_llm = LangchainLLMWrapper(ChatOpenAI(model=openai_model_name))
        self.generator_embeddings = OpenAIEmbeddings(model="text-embedding-3-small"
)


    def build_knowledge_nodes(
            self,
            docs:list[Document]
            ): 
        """To build knowledge Graph with nodes"""
        #call knowlegde graph 
        kg = KnowledgeGraph()

        for doc in docs:
            kg.nodes.append(
                Node(
                    type=NodeType.DOCUMENT,
                    properties={
                        "page_content": doc.page_content,
                        "document_metadata": doc.metadata,
                    },
                )
            )

        return kg 

    def build_relationship(
            self,
            docs:list[Document]
            ):

        """Build the node relationship to generate meaningful questions and testsets"""
        rel_kg=self.build_knowledge_nodes(docs=docs)
        print("Building kg . . . \n")
        
        
        trans = default_transforms(
            documents=docs, 
            llm=self.generator_llm,
            embedding_model=self.generator_embeddings
            )
        print(f"Choosen transforms: {trans}\n")
        apply_transforms(
          rel_kg,
          trans,
          run_config=RunConfig(timeout=180)
          )
        return rel_kg

    def generate_testset(
            self,
            docs:list[Document],
            testset_size:int,
            testset_store_path:str
            ):  
        """Generate testset with RAGAS"""

        #create jsonl file path to store testsets
        Path(testset_store_path).mkdir(parents=True,exist_ok=True)
        rel_knowledge_graph=self.build_relationship(docs)
        #set default distribution for query scenarios
        query_distribution = default_query_distribution(self.generator_llm)

        #generate the testset 
        generator = TestsetGenerator(

             llm=self.generator_llm,
             embedding_model=self.generator_embeddings, 
             knowledge_graph=rel_knowledge_graph

             )


        testset = generator.generate(
            testset_size=testset_size, 
            query_distribution=query_distribution
            )
        return testset.to_pandas().to_json(
            f"{testset_store_path}/testset.jsonl",
            orient="records",
            lines=True,
            force_ascii=False
            )


def configure_params():
    """ Arguments Configurations """
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--V",
        type=int,
        choices=[1, 2],
        required=True,
        help="Choose version"
    )

    parser.add_argument(
        "--testset_path",
        type=str,
        required=True,
        help="Define testset path"
    )

    parser.add_argument(
        "--doc_path",
        type=str,
        required=True,
        help="Documents to chunk path"
    )

    parser.add_argument(
        "--chunk_size",
        type=int,
        default=512,
        help="Chunk size for BM25 or ChromaDB VectorStore"
    )
    parser.add_argument(
            "--testset_size",
            type=int,
            default=10,
            help="Testset size for RAGAS test data"
        )

    parser.add_argument(
        "--overlap_size",
        type=int,
        default=100,
        help="Overlap size for BM25 or ChromaDB VectorStore"
    )

    return parser.parse_args()

if __name__=="__main__":
    args=configure_params()
    chunks=documents_processor(
                rag_version=args.V,
                doc_path=args.doc_path,
                chunk_size=args.chunk_size,
                overlap_size=args.overlap_size
            )
    
    testset_generator=GenerateTestset(openai_model_name="gpt-4o")
    testset_generator.generate_testset(
        docs=chunks,
        testset_size=args.testset_size,
        testset_store_path=args.testset_path
        )


    




