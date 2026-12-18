from ragas.llms import LangchainLLMWrapper
from langchain_openai import ChatOpenAI
from ragas.embeddings import OpenAIEmbeddings

from langchain_core.documents import Document
from ragas.testset.graph import Node, NodeType
from ragas.testset.graph import KnowledgeGraph
from ragas.testset.transforms import default_transforms, apply_transforms
from ragas.testset.synthesizers import default_query_distribution
from ragas.testset import TestsetGenerator




import openai
import os

Openai_key=os.environ["OPENAI_API_KEY"]
openai_client = openai.OpenAI(api_key=Openai_key)

class GenerateTestset: 

    """For Generating the Groundtruth dataset"""

    def __init__(self,openai_model_name:str):
        self.generator_llm = LangchainLLMWrapper(ChatOpenAI(model=openai_model_name))
        self.generator_embeddings = OpenAIEmbeddings(client=openai_client)


    def build_knowledge_nodes(self,docs:list[Document]): 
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

    def build_relationship(self,docs:list[Document]):

        """Build the node relationship to generate meaningful questions and testsets"""
        rel_kg=self.build_knowledge_nodes(docs=docs)
        print("Building kg . . . \n")
        
        
        trans = default_transforms(
            documents=docs, 
            llm=self.generator_llm,
            embedding_model=self.generator_embeddings
            )
        print(f"Choosen transforms: {trans}\n")
        apply_transforms(rel_kg, trans)
        return rel_kg

    def generate_testset(self,docs:[Document],testset_size:int):  

        rel_knowledge_graph=self.build_relationship(docs)
        #set default distribution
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
        return testset.to_pandas()



    




