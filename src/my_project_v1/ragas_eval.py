from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.embeddings.base import embedding_factory
from ragas.metrics.collections import Faithfulness,AnswerRelevancy
from typing import Any 

# Setup LLM
client = AsyncOpenAI(
    api_key=""
    )
llm = llm_factory("gpt-4o-mini", client=client)



async def ragas_faithfulness(
        query:str,
        response:str,
        context:list[dict[str,Any]]
        ):
    #get retrieved context as list of texts 
    retrieved_context=[re_context["document"] for re_context in context]
    # Create metric
    scorer = Faithfulness(llm=llm)
    # Evaluate
    result = await scorer.ascore(
        user_input=query,
        response=response,
        retrieved_contexts=retrieved_context
        )
    print(f"Faithfulness Score: {result.value}")

    return result.value



async def ragas_answer_relevancy(
        query:str,
        response:str
        ):
    #Create embedding
    embeddings = embedding_factory(
        "openai", 
        model="text-embedding-3-small", 
        client=client
        )
    # Create metric
    scorer = AnswerRelevancy(
        llm=llm, 
        embeddings=embeddings
        )
    # Evaluate
    result = await scorer.ascore(
        user_input=query,
        response=response
        )
    
    print(f"Answer Relevancy Score: {result.value}")

    return result.value