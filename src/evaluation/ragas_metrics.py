from openai import AsyncOpenAI
from ragas.embeddings.base import embedding_factory
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    Faithfulness
    )

from configs.config import require_env

client = AsyncOpenAI(
    api_key=require_env("OPENAI_API_KEY"),
    timeout=120.0,
    max_retries=3,
    )
llm = llm_factory("gpt-4o-mini",
                   client=client,
                   max_tokens=2048
                   )


async def ragas_faithfulness(
        query: str,
        response: str, 
        context: list[dict]
        ):
    retrieved_context = [item["document"] for item in context]
    scorer = Faithfulness(llm=llm)
    result = await scorer.ascore(
        user_input=query,
        response=response,
        retrieved_contexts=retrieved_context,
    )
    return result.value


async def ragas_answer_relevancy(
        query: str, 
        response: str
        ):
    embeddings = embedding_factory(
        "openai",
        model="text-embedding-3-small",
        client=client,
    )
    scorer = AnswerRelevancy(
        llm=llm, 
        embeddings=embeddings
        )
    result = await scorer.ascore(
        user_input=query, 
        response=response
        )
    
    return result.value
