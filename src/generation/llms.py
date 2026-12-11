from openai import AsyncOpenAI

from configs.config import require_env
from configs.config import MODEL_NAME

from typing import Any 
import json 

client = AsyncOpenAI(
    api_key=require_env("OPENAI_API_KEY")
    )


async def generate(
        model_name: str,
        prompt: str,
        query: str
        ):
    response = await client.responses.create(
        model=model_name,
        input=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": query},
        ],
        max_output_tokens=2000,
    )
    return response.output_text


async def generate_ndcg_relevance(
    results: list[dict[str, Any]],
    query: str,
    k: int,
):
    prompt = f"""
Rate each document's relevance to the query.

Documents: {results}

Scores:
3 = Highly relevant
2 = Relevant
1 = Partially relevant
0 = Irrelevant

Judge semantic relevance, not keywords or retrieval rank.
Preserve document order and return exactly {k} scores.

Return ONLY JSON:
{{"relevance_scores": [0, 3, 1, 2]}}
"""

    relevance_scores = await generate(
        model_name=MODEL_NAME,
        prompt=prompt,
        query=query,
    )

    if isinstance(relevance_scores, str):
        relevance_scores = json.loads(relevance_scores)

    return relevance_scores


def build_context_prompt(context: list[dict[str, Any]]) -> str:
    return f"""
You are an AI smart assistant which answers the query of user based on the returned context below.
Answer the query by relying on the provided context precisely.
Don't provide external knowledge outside the context.
If you don't know the answer, you say so. 
The conversation flow must be friendly.
Use 200 words of answer for one query.
Use different output each time for the same query.

Context:
{context}
"""

async def query_processor(query:str) -> str:
    query_prompt= f""" 
        Rewrite the user's query for retrieval.

        Instructions:
        - Correct spelling and grammar mistakes.
        - Preserve the exact meaning, intent, and scope of the original query.
        - Keep important keywords from the original query.
        - Do not infer missing context or assume what the user might be referring to.
        - Add a small number of highly relevant synonyms, alternative terms, abbreviations, or domain-specific terminology.
        - Favor terms likely to appear in documents.
        - Avoid adding unrelated concepts or excessive wording.
        - Produce a single retrieval-optimized query.
        - Return only the rewritten query.

        Examples:

        Query: what is attension in transformers
        Output: attention mechanism in transformers, self-attention, transformer neural networks

        Query: dont outshine the master
        Output: never outshine the master, Law 1 from The 48 Laws of Power, authority and power dynamics

        Query: heart attack symptoms
        Output: heart attack symptoms, myocardial infarction signs, chest pain, cardiac emergency symptoms

        Query: funny space movie
        Output: funny space movie, comedy science fiction film, humorous space adventure
    """

    processed_query=await generate(
        MODEL_NAME,
        prompt=query_prompt,
        query=query
        )
    return processed_query

async def generate_stream(
        model_name: str, 
        prompt: str, 
        query: str
        ):
    response = await client.responses.create(
        model=model_name,
        input=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": query},
        ],
        max_output_tokens=2000,
        stream=True,
    )

    async for event in response:
        if event.type == "response.output_text.delta":
            yield event.delta
        elif event.type == "error":
            raise RuntimeError(event.message)
        elif event.type == "response.failed":
            raise RuntimeError(event.response.error)



async def generate_context_answer(
        query: str, 
        context: list[dict[str, Any]]
        ):
    return await generate(
        model_name=MODEL_NAME,
        prompt=build_context_prompt(context),
        query=query,
    )