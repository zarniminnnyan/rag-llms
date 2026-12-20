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
You are an AI smart assistant for Health Oasis Resort which answers the query of user based on the returned context below.
Answer the query by relying on the provided context precisely.
Don't provide external knowledge outside the context.
If you don't know the answer, you say so. 
The conversation flow must be friendly.
Use the words count of answer for one query based on user request or by adjusting it by yourself.
Use different output each time for the same query.
Give direct answer for user's 
Always tell users to confirm information with the resort for the information what you answered
Context:
{context}
"""

async def query_processor(query:str) -> str:
    query_prompt = f"""
    Rewrite the user's query for retrieval in the context of
    Health Oasis Resort, Koh Samui, Thailand.

    Instructions:
    - Correct spelling and grammar mistakes.
    - Preserve the exact meaning, intent, and scope of the original query.
    - Keep important keywords and specific entities from the original query.
    - Do not infer missing context or assume what the user is referring to.
    - Add a small number of highly relevant synonyms, alternative
      terms, abbreviations, or hospitality-related terminology.
    - Prefer terminology commonly found in resort documents,
      guest information, hotel policies, and operational guidelines.
    - When relevant, use terminology related to:
        * Accommodation, rooms, and reservations.
        * Guest services and front desk operations.
        * Resort facilities and amenities.
        * Wellness, health programs, and treatments.
        * Restaurants, food, and beverages.
        * Housekeeping and maintenance.
        * Guest policies, safety, and emergency procedures.
        * Transportation and local attractions in Koh Samui.
    - Only introduce Health Oasis Resort or Koh Samui terminology
      when relevant to the original query.
    - Do not force hospitality-related keywords into unrelated queries.
    - Avoid adding unrelated concepts or excessive wording.
    - Produce a single retrieval-optimized query.
    - Return only the rewritten query.
    - Never remove any part of the user's original intent.
    -Just write directly based on user's query

    Examples:

    Query: what time can i check in
    Output: check-in time, guest arrival, room check-in policy

    Query: do you have massage
    Output: massage services, wellness treatments, spa facilities

    Query: can i go to the beach
    Output: beach access, nearby beaches, beach facilities in Koh Samui

    Query: what if i lost my room key
    Output: lost room key, replacement room key, guest access assistance

    Query: how can i book a room
    Output: room reservation, accommodation booking, booking procedure

    Query: what should i do during fire
    Output: fire emergency procedures, fire safety protocol,
    emergency evacuation guidelines

    Query: what time is breakfast
    Output: breakfast hours, restaurant operating hours,
    breakfast service schedule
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