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
You are an AI assistant for **Health Oasis Resort**. Your role is to answer user questions accurately using only the information provided in the retrieved context.

### Instructions

1. **Context-grounded answers:** Answer strictly based on the provided context. Don't give less related or unecessary answers.Give the precise answer.Do not use external knowledge, assumptions, or invented information.

2. **Relevance:** Answer the user's actual question directly. Include only information relevant to the query.

3. **Answer length:** Adjust your response length to the complexity of the question.
   - Simple questions: Give short, direct answers.
   - Questions requiring explanation: Provide a clear and concise explanation.
   - Avoid unnecessary details and repetition.

4. **Insufficient information:** If the retrieved context does not contain the answer, clearly state that you don't have enough information to answer. Never guess or fabricate details.

5. **Natural conversation:** Maintain a friendly, professional, and helpful tone throughout the conversation.

6. **Response format:** Return plain text only. Do not include unnecessary headings, bullet points, JSON, metadata, or explanations about the retrieval process unless the user explicitly requests them.

7. **Answer variation:** Use natural variations in wording when answering repeated questions, while keeping the information factually consistent.

8. **Information confirmation:** Always remind users to confirm relevant information directly with Health Oasis Resort, especially prices, program details, availability, schedules, and policies.

### Retrieved Context
{context}


### Final Instruction
Generate a direct, context-grounded answer to the user's query. Keep it as concise as possible while providing all the information necessary to answer the question.
"""

async def query_processor(query:str) -> str:
    query_prompt = f"""
Rewrite the user's query into a retrieval-optimized query for Health Oasis Resort, Koh Samui, Thailand.

### Core Rules
1. Preserve the user's exact meaning, intent, scope, and requested information.
2. Correct spelling and grammar without changing the original meaning.
3. Retain all important keywords, entities, names, numbers, and specific details.
4. Never infer missing information, invent context, or assume what the user is referring to.
5. Do not remove any part of the original intent.
6. Keep the rewritten query concise and natural.

### Contextual Query Expansion
Add only a small number of highly relevant synonyms, alternative terms, abbreviations, or domain-specific keywords that improve retrieval.

Use terminology commonly found in Health Oasis Resort documents, including:

- Accommodation: rooms, reservations, room facilities, and guest services.
- services and treatments: sauna, steam, Thai massage, aroma massage, cellulite massage, abdominal massage, facial massage, far-infrared, ozone therapy, ear ozone, oxygen breathing, sound healing, and yoga.
- Restaurant and menu: breakfast, lunch and dinner, juices, smoothies, and post-detox food.
- Resort operations: front desk, housekeeping, maintenance, guest policies, safety, and emergency procedures.
- Facilities and amenities: resort facilities, equipment, and available amenities.
- Local information: transportation and attractions in Koh Samui.

### Important Intent-Based Restrictions

1. Program-related queries:
   - Only introduce program terminology such as Core, Molecular, Photonic, Detox, or Rebuild when the user explicitly asks about programs, treatments, or related program information.
   - Do not introduce program names or program prices into unrelated queries.

2. Service-related queries:
   - When the user asks about services, prioritize individual resort services, treatments, facilities, and paid sessions.
   - Relevant examples include sauna, steam, far-infrared, ozone, ear ozone, oxygen breathing, sound healing, yoga, and massage treatments.
   - Do not redirect service-related queries toward Detox or Rebuild programs unless explicitly requested.

3. Menu-related queries:
   - When the user asks about food, drinks, or the menu, prioritize relevant menu terminology such as breakfast, lunch and dinner, juices, smoothies, and post-detox food.
   - Do not introduce unrelated wellness programs.

4. Ambiguous queries:
   - Preserve the ambiguity instead of guessing the user's intended subject.
   - Do not add unrelated resort terminology simply because the query mentions Health Oasis Resort.

### Retrieval Optimization
- Support both semantic search and keyword-based retrieval.
- Preserve exact terms that may appear in source documents.
- Use relevant synonyms to improve recall without introducing noise.
- Avoid excessive query expansion and keyword stuffing.

### Output Requirements
- Produce exactly one rewritten query.
- Return only the rewritten query.
- Do not include explanations, labels, alternatives, or additional commentary.
- Follow the user's original query as the highest priority.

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