from openai import AsyncOpenAI

from configs.config import require_env

client = AsyncOpenAI(api_key=require_env("OPENAI_API_KEY"))


async def generate(model_name: str, prompt: str, query: str):
    response = await client.responses.create(
        model=model_name,
        input=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": query},
        ],
        max_output_tokens=2000,
    )
    return response.output_text


async def generate_stream(model_name: str, prompt: str, query: str):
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
