from openai import AsyncOpenAI

client = AsyncOpenAI(
    api_key=""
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
            {"role": "user", "content": query}
        ]
    )

    return response.output_text


async def generate_stream(
        model_name: str,
        prompt: str,
        query: str
    ):

    response = await client.responses.create(
        model=model_name,
        input=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": query}
        ],
        stream=True
    )

    for event in response:
        if event.type == "response.output_text.delta":
            yield event.delta

        elif event.type == "error":
            raise RuntimeError(event.message)
        
        elif event.type == "response.failed":
            raise RuntimeError(event.response.error)