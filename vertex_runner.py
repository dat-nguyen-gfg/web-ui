import os
import asyncio

from langchain_google_vertexai.model_garden import ChatAnthropicVertex
from browser_use import Agent

project_id = os.environ.get("ANTHROPIC_VERTEX_PROJECT_ID")
region = os.environ.get("CLOUD_ML_REGION", "us-east5")
model_name = os.environ.get("ANTHROPIC_DEFAULT_HAIKU_MODEL", "claude-haiku-4-5@20251001")

if not project_id:
    raise ValueError("ANTHROPIC_VERTEX_PROJECT_ID is not set. Did you export your env vars?")

print(f"Using Vertex AI Project: {project_id} | Region: {region} | Model: {model_name}")

async def main():
    llm = ChatAnthropicVertex(
        model_name=model_name,
        project=project_id,
        location=region,
        max_output_tokens=4096,
        temperature=0.0,
    )

    agent = Agent(
        task="Go to google.com and search for 'latest Anthropic news'",
        llm=llm,
    )

    history = await agent.run()
    print(history.final_result())

if __name__ == "__main__":
    asyncio.run(main())
