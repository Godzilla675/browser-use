"""
Example of using Gemini models through the gemini-cli-openai OpenAI-compatible endpoint.

This example demonstrates how to use Gemini models (gemini-2.5-pro, gemini-2.5-flash, gemini-2.5-flash-lite)
through the gemini-cli-openai Cloudflare Worker endpoint that provides an OpenAI-compatible API.

Setup:
1. Deploy the gemini-cli-openai worker: https://github.com/GewoonJaap/gemini-cli-openai
2. Get your worker URL (e.g., https://your-worker.workers.dev)
3. Set up OAuth2 authentication as described in the gemini-cli-openai README
4. Use the ChatOpenAI class with the worker URL as base_url

The gemini-cli-openai endpoint supports:
- Gemini 2.5 models with thinking/reasoning capabilities
- Tool calling
- Vision support
- Reasoning effort control (none, low, medium, high)
"""

import asyncio
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from dotenv import load_dotenv

from browser_use import Agent, ChatOpenAI

load_dotenv()

# Your gemini-cli-openai worker URL
# Deploy from: https://github.com/GewoonJaap/gemini-cli-openai
GEMINI_CLI_BASE_URL = os.getenv('GEMINI_CLI_BASE_URL', 'https://your-worker.workers.dev/v1')
GEMINI_CLI_API_KEY = os.getenv('GEMINI_CLI_API_KEY', 'dummy-key')  # Usually not needed with OAuth2


async def run_with_gemini_cli():
	"""
	Example using Gemini through the gemini-cli-openai OpenAI-compatible endpoint.
	"""
	# Create ChatOpenAI instance pointing to gemini-cli-openai endpoint
	llm = ChatOpenAI(
		model='gemini-2.5-flash',  # or 'gemini-2.5-pro', 'gemini-2.5-flash-lite'
		base_url=GEMINI_CLI_BASE_URL,
		api_key=GEMINI_CLI_API_KEY,
		reasoning_effort='low',  # Options: 'none', 'low', 'medium', 'high'
		temperature=0.5,
	)

	agent = Agent(
		llm=llm,
		task='Find the number of stars of the browser-use repo',
		flash_mode=True,  # Use flash mode for faster execution
	)

	result = await agent.run()
	print(f'Task completed: {result}')


async def run_with_gemini_pro():
	"""
	Example using Gemini 2.5 Pro for more complex tasks.
	"""
	llm = ChatOpenAI(
		model='gemini-2.5-pro',
		base_url=GEMINI_CLI_BASE_URL,
		api_key=GEMINI_CLI_API_KEY,
		reasoning_effort='medium',  # Higher reasoning effort for complex tasks
		temperature=0.3,
	)

	agent = Agent(
		llm=llm,
		task='Research the top 3 trending repositories in the browser automation category on GitHub',
	)

	result = await agent.run()
	print(f'Research completed: {result}')


if __name__ == '__main__':
	print('Running Gemini CLI OpenAI endpoint example...')
	print(f'Using base URL: {GEMINI_CLI_BASE_URL}')
	print()

	# Run the flash example
	asyncio.run(run_with_gemini_cli())

	# Uncomment to run the Pro example
	# asyncio.run(run_with_gemini_pro())
