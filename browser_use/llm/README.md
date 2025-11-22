# Browser Use LLMs

We officially support the following LLMs:

- OpenAI
- Anthropic
- Google (Gemini via Google API or OpenAI-compatible endpoints)
- Groq
- Ollama
- DeepSeek
- Cerebras

## Migrating from LangChain

Because of how we implemented the LLMs, we can technically support anything. If you want to use a LangChain model, you can use the `ChatLangchain` (NOT OFFICIALLY SUPPORTED) class.

You can find all the details in the [LangChain example](/examples/models/langchain/example.py). We suggest you grab that code and use it as a reference.

## Using Gemini Models via OpenAI-Compatible Endpoints

Gemini models can be used through OpenAI-compatible endpoints like [gemini-cli-openai](https://github.com/GewoonJaap/gemini-cli-openai). This allows you to use Gemini's reasoning capabilities (gemini-2.5-pro, gemini-2.5-flash, gemini-2.5-flash-lite) with the familiar OpenAI API interface.

**Supported Gemini Models:**
- `gemini-2.5-pro` - Best for complex reasoning tasks
- `gemini-2.5-flash` - Fast model with reasoning capabilities
- `gemini-2.5-flash-lite` - Lightweight version with reasoning

**Example:**
```python
from browser_use import Agent, ChatOpenAI

llm = ChatOpenAI(
    model='gemini-2.5-flash',
    base_url='https://your-worker.workers.dev/v1',  # Your gemini-cli-openai endpoint
    reasoning_effort='low',  # Options: 'none', 'low', 'medium', 'high'
)

agent = Agent(llm=llm, task='Your task here')
await agent.run()
```

See the [gemini-cli-openai example](/examples/models/gemini-cli-openai.py) for complete setup instructions.
