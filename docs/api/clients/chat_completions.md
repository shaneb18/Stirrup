# ChatCompletions Client

When `base_url` is omitted, `OPENAI_BASE_URL` is used before OpenAI's standard
endpoint. When `api_key` is omitted, OpenRouter endpoint hostnames use
`OPENROUTER_API_KEY`, the canonical OpenAI endpoint uses `OPENAI_API_KEY`, and
other compatible endpoints require an explicit key. Explicit constructor values
always take precedence.

`max_tokens` limits provider output. `context_window_tokens` separately tells the
agent when conversation history is approaching the model's context capacity and
should be summarized. Both default to `64_000`.

::: stirrup.clients.chat_completions_client
