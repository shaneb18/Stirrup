# Exceptions

`ContextOverflowError` means the request input no longer fits the model context,
which lets `Agent` summarize or unwind conversation history. In contrast,
`OutputTokenLimitError` means the provider exhausted the configured `max_tokens`
response budget. The latter surfaces directly so completed turns and tool side
effects are not discarded and retried with the same limit.

::: stirrup.core.exceptions
