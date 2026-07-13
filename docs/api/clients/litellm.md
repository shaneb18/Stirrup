# LiteLLM Client

!!! note "Optional Dependency"
    LiteLLM is an optional dependency. Install with:
    ```bash
    pip install stirrup[litellm]  # or: uv add stirrup[litellm]
    ```

`max_tokens` limits provider output. `context_window_tokens` separately tells the
agent when conversation history should be summarized. Both default to `64_000`.

::: stirrup.clients.litellm_client
