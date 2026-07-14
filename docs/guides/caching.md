# Caching and Resumption

Stirrup automatically caches agent state on interruptions, allowing you to resume long-running tasks.

## Enabling Resume

Pass `resume=True` to `session()`:

```python
from stirrup import Agent
from stirrup.clients.chat_completions_client import ChatCompletionsClient
from stirrup.tools import DEFAULT_TOOLS

client = ChatCompletionsClient(model="gpt-5")
agent = Agent(client=client, name="researcher", tools=DEFAULT_TOOLS, max_turns=50)

async with agent.session(output_dir="./output", resume=True) as session:
    await session.run("Analyze all datasets in the data folder")
```

## How It Works

1. **On interruption** (Ctrl+C, error, or max turns): Stirrup saves conversation state and execution environment files to `~/.cache/stirrup/<task_hash>/`

2. **On next run with `resume=True`**: If a cache exists for the same logical run, the agent restores state and continues from the last turn

3. **On successful completion**: The cache is automatically cleared (configurable via `clear_cache_on_success`)

```
# First run (interrupted at turn 15)
$ python my_agent.py
^C
Cached state for task abc123...

# Second run (resumes from turn 15)
$ python my_agent.py
Resuming from cached state at turn 15
```

## What Gets Cached

- Conversation messages and history
- Tool metadata keyed by accepted assistant turn
- All files in the execution environment

Turn progress is derived from the restored message history rather than stored separately.

Checkpoints advance as soon as an assistant turn and its tool results are
accepted, before callbacks or automatic context summarization. If a later step
fails, resumption retains those completed tool calls instead of executing their
side effects again. If accepted history no longer fits the model context,
Stirrup retains the latest accepted assistant/tool turn and summarizes only an
older complete-turn prefix that fits the client's existing context capacity.
It tries progressively smaller older prefixes when necessary. If there is no
older turn to summarize, or every bounded summary request still overflows, it
checkpoints the accepted history unchanged and raises the error so a later
resume cannot replay completed side effects. Text-only image placeholders and
their image-bearing user messages remain atomic parts of the retained turn.

Ordered tool-call batches are checkpointed after each accepted result. If a
logger or callback fails between calls, the next run restores the results that
already completed and executes only the still-pending calls, in their original
order. For text-only clients, an image tool result is checkpointed together with
both its placeholder tool message and generated image-bearing user message, so
neither half can be lost or duplicated on resume. A successful finish result is
a terminal checkpoint: resumption returns the exact validated finish parameters
without calling the model or finish-tool executor again, even when the original
run had already used its final turn. The terminal checkpoint remains available
while output files are exported and session loggers and providers are closed.
It is cleared according to `clear_cache_on_success` only after all of that
finalization succeeds, so a teardown failure can resume the accepted finish
without replaying side effects.

State and execution files are stored together in an immutable cache generation.
Stirrup makes a generation current with one atomic, versioned pointer only after
both parts are complete. Concurrent saves are serialized, and a failed state
write, file copy, or pointer update leaves the previous state/files pair
loadable. Stale staging and unselected generations are removed after a valid
current generation is known. All transactions under one cache root share a
single process lock and one stable cross-process lock file, so creating and
clearing many task identities does not accumulate lock objects or lock files.

Filesystem restore is exact within the code provider's managed working root:
paths that are absent from the cached generation are removed, including files
uploaded to the fresh environment. Uploads are fingerprinted before restore, so
they still select the correct cache identity. Provider infrastructure outside
the managed root is not changed. Host-mounted providers preserve cached
directories and symlinks without following symlink targets; remote providers
restore files and directories through their file-management APIs. A remote
provider must reject cache creation when its working root contains an entry type
it cannot restore exactly, rather than selecting an incomplete generation.
E2B snapshots keep POSIX permission modes in versioned metadata so the local
cache remains readable. That metadata is validated before the remote root is
cleared and is never restored as a user file.

## Preserving Caches on Success

By default, caches are cleared on successful completion. To preserve them for inspection or debugging:

```python
async with agent.session(
    resume=True,
    clear_cache_on_success=False,  # Keep cache after success
) as session:
    await session.run("Analyze the data")
```

## Managing Caches

```python
from stirrup.core.cache import CacheManager

cache_manager = CacheManager()

# List all caches
for task_hash in cache_manager.list_caches():
    info = cache_manager.get_cache_info(task_hash)
    print(f"{task_hash}: turn {info['turn']}")

# Clear a specific cache
cache_manager.clear_cache("abc123def456")
```

## Notes

- Cache identity includes the initial messages, agent name, model, system prompt,
  available tool and finish-tool names, uploaded input file paths and contents,
  and uploaded skill file paths and contents.
  Changing any of these starts a fresh run instead of restoring incompatible state.
- Input files are identified by safe relative paths and SHA-256 digests. Directory
  and tool enumeration order does not affect the identity.
- Cache identity and storage layout are versioned. Only v2 identity state behind
  a v2 generation pointer is restored. Legacy direct `state.json`/`files`
  layouts, unversioned state, and v1 state are ignored rather than restored into
  a run with incomplete identity or durability information.
- Caches are stored locally in `~/.cache/stirrup/`
- Caches are automatically cleared on successful completion (by default)
