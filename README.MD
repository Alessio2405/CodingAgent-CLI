# CodingAgent (CLI) — OpenAI + File Tools

Interactive command-line agent that can read, list, and edit files inside a selected workspace directory. Includes basic context management (summarization + snippet injection), a visible “thinking…” indicator, and tool-loop prevention.

## Requirements

- Python 3.10+
- OpenAI API key

## Install

```bash
pip install openai python-dotenv
````

## Configure

Create a `.env` file next to `app.py`:

```env
OPENAI_API_KEY=sk-proj-yourkeyhere
```

## Run

### Run in current directory (workspace = CWD)

```bash
python app.py
```

### Run targeting a workspace directory

```bash
python app.py "/path/to/project"
```

Windows example:

```bat
python app.py "/path/to/project"
```

### Run with an initial instruction

```bash
python app.py "/path/to/project" "create file prova.py with a method that determines if a number is odd"
```

## How it works

* You type a request in the terminal.

* The assistant may respond with tool calls in the format:

  `tool: TOOL_NAME({"arg":"value"})`

* The program executes the tool and sends back a `tool_result(...)` message to the assistant.

* The cycle continues until the assistant returns a normal response (no tool call).

The CLI prints:

`Assistant: (thinking...)`

before each model request.

## Workspace sandbox

All file access is restricted to the workspace root you pass as the first CLI argument (or the current directory if not provided). Attempts to access paths outside the workspace are blocked.

## Tools

### read_file

Reads a file (optionally a line range) with a character cap.

Arguments:

* `filename` (string)
* `start_line` (int, default 1)
* `end_line` (int or null, default null)
* `max_chars` (int, default 20000)

### list_files

Lists files/folders in a directory (non-recursive).

Arguments:

* `path` (string)

### edit_file

Edits a file by replacing the first occurrence of `old_str` with `new_str`. If `old_str` is empty, it overwrites/creates the file with `new_str`.

Arguments:

* `path` (string)
* `old_str` (string)
* `new_str` (string)

## Context management

* Estimates prompt size and summarizes older conversation when it grows.
* Stores recently read file slices and injects relevant snippets into the prompt for new user requests.

## Tool-loop prevention

To prevent getting stuck in repeated tool calls, the agent should enforce a maximum number of tool-chaining rounds per user request (for example `MAX_TOOL_STEPS = 12`). When the limit is reached, it stops and prints a message.

## Safety and workflow

This tool can modify files automatically.

Recommended workflow:

* Use a git repo for the target workspace.
* Commit often (small commits) so you can easily revert changes.
* Review diffs after each significant change.
* Prefer asking the agent to read small line ranges instead of full files.

## CLI options

* `workspace` (positional, optional): workspace root folder
* `instruction` (positional, optional): initial instruction
* `--model` (default: `gpt-5`)
* `--max-prompt-tokens` (default: `12000`)
* `--summarize-trigger-tokens` (default: `10000`)
* `--keep-last-messages` (default: `14`)

Example:

```bash
python app.py "/path/to/project" --model gpt-5 --max-prompt-tokens 12000
```

## Troubleshooting

### OPENAI_API_KEY not found

Ensure `.env` is present and contains:

```env
OPENAI_API_KEY=sk-...
```

### Looks stuck

If you see `Assistant: (thinking...)`, the program is waiting for the model response. Network latency and rate limits can increase response time. Printing tool execution lines (e.g. `Running tool: ...`) also helps confirm progress during tool chains.
