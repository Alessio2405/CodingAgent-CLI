import argparse
import hashlib
import inspect
import json
import os
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

SYSTEM_PROMPT = """
You are a coding assistant whose goal it is to help us solve coding tasks.
You have access to a series of tools you can execute. Here are the tools you can execute:

{tool_list_repr}

IMPORTANT RULES:
- When you want to use a tool, reply with exactly one line in the format:
  tool: TOOL_NAME({{JSON_ARGS}})
  and nothing else.
- Use compact single-line JSON with double quotes.
- After receiving a tool_result(...) message, continue the task.
- If no tool is needed, respond normally.

WORKSPACE:
- You can only access files inside the provided workspace root.
- Prefer reading only the relevant lines you need (use read_file with start_line/end_line).

FILE WRITES (IMPORTANT):
- Use write_file to create/overwrite a file.
- Never call edit_file with old_str="" (empty). That is refused.
- Do not call write_file multiple times for the same file in a single user turn.
""".strip()

YOU_COLOR = "\u001b[94m"
ASSISTANT_COLOR = "\u001b[93m"
RESET_COLOR = "\u001b[0m"

WORKSPACE_ROOT: Optional[Path] = None

MAX_TOOL_STEPS = 12  # prevent infinite tool loops
MAX_WRITE_FILE_PER_TURN_PER_PATH = 1  # prevent overwrite loops on same file


# -----------------------------
# Smarter context management
# -----------------------------

def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def estimate_message_tokens(messages: List[Dict[str, str]]) -> int:
    overhead = 8 * len(messages)
    content = sum(estimate_tokens(m.get("content", "")) for m in messages)
    return overhead + content


@dataclass
class CachedFile:
    path: str
    sha256: str
    num_lines: int
    content: str


class FileMemory:
    """
    Stores recently read file contents and exposes small snippet retrieval
    so we don't keep re-sending full files into the chat context.
    """
    def __init__(self, max_files: int = 12, chunk_lines: int = 80):
        self.max_files = max_files
        self.chunk_lines = chunk_lines
        self._files: Dict[str, CachedFile] = {}
        self._recent: Deque[str] = deque(maxlen=max_files)

    def put(self, abs_path: str, content: str):
        sha = hashlib.sha256(content.encode("utf-8", errors="ignore")).hexdigest()
        lines = content.splitlines()
        cf = CachedFile(
            path=abs_path,
            sha256=sha,
            num_lines=len(lines),
            content=content,
        )
        self._files[abs_path] = cf
        if abs_path in self._recent:
            self._recent.remove(abs_path)
        self._recent.appendleft(abs_path)

    def get(self, abs_path: str) -> Optional[CachedFile]:
        return self._files.get(abs_path)

    def recent_files(self) -> List[CachedFile]:
        return [self._files[p] for p in self._recent if p in self._files]

    def _tokenize(self, text: str) -> List[str]:
        return [t for t in re.split(r"[^A-Za-z0-9_]+", text.lower()) if t]

    def retrieve_snippets(self, query: str, max_snippets: int = 6, max_chars_total: int = 6000) -> str:
        q_tokens = set(self._tokenize(query))
        if not q_tokens:
            return ""

        scored_chunks: List[Tuple[int, str, int, int, str]] = []
        for cf in self.recent_files():
            lines = cf.content.splitlines()
            for i in range(0, len(lines), self.chunk_lines):
                chunk = "\n".join(lines[i:i + self.chunk_lines])
                c_tokens = set(self._tokenize(chunk))
                score = len(q_tokens & c_tokens)
                if score <= 0:
                    continue
                scored_chunks.append((score, cf.path, i + 1, min(i + self.chunk_lines, len(lines)), chunk))

        scored_chunks.sort(key=lambda x: x[0], reverse=True)

        out_parts: List[str] = []
        total_chars = 0
        used = 0
        for score, fpath, s, e, chunk in scored_chunks:
            header = f"[Snippet score={score} from {fpath} (lines {s}-{e})]\n"
            piece = header + chunk.strip() + "\n"
            if used >= max_snippets:
                break
            if total_chars + len(piece) > max_chars_total:
                break
            out_parts.append(piece)
            total_chars += len(piece)
            used += 1

        return "\n".join(out_parts).strip()


class ContextManager:
    """
    Keeps prompt under control by:
    - Maintaining a rolling summary of older conversation
    - Injecting retrieved file snippets relevant to the latest user instruction
    """
    def __init__(
        self,
        client: OpenAI,
        model: str,
        file_memory: FileMemory,
        max_prompt_tokens: int = 12000,
        summarize_trigger_tokens: int = 10000,
        keep_last_messages: int = 14,
    ):
        self.client = client
        self.model = model
        self.file_memory = file_memory
        self.max_prompt_tokens = max_prompt_tokens
        self.summarize_trigger_tokens = summarize_trigger_tokens
        self.keep_last_messages = keep_last_messages
        self.summary_text: str = ""

    def _summarize(self, older_messages: List[Dict[str, str]]) -> str:
        transcript_lines = []
        for m in older_messages:
            role = m.get("role", "unknown")
            content = m.get("content", "")
            if content.startswith("tool_result("):
                content = "tool_result(...)"
            transcript_lines.append(f"{role.upper()}: {content}")
        transcript = "\n".join(transcript_lines)

        summarizer_messages = [
            {"role": "system", "content": "You summarize conversations for a coding agent."},
            {"role": "user", "content": (
                "Summarize the conversation so far for future context.\n"
                "Focus on: goals, decisions, files touched, outstanding TODOs, errors encountered.\n"
                "Be concise, bullet points, <= 2500 characters.\n\n"
                f"TRANSCRIPT:\n{transcript}"
            )},
        ]

        resp = self.client.chat.completions.create(
            model=self.model,
            messages=summarizer_messages,
            max_completion_tokens=600,
        )
        return (resp.choices[0].message.content or "").strip()

    def maybe_summarize(self, messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
        tok = estimate_message_tokens(messages)
        if tok < self.summarize_trigger_tokens:
            return messages

        if not messages or messages[0].get("role") != "system":
            return messages

        system_msg = messages[0]
        rest = messages[1:]

        if len(rest) <= self.keep_last_messages:
            return messages

        older = rest[:-self.keep_last_messages]
        newer = rest[-self.keep_last_messages:]

        new_summary = self._summarize(older)
        self.summary_text = (self.summary_text + "\n" + new_summary).strip() if self.summary_text else new_summary

        rebuilt = [system_msg]
        rebuilt.append({"role": "system", "content": "Conversation summary (auto-generated):\n" + self.summary_text})
        rebuilt.extend(newer)
        return rebuilt

    def inject_context(self, base_messages: List[Dict[str, str]], latest_user_input: str) -> List[Dict[str, str]]:
        messages = list(base_messages)

        snippets = self.file_memory.retrieve_snippets(latest_user_input)
        if snippets:
            messages.append({
                "role": "system",
                "content": "Relevant code snippets from recently read files (auto-selected):\n" + snippets
            })

        if estimate_message_tokens(messages) > self.max_prompt_tokens and snippets:
            messages = list(base_messages)

        return messages


# -----------------------------
# Workspace-safe file tools
# -----------------------------

def resolve_abs_path(path_str: str) -> Path:
    base = (WORKSPACE_ROOT or Path.cwd()).expanduser().resolve()

    p = Path(path_str).expanduser()
    candidate = p if p.is_absolute() else (base / p)
    resolved = candidate.resolve()

    try:
        resolved.relative_to(base)
    except ValueError:
        raise PermissionError(f"Path escapes workspace root: {resolved}")

    return resolved


def read_file_tool(
    filename: str,
    start_line: int = 1,
    end_line: Optional[int] = None,
    max_chars: int = 20000
) -> Dict[str, Any]:
    full_path = resolve_abs_path(filename)
    content = full_path.read_text(encoding="utf-8", errors="replace")
    lines = content.splitlines()

    s = max(1, int(start_line))
    e = int(end_line) if end_line is not None else len(lines)
    e = max(s, min(e, len(lines)))

    sliced = "\n".join(lines[s - 1:e])
    truncated = False
    if len(sliced) > max_chars:
        sliced = sliced[:max_chars] + "\n... [TRUNCATED] ..."
        truncated = True

    sha = hashlib.sha256(content.encode("utf-8", errors="ignore")).hexdigest()

    return {
        "file_path": str(full_path),
        "sha256": sha,
        "num_lines": len(lines),
        "start_line": s,
        "end_line": e,
        "truncated": truncated,
        "content": sliced,
    }


def list_files_tool(path: str) -> Dict[str, Any]:
    full_path = resolve_abs_path(path)
    all_files = []
    for item in full_path.iterdir():
        all_files.append({"filename": item.name, "type": "file" if item.is_file() else "dir"})
    return {"path": str(full_path), "files": all_files}


def write_file_tool(path: str, content: str, overwrite: bool = False) -> Dict[str, Any]:
    """
    Create a new file (or overwrite if overwrite=True) inside workspace.
    """
    full_path = resolve_abs_path(path)

    if full_path.exists() and not overwrite:
        return {"path": str(full_path), "action": "exists (not overwritten)"}

    full_path.write_text(content, encoding="utf-8")
    return {"path": str(full_path), "action": "written", "overwritten": bool(overwrite)}


def edit_file_tool(path: str, old_str: str, new_str: str) -> Dict[str, Any]:
    """
    Replace first occurrence of old_str with new_str.
    NOTE: old_str must be non-empty. Use write_file to create/overwrite.
    """
    full_path = resolve_abs_path(path)

    if old_str == "":
        return {
            "path": str(full_path),
            "action": "refused",
            "error": "old_str cannot be empty. Use write_file to create/overwrite.",
        }

    original = full_path.read_text(encoding="utf-8", errors="replace")
    idx = original.find(old_str)
    if idx == -1:
        return {"path": str(full_path), "action": "old_str not found"}

    edited = original.replace(old_str, new_str, 1)
    full_path.write_text(edited, encoding="utf-8")
    return {"path": str(full_path), "action": "edited"}


TOOL_REGISTRY = {
    "read_file": read_file_tool,
    "list_files": list_files_tool,
    "write_file": write_file_tool,
    "edit_file": edit_file_tool,
}


def get_tool_str_representation(tool_name: str) -> str:
    tool = TOOL_REGISTRY[tool_name]
    return f"""
Name: {tool_name}
Description: {tool.__doc__}
Signature: {inspect.signature(tool)}
""".strip()


def get_full_system_prompt() -> str:
    tool_str_repr = ""
    for tool_name in TOOL_REGISTRY:
        tool_str_repr += "TOOL\n===\n" + get_tool_str_representation(tool_name)
        tool_str_repr += f"\n{'='*15}\n"
    return SYSTEM_PROMPT.format(tool_list_repr=tool_str_repr)


def extract_tool_invocations(text: str) -> List[Tuple[str, Dict[str, Any]]]:
    invocations: List[Tuple[str, Dict[str, Any]]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line.startswith("tool:"):
            continue
        try:
            after = line[len("tool:"):].strip()
            name, rest = after.split("(", 1)
            name = name.strip()
            if not rest.endswith(")"):
                continue
            json_str = rest[:-1].strip()
            args = json.loads(json_str)
            invocations.append((name, args))
        except Exception:
            continue
    return invocations


def execute_llm_call(model: str, conversation: List[Dict[str, str]]) -> str:
    print(f"{ASSISTANT_COLOR}Assistant:{RESET_COLOR} (thinking...)", flush=True)
    response = openai_client.chat.completions.create(
        model=model,
        messages=conversation,
        max_completion_tokens=2000,
    )
    return response.choices[0].message.content or ""


def safe_tool_call(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    try:
        if name not in TOOL_REGISTRY:
            return {"error": f"Unknown tool: {name}"}

        if name == "read_file":
            return read_file_tool(
                filename=args.get("filename", "."),
                start_line=args.get("start_line", 1),
                end_line=args.get("end_line", None),
                max_chars=args.get("max_chars", 20000),
            )

        if name == "list_files":
            return list_files_tool(args.get("path", "."))

        if name == "write_file":
            return write_file_tool(
                path=args.get("path", "."),
                content=args.get("content", ""),
                overwrite=bool(args.get("overwrite", False)),
            )

        if name == "edit_file":
            return edit_file_tool(
                args.get("path", "."),
                args.get("old_str", ""),
                args.get("new_str", ""),
            )

        return {"error": f"Unhandled tool: {name}"}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def run_coding_agent_loop(
    model: str,
    initial_user_message: Optional[str] = None,
    max_prompt_tokens: int = 12000,
    summarize_trigger_tokens: int = 10000,
    keep_last_messages: int = 14,
):
    file_memory = FileMemory(max_files=12, chunk_lines=80)
    ctx = ContextManager(
        client=openai_client,
        model=model,
        file_memory=file_memory,
        max_prompt_tokens=max_prompt_tokens,
        summarize_trigger_tokens=summarize_trigger_tokens,
        keep_last_messages=keep_last_messages,
    )

    base_conversation: List[Dict[str, str]] = [{"role": "system", "content": get_full_system_prompt()}]

    if initial_user_message:
        base_conversation.append({"role": "user", "content": initial_user_message.strip()})

    while True:
        try:
            user_input = input(f"{YOU_COLOR}You:{RESET_COLOR}:")
        except (KeyboardInterrupt, EOFError):
            break

        user_input = user_input.strip()
        if not user_input:
            continue

        base_conversation.append({"role": "user", "content": user_input})

        base_conversation = ctx.maybe_summarize(base_conversation)

        tool_steps = 0  # reset per user turn
        writes_this_turn: Dict[str, int] = {}  # abs_path -> count

        while True:
            call_conversation = ctx.inject_context(base_conversation, latest_user_input=user_input)
            assistant_response = execute_llm_call(model=model, conversation=call_conversation)

            tool_invocations = extract_tool_invocations(assistant_response)

            if not tool_invocations:
                print(f"{ASSISTANT_COLOR}Assistant:{RESET_COLOR}: {assistant_response}")
                base_conversation.append({"role": "assistant", "content": assistant_response})
                break

            tool_steps += 1
            if tool_steps > MAX_TOOL_STEPS:
                msg = (
                    "Stopped because the assistant kept calling tools repeatedly "
                    f"(>{MAX_TOOL_STEPS} tool steps). Try rephrasing your request."
                )
                print(f"{ASSISTANT_COLOR}Assistant:{RESET_COLOR}: {msg}")
                base_conversation.append({"role": "assistant", "content": msg})
                break

            for name, args in tool_invocations:
                print(f"{ASSISTANT_COLOR}Running tool:{RESET_COLOR} {name} {args}", flush=True)

                # Hard guard: refuse multiple write_file calls to the same file per user turn
                if name == "write_file":
                    try:
                        abs_target = str(resolve_abs_path(args.get("path", ".")))
                    except Exception as e:
                        resp = {"error": f"{type(e).__name__}: {e}"}
                    else:
                        count = writes_this_turn.get(abs_target, 0)
                        if count >= MAX_WRITE_FILE_PER_TURN_PER_PATH:
                            resp = {
                                "path": abs_target,
                                "action": "refused",
                                "error": (
                                    f"Refused: write_file called more than "
                                    f"{MAX_WRITE_FILE_PER_TURN_PER_PATH} time(s) for the same file in one user turn. "
                                    "This prevents overwrite loops."
                                ),
                            }
                        else:
                            resp = safe_tool_call(name, args)
                            if isinstance(resp, dict) and resp.get("action") == "written":
                                writes_this_turn[abs_target] = count + 1
                else:
                    resp = safe_tool_call(name, args)

                # Cache read_file output slices for snippet retrieval
                if name == "read_file" and isinstance(resp, dict) and "file_path" in resp and "content" in resp:
                    file_memory.put(resp["file_path"], resp["content"])

                # Keep tool_result compact if it contains huge content
                compact_resp = resp
                if isinstance(resp, dict) and "content" in resp and isinstance(resp["content"], str):
                    if len(resp["content"]) > 22000:
                        compact_resp = dict(resp)
                        compact_resp["content"] = resp["content"][:22000] + "\n... [TOOL_RESULT TRUNCATED] ..."
                        compact_resp["truncated"] = True

                base_conversation.append({"role": "user", "content": f"tool_result({json.dumps(compact_resp)})"})

            base_conversation = ctx.maybe_summarize(base_conversation)


def parse_args():
    parser = argparse.ArgumentParser(description="CLI coding agent with smarter context management.")
    parser.add_argument(
        "workspace",
        nargs="?",
        default=None,
        help="Workspace root folder (project you want to read/edit).",
    )
    parser.add_argument(
        "instruction",
        nargs="?",
        default=None,
        help="Optional initial instruction to send as the first user message.",
    )
    parser.add_argument("--model", default="gpt-5", help="Model name (default: gpt-5)")
    parser.add_argument("--max-prompt-tokens", type=int, default=12000)
    parser.add_argument("--summarize-trigger-tokens", type=int, default=10000)
    parser.add_argument("--keep-last-messages", type=int, default=14)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.workspace:
        WORKSPACE_ROOT = Path(args.workspace).expanduser().resolve()

    run_coding_agent_loop(
        model=args.model,
        initial_user_message=args.instruction,
        max_prompt_tokens=args.max_prompt_tokens,
        summarize_trigger_tokens=args.summarize_trigger_tokens,
        keep_last_messages=args.keep_last_messages,
    )
