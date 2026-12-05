import argparse
import json
import re
import os
import subprocess
import sys
import yaml

from openai import OpenAI
from app.lsp_client import LSPClient
from pathlib import Path
from urllib.parse import urlparse, unquote

# CodeCrafters sets OPENROUTER_API_KEY and OPENROUTER_BASE_URL when it runs your tests.
# To run your program locally, set OPENROUTER_API_KEY to your own OpenRouter key.
API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")

# CodeCrafters sets OPENROUTER_MODEL to anthropic/claude-haiku-4.5 when it runs your tests. Locally, you can set it to any model.
MODEL = os.getenv("OPENROUTER_MODEL", default="anthropic/claude-haiku-4.5")

DOCUMENT_VERSIONS = {}

LSP_CURSOR = 0

SHOWN_DIAGNOSTICS = {}

SKILLS_DIR = Path(".claude") / "skills"

PLACEHOLDER_RE = re.compile(r"\$ARGUMENTS\[(\d+)\]|\$ARGUMENTS|\$(\d+)")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Read and return the contents of a file",
            "parameters": {
            "type": "object",
            "properties": {
                "file_path": {
                "type": "string",
                "description": "The path to the file to read"
                }
            },
            "required": ["file_path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "Write",
            "description": "Write content to a file",
            "parameters": {
                "type": "object",
                "required": ["file_path", "content"],
                "properties": {
                    "file_path": {
                    "type": "string",
                    "description": "The path of the file to write to"
                    },
                    "content": {
                    "type": "string",
                    "description": "The content to write to the file"
                    }
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
                "name": "Bash",
                "description": "Execute a shell command",
                "parameters": {
                "type": "object",
                "required": ["command"],
                "properties": {
                    "command": {
                    "type": "string",
                    "description": "The command to execute"
                    }
                }
            }
        }
    }
]

LSP_TOOL = {
    "type": "function",
    "function": {
        "name": "LSP",
        "description": "Returns the file, line, and character where a symbol is defined.",
        "parameters": {
        "type": "object",
        "properties": {
            "operation": {
            "type": "string",
            "enum": ["goToDefinition", "findReferences"]
            },
            "filePath": {
            "type": "string",
            "description": "Absolute path, or a path relative to the agent's current working directory."
            },
            "line": {
            "type": "integer",
            "minimum": 1,
            "description": "1-based line number of the symbol."
            },
            "character": {
            "type": "integer",
            "minimum": 1,
            "description": "1-based character offset in UTF-16 code units (same as character count for ASCII)."
            }
        },
        "required": ["operation", "filePath", "line", "character"]
        }
    }
}

SKILL_TOOL = {
    "type": "function",
    "function": {
    "name": "Skill",
    "description": "Load a skill's instructions into the conversation",
    "parameters": {
            "type": "object",
            "required": ["name"],
            "properties": {
                "name": { "type": "string", "description": "The name of the skill to use" },
                "args": { "type": "string", "description": "Optional arguments for the skill" }
            }
        }
    }
}

def substitute_arguments(body, raw_args):
    raw_args = raw_args.strip()
    argv = raw_args.split()

    def repl(m):
        idx = m.group(1) if m.group(1) is not None else m.group(2)
        if idx is None:
            return raw_args
        i = int(idx)
        return argv[i] if i < len(argv) else ""

    return PLACEHOLDER_RE.sub(repl, body)

def read_tool(file_path):
    with open(file_path, "r") as f:
        return f.read()

def write_tool(file_path, content):
    parent = os.path.dirname(file_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(file_path, "w") as f:
        f.write(content)
    return f"Wrote {len(content)} characters to {file_path}"

def bash_tool(command):
    process = subprocess.run(
        command,
        text=True,
        capture_output=True,
        timeout=120,
        shell=True,
    )

    output = process.stdout + process.stderr
    if process.returncode != 0:
        output += f"\n[exit code: {process.returncode}]"
    return output


def language_id_for(lsp_client, abs_path):
    ext = os.path.splitext(abs_path)[1]
    return lsp_client.extension_to_language.get(ext)

def sync_document(lsp_client, abs_path):
    language_id = language_id_for(lsp_client, abs_path)
    if language_id is None:
        return

    uri = Path(abs_path).as_uri()
    with open(abs_path, "r", encoding = "utf-8") as f:
        text = f.read()

    if uri in DOCUMENT_VERSIONS:
        version = DOCUMENT_VERSIONS[uri] + 1
        lsp_client.notify(
            "textDocument/didChange",
            {
                "textDocument": {"uri": uri, "version": version},
                "contentChanges": [{"text": text}]
            }
        )
    else:
        version = 1
        lsp_client.notify(
            "textDocument/didOpen",
            {
                "textDocument": {
                    "uri": uri,
                    "languageId": language_id,
                    "version": version,
                    "text": text,
                }
            }
        )

    DOCUMENT_VERSIONS[uri] = version

def uri_to_relative_path(uri):
    path = unquote(urlparse(uri).path)
    return os.path.relpath(path, os.getcwd())

def ensure_open(lsp_client, abs_path):
    uri = Path(abs_path).as_uri()
    if uri not in DOCUMENT_VERSIONS:
        sync_document(lsp_client, abs_path)
    return uri

def prepare_lookup(lsp_client, args):
    abs_path = os.path.abspath(args["filePath"])
    uri = ensure_open(lsp_client, abs_path)
    position = {
        "line": args["line"] - 1,
        "character": args["character"] - 1,
    }
    return uri, position

def go_to_definition(lsp_client, args):
    uri, position = prepare_lookup(lsp_client, args)

    result = lsp_client.request(
        "textDocument/definition",
        {"textDocument": {"uri": uri}, "position": position},
    )

    if isinstance(result, list):
        if not result:
            return "No definition found"
        result = result[0]
    if not result:
        return "No definition found"

    target_uri = result.get("uri") or result.get("targetUri")
    target_range = result.get("range") or result.get("targetSelectionRange")
    start = target_range["start"]

    rel = uri_to_relative_path(target_uri)
    return f"Defined in {rel}:{start['line'] + 1}:{start['character'] + 1}"

def find_references(lsp_client, args):
    uri, position = prepare_lookup(lsp_client, args)

    result = lsp_client.request(
        "textDocument/references",
        {
            "textDocument": {"uri": uri},
            "position": position,
            "context": {"includeDeclaration": True},
        }
    )

    if not result:
        return "No references found"

    by_file = {}
    for loc in result:
        rel = uri_to_relative_path(loc["uri"])
        start = loc["range"]["start"]
        by_file.setdefault(rel, []).append(
            (start["line"] + 1, start["character"] + 1)
        )

    total = sum(len(v) for v in by_file.values())
    file_word = "file" if len(by_file) == 1 else "files"
    ref_word = "reference" if total == 1 else "references"

    lines = [f"Found {total} {ref_word} across {len(by_file)} {file_word}:"]
    for rel, positions in by_file.items():
        lines.append("")
        lines.append(f"{rel}:")
        for line_no, char_no in positions:
            lines.append(f"Line {line_no}:{char_no}")

    return "\n".join(lines)

def diagnostic_key(diag):
    start = diag["range"]["start"]
    return (start["line"], start["character"], diag.get("message", ""))

def collect_new_diagnostics(lsp_client):
    global LSP_CURSOR

    response = lsp_client.notifications(after=LSP_CURSOR, timeout_ms=0)
    LSP_CURSOR = response["cursor"]

    latest = {}
    for note in response.get("notifications", []):
        if note.get("method") != "textDocument/publishDiagnostics":
            continue
        params = note["params"]
        uri = params["uri"]
        version = params.get("version")

        if version is not None and DOCUMENT_VERSIONS.get(uri) != version:
            continue
        latest[uri] = params.get("diagnostics") or []

    new_by_file = {}
    for uri, diags in latest.items():
        previous = SHOWN_DIAGNOSTICS.get(uri, set())
        seen_now = set()
        new_items = []
        for diag in diags:
            key = diagnostic_key(diag)
            if key in seen_now:
                continue
            seen_now.add(key)
            if key not in previous:
                new_items.append((key[0] + 1, key[1] + 1, key[2]))

        SHOWN_DIAGNOSTICS[uri] = seen_now
        if new_items:
            new_by_file[uri_to_relative_path(uri)] = new_items

    if not new_by_file:
        return ""

    lines = ["<new-diagnostics>The following new diagnostic issues were detected. "
             "Use them as feedback to repair your edits:"]
    for rel, items in new_by_file.items():
        lines.append("")
        lines.append(f"{rel}:")
        for line_no, char_no, message in items:
            lines.append(f"[Line {line_no}:{char_no}] {message}")
    lines.append("</new-diagnostics>")
    return "\n".join(lines)


def lsp_tool(lsp_client, args):
    operation = args.get("operation")
    if operation == "goToDefinition":
        return go_to_definition(lsp_client, args)
    if operation == "findReferences":
        return find_references(lsp_client, args)
    return f"Unsupported LSP operation: {operation}"

def split_frontmatter(text):
    text = text.lstrip("\ufeff")
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None, text
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            return "\n".join(lines[1:i]), "\n".join(lines[i + 1:])
    return None, text


def simple_yaml(fm_text):
    data, key, buf = {}, None, []

    def flush():
        if key is not None:
            data[key] = " ".join(s.strip() for s in buf if s.strip())

    for line in fm_text.splitlines():
        if line[:1] in (" ", "\t") and key is not None:
            buf.append(line)
            continue
        if ":" in line:
            flush()
            k, _, v = line.partition(":")
            key, buf = k.strip(), []
            v = v.strip()
            if v in (">", "|", ">-", "|-"):
                continue
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                v = v[1:-1]
            buf.append(v)
    flush()
    return data


def parse_frontmatter(fm_text):
    if yaml is not None:
        data = yaml.safe_load(fm_text)
        return data if isinstance(data, dict) else {}
    return simple_yaml(fm_text)


def discover_skills(base=SKILLS_DIR):
    skills = []
    if not base.is_dir():
        return skills
    for folder in sorted(base.iterdir()):
        skill_file = folder / "SKILL.md"
        if not folder.is_dir() or not skill_file.is_file():
            continue
        try:
            fm_text, _body = split_frontmatter(skill_file.read_text(encoding="utf-8"))
            meta = parse_frontmatter(fm_text) if fm_text else {}
        except Exception:
            continue
        skills.append({
            "name": folder.name,
            "description": str(meta.get("description", "")).strip(),
            "context": str(meta.get("context", "")).strip(),
            "path": skill_file,
            "body": _body.strip(),
        })
    return skills


def build_skills_prompt(skills):
    lines = ["You have access to the following skills:", ""]
    for s in skills:
        lines.append(f"- {s['name']}: {s['description']}")
    lines.append("")
    lines.append(
        "If a skill matches the users request call the skill tool with its name\n"
        "and follow the instructions it returns."
    )
    return "\n".join(lines)


def resolve_skill_invocation(prompt, skills):
    by_name = {s["name"]: s for s in skills}
    tokens = prompt.split()

    matched = []
    i = 0
    while i < len(tokens) and tokens[i].startswith("/"):
        skill = by_name.get(tokens[i][1:])
        if skill is None:
            break
        if skill.get("context") == "fork" and matched:
            break
        matched.append(skill)
        i += 1
        if skill.get("context") == "fork":
            break

    if not matched:
        return []

    arg_text = " ".join(tokens[i:])
    return [skill_message(s, arg_text) for s in matched]


def skill_message(skill, arg_text):
    body = substitute_arguments(skill["body"], arg_text)
    folder = skill["path"].parent.as_posix()  # .claude/skills/apple
    return (
        f"Skill: {skill['name']} (located at {folder})\n"
        "Paths in the instructions below are relative to that folder.\n\n"
        f"{body}"
    )


def run_agent(client, messages, tools, lsp_client=None, skills=None):
    while True:
        chat = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools
        )

        if not chat.choices:
            raise RuntimeError("no choices in response")

        message = chat.choices[0].message
        messages.append(message.model_dump(exclude_none=True))

        if not message.tool_calls:
            return message.content or ""

        for call in message.tool_calls:
            try:
                tool_args = json.loads(call.function.arguments)
                result = execute_tool(
                    call.function.name, tool_args, lsp_client, skills, client, tools
                )
            except Exception as e:
                result = f"Error: {e}"

            print(f"[tool] {call.function.name}", file=sys.stderr)
            messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": result}
            )

        if lsp_client is not None:
            feedback = collect_new_diagnostics(lsp_client)
            if feedback and messages[-1]["role"] == "tool":
                messages[-1]["content"] += "\n\n" + feedback


def skill_tool(skills, args, client, tools, lsp_client):
    name = args.get("name", "").lstrip("/")
    for s in skills:
        if s["name"] != name:
            continue
        message = skill_message(s, args.get("args", "") or "")
        if s.get("context") != "fork":
            return message

        sub_tools = [t for t in tools if t["function"]["name"] != "Skill"]
        sub_messages = [{"role": "user", "content": message}]
        answer = run_agent(client, sub_messages, sub_tools, lsp_client, skills)
        return f"Skill {name} ran in a separate context and returned: {answer}"
    return f"Unknown skill: {name}"
    

def execute_tool(name, args, lsp_client=None, skills=None, client=None, tools=None):
    # print(f"[debug] {name} {args}", file=sys.stderr)
    if name == "Read":
        return read_tool(args["file_path"])
    if name == "Write":
        result = write_tool(args["file_path"], args["content"])
        if lsp_client is not None:
            sync_document(lsp_client, os.path.abspath(args["file_path"]))
        return result
    if name == "Bash":
        return bash_tool(args["command"])
    if name == "Skill":
        return skill_tool(skills or [], args, client, tools or [], lsp_client)
    if name == "LSP" and lsp_client is not None:
        return lsp_tool(lsp_client, args)
    raise RuntimeError(f"Unknown tool: {name}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set. CodeCrafters sets it when you run `codecrafters test` or `codecrafters submit`. To run your program directly, set it to your own OpenRouter key.")

    lsp_client = LSPClient.from_environment()
    tools = list(TOOLS)
    if lsp_client is not None:
        print("LSP client is connected", file = sys.stderr)
        tools.append(LSP_TOOL)

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    messages = []
    skills = discover_skills()
    if skills:
        tools.append(SKILL_TOOL)
        messages.append({"role": "system", "content": build_skills_prompt(skills)})

    bodies = resolve_skill_invocation(args.p, skills)
    if bodies:
        for body in bodies:
            messages.append({"role": "user", "content": body})
    else:
        messages.append({"role": "user", "content": args.p})

    print(run_agent(client, messages, tools, lsp_client, skills))


    # You can use print statements as follows for debugging, they'll be visible when running tests.
    print("Logs from your program will appear here!", file=sys.stderr)

    # TODO: Uncomment the following line to pass the first stage
    # print(chat.choices[0].message.content)


if __name__ == "__main__":
    main()
