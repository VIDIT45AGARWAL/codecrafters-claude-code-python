import argparse
import json
import os
import subprocess
import sys

from openai import OpenAI
from app.lsp_client import LSPClient

# CodeCrafters sets OPENROUTER_API_KEY and OPENROUTER_BASE_URL when it runs your tests.
# To run your program locally, set OPENROUTER_API_KEY to your own OpenRouter key.
API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")

# CodeCrafters sets OPENROUTER_MODEL to anthropic/claude-haiku-4.5 when it runs your tests. Locally, you can set it to any model.
MODEL = os.getenv("OPENROUTER_MODEL", default="anthropic/claude-haiku-4.5")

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
            "enum": ["goToDefinition"]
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

def lsp_tool(lsp_client, args):
    return "LSP is not implemented yet"

def execute_tool(name, args, lsp_client=None):
    if name == "Read":
        return read_tool(args["file_path"])
    if name == "Write":
        return write_tool(args["file_path"], args["content"])
    if name == "Bash":
        return bash_tool(args["command"])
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

    messages = [{ "role": "user", "content": args.p}]

    while True:
        chat = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
        )

        if not chat.choices or len(chat.choices) == 0:
            raise RuntimeError("no choices in response")

        message = chat.choices[0].message
        messages.append(message.model_dump(exclude_none=True))

        if not message.tool_calls:
            print(message.content)
            return

        for call in message.tool_calls:
            try:
                tool_args = json.loads(call.function.arguments)
                result = execute_tool(call.function.name, tool_args, lsp_client)
            except Exception as e:
                result = f"Error: {e}"

            print(f"[tool] {call.function.name}", file=sys.stderr)

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": result
                }
            )




    # You can use print statements as follows for debugging, they'll be visible when running tests.
    print("Logs from your program will appear here!", file=sys.stderr)

    # TODO: Uncomment the following line to pass the first stage
    # print(chat.choices[0].message.content)


if __name__ == "__main__":
    main()
