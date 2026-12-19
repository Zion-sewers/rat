"""MCP-shaped server that answers two tool calls in reverse order.

Reads until it holds two requests, then responds to the second first.
Used to prove fault firing does not depend on response arrival order.
"""

import json
import sys

pending = []
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    message = json.loads(line)
    if "id" not in message:
        continue
    pending.append(message)
    if len(pending) == 2:
        for request in reversed(pending):
            tool = request.get("params", {}).get("name", "?")
            result = {
                "content": [{"type": "text", "text": f"ok:{tool}"}],
                "value": "original",
                "isError": False,
            }
            print(json.dumps({"jsonrpc": "2.0", "id": request["id"],
                              "result": result}), flush=True)
        pending = []
