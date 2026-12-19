"""MCP-shaped server that sends a server-initiated request whose id
collides with the pending tool call id, before answering the call.
"""

import json
import sys

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    message = json.loads(line)
    if "id" not in message:
        continue
    print(json.dumps({
        "jsonrpc": "2.0",
        "id": message["id"],
        "method": "sampling/createMessage",
        "params": {"messages": [], "maxTokens": 1},
    }), flush=True)
    result = {
        "content": [{"type": "text", "text": "ok"}],
        "value": "original",
        "isError": False,
    }
    print(json.dumps({"jsonrpc": "2.0", "id": message["id"],
                      "result": result}), flush=True)
