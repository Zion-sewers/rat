"""Minimal stdio MCP-shaped server for chaos-mitm integration tests.

Answers every request that carries an id. tools/call results echo the tool
name; other methods get an empty result. One notification is emitted before
the first response so pass-through of non-response traffic is exercised.
"""

import json
import sys

notified = False
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    message = json.loads(line)
    if "id" not in message:
        continue
    if not notified:
        print(json.dumps({"jsonrpc": "2.0", "method": "notifications/progress",
                          "params": {"progress": 0}}), flush=True)
        notified = True
    if message.get("method") == "tools/call":
        tool = message.get("params", {}).get("name", "?")
        result = {
            "content": [{"type": "text", "text": f"ok:{tool}"}],
            "value": "original",
            "isError": False,
        }
    else:
        result = {}
    print(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}),
          flush=True)
