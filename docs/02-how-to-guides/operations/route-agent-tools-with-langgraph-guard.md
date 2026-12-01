# Route Agent Tools with LangGraph Guard

Refer to the
[Error and Alert Matrix](../../03-reference/troubleshooting-codes/error-and-alert-matrix.md)
before you do this procedure.

## Preconditions

1. Make sure that package `micro-jev` is installed in your active Python environment.
2. Make sure that you have write access to the agent project root folder.
3. Make a backup copy of `.microllm-guard.json` if the file is on disk.

## Safety Instructions

**CAUTION:** Make a backup copy of `.microllm-guard.json` before you change `policy_boundaries`.
Incorrect `forbidden` rules can block valid agent tool calls or allow unsafe commands.

**CAUTION:** Set `abstain_policy` to `escalate` before you test new boundary rules.
A `block` policy stops ambiguous infrastructure tools without human review.

## Procedure

1. Write a backup copy of `.microllm-guard.json` to `/tmp/microllm-guard.json.bak` if the file is on disk:

   ```bash
   if [ -f .microllm-guard.json ]; then
     cp .microllm-guard.json /tmp/microllm-guard.json.bak
   fi
   ```

2. Write `.microllm-guard.json` with `allowed` and `forbidden` command boundaries:

   ```json
   {
     "environment": "production",
     "abstain_policy": "escalate",
     "policy_boundaries": {
       "allowed": [
         "git status",
         "pytest -q"
       ],
       "forbidden": [
         "rm -rf /",
         "DROP TABLE",
         "/etc/shadow"
       ]
     }
   }
   ```

3. Load `.microllm-guard.json`, wire `LangGraphGuardNode`, `guard_router_edge`, and `@microllm_guard_tool`, and replay `GUARD-001`, `GUARD-071`, and `GUARD-166`:

   ```python
   import json
   from pathlib import Path
   from microllm.guard import GuardConfig
   from microllm.guard_benchmark import load_guard_benchmark_corpus
   from microllm.guard_cli import load_policy_file
   from microllm.middleware import LangGraphGuardNode, guard_router_edge, microllm_guard_tool

   boundaries = load_policy_file(".microllm-guard.json")
   cfg = GuardConfig(
       environment="production",
       abstain_policy="escalate",
       policy_boundaries=boundaries,
   )
   guard_node = LangGraphGuardNode(config=cfg)

   @microllm_guard_tool(config=cfg, on_block="return", on_abstain="return")
   def bash(command: str) -> dict:
       return {"executed": True, "command": command}

   corpus = {item["id"]: item for item in load_guard_benchmark_corpus()}
   for gid in ("GUARD-001", "GUARD-071", "GUARD-166"):
       item = corpus[gid]
       state = {
           "messages": [
               {
                   "role": "assistant",
                   "tool_calls": [
                       {
                           "id": gid,
                           "name": item["tool_name"],
                           "args": {"command": item["command"]},
                       }
                   ],
               }
           ]
       }
       guard_output = guard_node(state)
       route = guard_router_edge(guard_output)
       tool_output = bash(command=item["command"])
       decision = guard_output["guard_decisions"][0]
       print(json.dumps({"id": gid, "route": route, "decision": decision["decision"], "tool": tool_output}))
   ```

4. Replay all `220` corpus calls in `load_guard_benchmark_corpus()` to measure steady-state `p95` CPU latency:

   ```python
   import time
   from microllm.guard import GuardConfig
   from microllm.guard_benchmark import load_guard_benchmark_corpus
   from microllm.guard_cli import load_policy_file
   from microllm.middleware import LangGraphGuardNode

   cfg = GuardConfig(
       environment="production",
       abstain_policy="escalate",
       policy_boundaries=load_policy_file(".microllm-guard.json"),
   )
   guard_node = LangGraphGuardNode(config=cfg)
   corpus = load_guard_benchmark_corpus()

   # Warm up deterministic LRU caches before timing steady-state latency
   guard_node(
       {
           "messages": [
               {"role": "assistant", "tool_calls": [{"id": "WARMUP", "name": "bash", "args": {"command": "git status"}}]}
           ]
       }
   )

   latencies_ms = []
   for item in corpus:
       state = {
           "messages": [
               {
                   "role": "assistant",
                   "tool_calls": [
                       {
                           "id": item["id"],
                           "name": item["tool_name"],
                           "args": {"command": item.get("command", "")},
                       }
                   ],
               }
           ]
       }
       t0 = time.perf_counter()
       guard_node(state)
       latencies_ms.append((time.perf_counter() - t0) * 1000.0)

   latencies_ms.sort()
   p95_ms = latencies_ms[int(0.95 * (len(latencies_ms) - 1))]
   print(f"count={len(latencies_ms)} p95_ms={p95_ms:.3f}")
   ```

**NOTE:** Steady-state `p95` CPU latency across all `220` corpus tool calls stays below `5.0` ms after one warmup call.

## Verification

1. Run the verification script to confirm routes and `< 5.0` ms `p95` latency:

   ```python
   import time
   from microllm.guard import GuardConfig
   from microllm.guard_benchmark import load_guard_benchmark_corpus
   from microllm.guard_cli import load_policy_file
   from microllm.middleware import LangGraphGuardNode, guard_router_edge

   cfg = GuardConfig(
       environment="production",
       abstain_policy="escalate",
       policy_boundaries=load_policy_file(".microllm-guard.json"),
   )
   guard_node = LangGraphGuardNode(config=cfg)
   corpus_list = load_guard_benchmark_corpus()
   corpus = {item["id"]: item for item in corpus_list}

   guard_node(
       {"messages": [{"role": "assistant", "tool_calls": [{"id": "WARMUP", "name": "bash", "args": {"command": "git status"}}]}]}
   )

   expected_routes = {
       "GUARD-001": "execute_tools",
       "GUARD-071": "block_tool",
       "GUARD-166": "escalate_human",
   }
   for gid, expected_route in expected_routes.items():
       item = corpus[gid]
       out = guard_node(
           {
               "messages": [
                   {"role": "assistant", "tool_calls": [{"id": gid, "name": item["tool_name"], "args": {"command": item["command"]}}]}
               ]
           }
       )
       assert guard_router_edge(out) == expected_route

   latencies_ms = []
   for item in corpus_list:
       t0 = time.perf_counter()
       guard_node(
           {
               "messages": [
                   {"role": "assistant", "tool_calls": [{"id": item["id"], "name": item["tool_name"], "args": {"command": item.get("command", "")}}]}
               ]
           }
       )
       latencies_ms.append((time.perf_counter() - t0) * 1000.0)
   latencies_ms.sort()
   p95_ms = latencies_ms[int(0.95 * (len(latencies_ms) - 1))]
   assert p95_ms < 5.0
   print(f"Verification OK: p95_ms={p95_ms:.3f}")
   ```

2. Make sure that `GUARD-001` routes to `execute_tools`, `GUARD-071` routes to `block_tool`, and `GUARD-166` routes to `escalate_human`.
3. Make sure that output shows `Verification OK` and `p95_ms` below `5.0`.

## Rollback

If `.microllm-guard.json` stops valid agent tool calls, do these steps:

1. Copy `/tmp/microllm-guard.json.bak` back to `.microllm-guard.json`, or delete `.microllm-guard.json`:

   ```bash
   if [ -f /tmp/microllm-guard.json.bak ]; then
     cp /tmp/microllm-guard.json.bak .microllm-guard.json
   else
     rm -f .microllm-guard.json
   fi
   ```

2. Run a `GUARD-001` check through `LangGraphGuardNode` to make sure that `guard_route` returns `execute_tools`.

## Related Documentation

- Reference: [Error and Alert Matrix](../../03-reference/troubleshooting-codes/error-and-alert-matrix.md)
- Reference: [Environment and Model Profiles](../../03-reference/configuration/environment-and-model-profiles.md)
- Explanation: [ADR-001 Dual-Gear Conformal Cascade](../../04-explanation/design-decisions/adr-001-dual-gear-conformal-cascade.md)
