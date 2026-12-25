# Code interpreter: what comes next

**Status:** the interpreter (`adapt_agent/harness/interpreter.py`), step 1 and the
benchmark of step 2 are built, but the benchmark has not been run on a real model; the
rest is planned · **Date:** 24 December 2026

`CodeInterpreter` runs the model's Python in Monty and puts every call that code
makes through the gate. This plan covers what it needs to fit the rest of the
harness: evals, files, command-line-style tools, tool sources, and pausing.

One rule holds throughout: **the sandbox has one way out, a governed tool call.**
Each step below adds something the code can reach, and none adds a second route.

## What was tried first

Against Monty 1.7.0, on 24 December 2026:

| Question | Finding |
| --- | --- |
| Can file access go through the gate? | Yes. `open()`, `Path.read_text()`, `iterdir()` and the rest all come to the harness before anything is read, with `..` already resolved. The harness can answer them itself, with no folder mounted. Reading, looping over lines, `csv.reader` and `iterdir` then worked as usual. |
| Would mounting a folder with Monty do? | Only partly. The gate could check each path, but Monty hands the contents straight to the code, so nothing screens them. |
| Can code pause for a person? | Yes. Stopped in the middle of a call, the sandbox saved to about 8 KB in under 1 ms, and carried on in a new worker with its variables. |
| Are saved sandboxes checked? | No. Monty loaded one with a byte changed. Its docs say to load only trusted ones. |
| Can tools be grouped? | Yes. After `import files`, a call to `files.search(...)` arrives under that name. |
| What could it save? | At best, a lot. For 50 lookups the model read 466,000 characters making one call a turn, 13,800 making them all in one turn, and about 1,800 with `run_code`, its description included. The task was picked to suit it, and a script played the model. |

## Steps

| Step | What | Size | Needs |
| --- | --- | --- | --- |
| 1 | Golden rows leave `run_code` out | Small | |
| 2 | Benchmark, with and without the interpreter | Medium | 1 |
| 3 | Files, as governed calls | Medium | 2 |
| 4 | A short set of tools | Medium | 3 |
| 5 | MCP and dotfetch tools in code | Medium | 2 |
| 6 | Pausing part-way through code | Large | 2 |

Steps 3 to 6 wait for the benchmark, and step 6 also for an agent that needs it.
Steps 5 and 6 do not depend on 3 or 4.

### 1. Golden rows leave `run_code` out

*Status: built.*

`harvest` wrote the exact code into `expected_tools`, so a run that made the same
calls with different code scored 0.67 on `tool_call_args_match`. It now leaves the
`run_code` call out and keeps the calls the code made. The loop marks the
interpreter's call with `ToolCall.type`, a field the record already carried, so that
nothing has to guess from the name.

One thing was not in the plan. `tool_sequence` in its `exact` and `no_extra` modes
counted `run_code` as an extra call and failed the run, so it now skips that call
unless the row names it.

**Done when:** a row harvested from an interpreter run scores 1.0 for a run that
makes the same calls directly.

### 2. The benchmark

*Status: built, in [`examples/interpreter_benchmark`](../examples/interpreter_benchmark/README.md).
Not yet run on a real model. Building it settled three things, before any run:*

- *"No less accurate" means shown to be less than 10 points worse, by the paired test
  with a margin. Finding no difference would have been too easy to pass.*
- *There are 96 tasks. With 32, two equally good agents would pass that test less than
  half the time.*
- *There is no verdict if neither agent gets half the tasks right.*

Same tasks, tools, gate and model, and two agents: one that calls the tools
directly, one that has them behind `run_code`.

- **Tasks:** totals over many records, finding the few that match, joining two
  sources, and, as a control, single lookups where code should not help.
- **Measured:** correct answers, tokens, turns, cost, and how often the code failed.
- **Models:** the small local model the other benchmarks use, and one hosted model.
  Writing code for a subset of Python may be beyond the small one, which is worth
  knowing.
- **The test, fixed in advance:** the interpreter is no less accurate, by the paired
  test the optimiser uses, and spends at least 30% fewer tokens on the tasks over
  many records.

If it fails, tune `run_code.description` once and run it again on held-out tasks. If
it fails again, stop here: the interpreter stays as it is, for arithmetic.

**Done when:** the results are written up, whichever way they go.

### 3. Files, as governed calls

```python
CodeInterpreter(tools=[...], files=Folder("reports", at="/data"))
```

The code uses ordinary Python (`open("/data/june.csv")`). The harness answers each
file operation as a call to a tool:

| In the code | Checked as |
| --- | --- |
| `open(p).read()`, `Path(p).read_text()` | `read_file(path)` |
| `iterdir()`, `glob()`, `exists()`, `stat()` | `list_files(path)` |
| Writing, moving, deleting | Refused, in the first version |

Policy rules, approval, the result screen, taint and the run log then work on files
with nothing new to learn. `Folder(untrusted=True)` is the default, as for an MCP
server.

- The harness reads the file, so it has to keep to the folder: no links out of it,
  and a limit on size.
- An unanswered `glob()` came back empty rather than failing. Every operation needs
  an answer or an error, and a test that says so.
- Each operation counts towards Monty's 1,000 calls a sandbox, and `max_tool_calls`.

**Done when:** a policy rule on a path stops `open()`, and withheld contents never
reach the code.

### 4. A short set of tools

The model can already sort, count, slice and parse JSON inside the sandbox, so
copies of `sort`, `uniq`, `head` or `jq` would add nothing. That leaves what the
sandbox cannot do:

| Tool | Why not in the sandbox |
| --- | --- |
| `search_files(pattern, path)` | Reading every file into the sandbox to search it is slow and spends calls |
| `http_get(url)` | No network. Allowed hosts only, and untrusted |
| One tool for each program wanted (`git_log`, `ruff_check`) | No processes. Typed arguments, no shell, a timeout |

There is no `shell(command)`: the gate would see one string, so a policy could say
little about it.

**This meets a non-goal.** `design/harness.md` rules out "built-in file or shell
tools". Step 3 belongs in the harness, since only the loop can answer file operations.
The tools here go in a package of their own.

### 5. MCP and dotfetch tools in code

`CodeInterpreter(tools=[MCPServer...])`, with a server's tools grouped as a module:
`import github; github.list_issues(...)`. The policy name stays
`mcp__github__list_issues`.

- The interpreter loads after the other sources.
- A server writes its own tool descriptions, so each is screened before it joins the
  description of `run_code`, and one that is blocked is left out.
- Code wants data where the model wants text, so a call from code gets the server's
  structured result when there is one.

### 6. Pausing part-way through code

Under `approve=DEFER`, a call from code that needs approval is refused today. It could
wait instead: save the sandbox in the checkpoint, pause the run, and on resume check
the call with the gate again, run it, and hand the code its answer. The nearest thing
in the harness is a sub-agent that pauses inside its parent's call, which `resume.py`
already handles. Deferred tools and sub-agents could then be called from code too.

- **Trust.** A checkpoint is already trusted input, but this one also holds the state
  of an interpreter, and Monty does not check it. Sign it, or say plainly that the
  store must be private. That is still to be decided.
- **Upgrades.** Monty does not promise to read an older version's sandbox. Record the
  version, and answer the call as not run if it will not load.
- **Size.** A saved sandbox grows with its variables. Above a limit, refuse as today.

**Done when:** a run paused in one process finishes in another, with the variables it
had, and a changed or outdated checkpoint fails cleanly.

## Later

- `asyncio.gather` over `parallel_safe` tools. Monty supports it.
- Variables that last between the runs of a session, saved the same way as in step 6.
- The seven framework integrations. The checks on a call live in the harness's loop,
  so this means moving them somewhere both can use. Only worth it if step 2 goes well.

## Decisions

| Question | Decision | Why |
| --- | --- | --- |
| **Where step 4 lives** | A package of its own | It keeps the non-goal, and the set can grow without the harness growing with it. |
| **What the benchmark runs on** | The local `qwen3.5:2b` first; a hosted model only with a key and a limit on spending | The local run is free, and the other benchmarks already use that model. It cannot settle the question alone if the model is too small to write the code. |
| **Whether to build step 6** | Not until an agent needs it | It is the largest step and the only one that adds to what a checkpoint is trusted with. A tool that needs approval can be offered to the agent directly, which pauses today. |
