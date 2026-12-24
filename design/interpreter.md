# Code interpreter: what comes next

**Status:** the interpreter is built (`adapt_agent/harness/interpreter.py`);
everything below is a proposal · **Date:** 24 December 2026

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

Steps 3 to 6 wait for the benchmark. Steps 5 and 6 do not depend on 3 or 4.

### 1. Golden rows leave `run_code` out

`harvest` writes the exact code into `expected_tools`, so a run that makes the same
calls with different code scores 0.67 on `tool_call_args_match`. Leave the
`run_code` call out and keep the calls the code made. Rows like that scored 1.0 on
`tool_called`, `tool_call_args_match` and `tool_sequence`, for an agent that used
the interpreter and for one that called the tools directly. The benchmark needs
that.

The loop marks the interpreter's call with `ToolCall.type`, a field the record
already carries, so that `harvest` need not guess from the name.

**Done when:** a row harvested from an interpreter run scores 1.0 for a run that
makes the same calls directly.

### 2. The benchmark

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
tools". Proposal: step 3 belongs in the harness, since only the loop can answer file
operations, and the tools here go in a package of their own. The harness stays small,
and the set can grow at its own pace.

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
  store must be private. Decide before building.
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

## To decide

1. **Where step 4 lives:** a package of its own (proposed), or the harness, dropping
   the non-goal.
2. **What the benchmark runs on:** which hosted model, and how much it may spend.
3. **Whether step 6 is wanted:** it is the largest, and only helps agents that use
   `approve=DEFER`. Otherwise, offering those tools to the agent directly is enough.
