# Does the code interpreter help?

Two agents answer the same questions about a shop's records, with the same model,
prompt and tools. One calls the tools itself. The other has them behind `run_code`,
the harness's [code interpreter](../../docs/harness.md#code-interpreter), and has to
write Python to use them. This measures which gets more right, and what each spends.

**It has not been run on a real model yet.** The result decides what happens to the
rest of [the interpreter's plan](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/design/interpreter.md).

## Run it on a local model

From the repository root, with [Ollama](https://ollama.com) installed:

```bash
pip install -e ".[monty,openai]"
ollama pull qwen3.5:2b
OLLAMA_CONTEXT_LENGTH=32768 ollama serve      # stop Ollama first if it is running
```

Then, in another terminal, try 8 tasks:

```bash
python -m examples.interpreter_benchmark --model ollama:qwen3.5:2b \
  --split dev --output dist/interpreter/dev
```

If that looks right, make the run that counts:

```bash
python -m examples.interpreter_benchmark --model ollama:qwen3.5:2b \
  --split test --output dist/interpreter/test
```

It has 96 tasks, so expect it to take about 12 times as long as the first. You can
stop it with Ctrl+C, and the same command carries on from there.

The context length matters. On many machines Ollama gives a model 4,096 tokens, and
a longer conversation is cut or refused. The agent that calls its tools directly
reads far more, so it alone would suffer. The benchmark checks, and will not start
with less than 32,768.

## The tasks

Each has a shop of its own, with 20 to 40 orders, and one right answer.

| Kind | Example | What it takes |
| --- | --- | --- |
| `total` | What do the orders from 2026-01 that are delivered come to? | One call, then arithmetic |
| `find` | Which delivered orders took more than 12 days to arrive? | A call for each delivered order |
| `join` | What do the orders placed by gold customers come to? | A call for each customer, then arithmetic |
| `lookup` | Which courier carried order ORD-1415? | One call. The control: code should not help |

An answer has to be exact: to the penny, the same ids, or the same word.

## The verdict

These rules were fixed before any run. The interpreter passes if **both** hold on the
96 tasks:

1. **It is no less accurate.** A paired test has to show that it gets less than 10
   points fewer right (`compare_rows(margin=0.10)`, at 5%). No sign of a difference is
   not enough.
2. **It spends at least 30% fewer tokens** on the 72 tasks over many records.

There is no verdict if neither agent gets half the tasks right, as they are then
beyond the model.

- A reply that is cut off, or a tool call the server cannot read, is a wrong answer.
  The pair is left out of the token count, since stopping early saves nothing.
- Any other error stops the benchmark, so that an outage counts against neither agent.
- With 96 tasks, two agents that are equally good but differ on one task in ten pass
  the first rule about nine times in ten. If they differ on one in five, it is about
  two in three. So a narrow failure on accuracy is weak evidence.

## If it fails

Change the words that describe `run_code`, once. Try them out on `dev`, whose
`transcripts.jsonl` shows what the model did, then judge them on fresh tasks:

```bash
python -m examples.interpreter_benchmark --model ollama:qwen3.5:2b \
  --split retest --description words.txt --output dist/interpreter/retest
```

`test` refuses new words and `retest` requires them, so that a verdict never comes
from tasks the words were tuned on.

## Run it on a hosted model

This sends the made-up records to the provider and costs money, so it needs your
prices and a limit. The key is read from the provider's usual environment variable.

```bash
python -m examples.interpreter_benchmark --model PROVIDER:MODEL --split dev \
  --usd-per-million INPUT OUTPUT --max-usd 1 --output dist/interpreter/hosted
```

The limit covers the whole output folder, and can be raised when you carry on. A run
stopped part-way by the limit is made again, so what it spent is not in the total.
Use `--settings '{"temperature": 0}'` to pass request settings, if the model takes them.

## What it cannot tell you

- **Tokens are not quite cost.** Each turn's input is counted in full. Many providers
  charge less for input they have cached, which helps the direct agent.
- **The tasks suit code.** Three kinds in four are over many records. The table in
  `report.md` shows each kind apart, so read it against the work you have in mind.
- **It is one model.** A small model may fail at writing Python that a larger one
  would get right.
