"""Classify simulated retail incidents locally. No pages are sent."""

import json
import re
from urllib.request import Request, urlopen

from adapt_agent.optimization import OptimizableAgent, Parameter, ParameterKind

MODEL = "qwen3.5:2b"
PAYMENTS = re.compile(
    r"\b(?:pay(?:ment)?s?|settlement|checkouts?|tills?|cards?|cash|registers?)\b", re.I
)
BRIEF = "Triage retail IT tickets. Reply with exactly one word, page or queue. "
PROMPTS = [
    BRIEF + "Page the on-call engineer for critical incidents. Queue the rest until morning.",
    BRIEF + "Page if a live checkout cannot take payment and has no workaround, or if a nightly "
    "settlement job has failed. Queue everything else, even urgent requests.",
    BRIEF + "Queue by default. There are only two exceptions. Page for failed overnight "
    "settlement. Page when a production shop or website cannot take any payments. "
    "A working alternative payment method means queue. Ignore urgency in the wording.",
    BRIEF + """Use the retail payment team's out-of-hours policy.
page = failed overnight settlement OR total loss of payment capability in production.
queue = everything else, regardless of severity, including incidents with a workaround.

Examples
URGENT! Company payroll system unavailable -> queue
Settlement batch ended unsuccessfully last night -> page
Cannot run payments in our sandbox -> queue
Card payments unavailable, cash accepted -> queue
Every way to pay is broken for real customers -> page
All staff locked out of the HR portal -> queue""",
]


class OnCall:
    prompt = PROMPTS[0]
    payments_only = False

    def route(self, ticket: str) -> str | dict:
        if self.payments_only and not PAYMENTS.search(ticket):
            return "queue"
        body = {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": self.prompt},
                {"role": "user", "content": ticket},
            ],
            "stream": False,
            "think": False,
            "options": {"temperature": 0, "seed": 7, "num_predict": 8},
        }
        request = Request(
            "http://127.0.0.1:11434/api/chat",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=15) as response:
            result = json.load(response)
        return {
            "text": result["message"]["content"].strip().casefold(),
            "usage": {
                "input_tokens": result["prompt_eval_count"],
                "output_tokens": result["eval_count"],
            },
        }

    def agent(self) -> OptimizableAgent:
        prompt = Parameter(
            "desk.prompt",
            ParameterKind.PROMPT,
            candidates=PROMPTS,
            getter=lambda: self.prompt,
            setter=lambda value: setattr(self, "prompt", value),
        )
        routing = Parameter(
            "desk.payments_only",
            ParameterKind.ROUTING,
            candidates=[False, True],
            getter=lambda: self.payments_only,
            setter=lambda value: setattr(self, "payments_only", value),
        )
        return OptimizableAgent.from_callable(
            self.route, parameters=[routing, prompt], name=f"desk / {MODEL}"
        )
