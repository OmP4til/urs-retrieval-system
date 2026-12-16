"""
The one way this app talks to Claude.

Optional and off by default: nothing is sent unless ``URS_CLAUDE_ENABLED=true``. Anything passed to
``ask`` leaves this computer for Anthropic's API, and URS text is confidential, so a feature that
uses it must send only what it needs.

Every request is priced and recorded (``utils/claude_usage.py``), and no new request is sent once
this calendar month's total reaches ``URS_CLAUDE_MONTHLY_BUDGET_USD``. That total is this app's own
estimate: a request already running can take it slightly over, and the Claude Console is the
record of what was really charged.

The SDK is imported only when a request is made, so the app runs without the package installed.
It finds its own credentials: ``ANTHROPIC_API_KEY``, or an ``ant auth login`` sign-in.

    client = ClaudeClient()
    reply = client.ask("check-match", system=INSTRUCTIONS, prompt=text, schema=SCHEMA)
    reply.data        # the answer, matching the schema
    reply.cost_usd    # what it cost
"""

import json
from dataclasses import dataclass
from typing import Any, Dict, Optional

import config
from utils.claude_usage import ClaudeUsageStore, month_start

# US dollars per million tokens: (input, output, cache read, cache write).
PRICES = {
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-sonnet-5": (2.00, 10.00, 0.20, 2.50),
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-opus-4-8": (5.00, 25.00, 0.50, 6.25),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),     # prompts up to 100K tokens
}

# Models that can hand a declined request to another model within the same call.
_HAS_FALLBACK = ("claude-sonnet-5-5", "claude-opus-5-5")
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ClaudeError(RuntimeError):
    """A request to Claude did not produce a usable answer."""


class ClaudeUnavailable(ClaudeError):
    """Claude is switched off, not installed, or cannot be signed in to."""


class ClaudeBudgetReached(ClaudeError):
    """This month's spending limit is used up."""


@dataclass
class ClaudeReply:
    text: str
    data: Any               # parsed answer when a schema was given, else None
    model: str              # the model that answered
    input_tokens: int
    output_tokens: int
    cost_usd: float


def cost_of(model: str, input_tokens: int, output_tokens: int,
            cache_read_tokens: int = 0, cache_write_tokens: int = 0) -> float:
    """The price of one request. A model not in the table is priced at the dearest one in it."""
    rates = PRICES.get(model) or max(PRICES.values())
    tokens = (input_tokens, output_tokens, cache_read_tokens, cache_write_tokens)
    return sum(count * rate for count, rate in zip(tokens, rates)) / 1_000_000


class ClaudeClient:
    def __init__(self, usage=None, sdk_client=None, enabled: Optional[bool] = None,
                 model: Optional[str] = None, effort: Optional[str] = None,
                 monthly_budget_usd: Optional[float] = None):
        self.enabled = config.CLAUDE_ENABLED if enabled is None else enabled
        self.model = model or config.CLAUDE_MODEL
        self.effort = effort or config.CLAUDE_EFFORT
        self.monthly_budget_usd = (config.CLAUDE_MONTHLY_BUDGET_USD
                                   if monthly_budget_usd is None else monthly_budget_usd)
        self.usage = usage or ClaudeUsageStore()
        self._sdk_client = sdk_client

    def spent_this_month(self) -> float:
        return self.usage.spent_since(month_start())

    def _client(self):
        if self._sdk_client is None:
            try:
                import anthropic
            except ImportError as exc:
                raise ClaudeUnavailable(
                    "The 'anthropic' package is not installed: pip install -r requirements.txt"
                ) from exc
            self._sdk_client = anthropic.Anthropic()
        return self._sdk_client

    def _check_allowed(self) -> None:
        if not self.enabled:
            raise ClaudeUnavailable("Claude is switched off. Set URS_CLAUDE_ENABLED=true in .env.")
        if self.model not in PRICES:
            raise ClaudeUnavailable(
                f"No price is known for model '{self.model}', so its cost cannot be limited. "
                "Add it to PRICES in utils/claude_client.py.")
        spent = self.spent_this_month()
        if spent >= self.monthly_budget_usd:
            raise ClaudeBudgetReached(
                f"This month's Claude budget is used up (${spent:.2f} of "
                f"${self.monthly_budget_usd:.2f}). Raise URS_CLAUDE_MONTHLY_BUDGET_USD to continue.")

    def _request(self, system: str, prompt: str, schema: Optional[Dict[str, Any]],
                 max_tokens: int) -> Dict[str, Any]:
        output: Dict[str, Any] = {"effort": self.effort}
        if schema is not None:
            output["format"] = {"type": "json_schema", "schema": schema}
        request: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            # The instructions repeat from request to request, so they are cached.
            "system": [{"type": "text", "text": system,
                        "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": prompt}],
            "thinking": {"type": "adaptive"},
            "output_config": output,
        }
        if self.model in _HAS_FALLBACK:
            request["betas"] = [_FALLBACK_BETA]
            request["fallbacks"] = "default"
        return request

    def ask(self, purpose: str, system: str, prompt: str,
            schema: Optional[Dict[str, Any]] = None, document_name: Optional[str] = None,
            max_tokens: int = 16000) -> ClaudeReply:
        """
        Send one request and record what it cost.

        ``purpose`` names the task in the spending report. With ``schema`` (a JSON schema with
        ``additionalProperties: false``) the answer is returned parsed in ``reply.data``.
        """
        self._check_allowed()
        client = self._client()
        try:
            request = self._request(system, prompt, schema, max_tokens)
            with client.beta.messages.stream(**request) as stream:
                message = stream.get_final_message()
        except Exception as exc:  # the SDK's errors, without importing it here
            raise ClaudeError(f"Claude request failed: {type(exc).__name__}: {exc}") from exc

        reply_model = message.model or self.model
        used = message.usage
        cache_read = getattr(used, "cache_read_input_tokens", None) or 0
        cache_write = getattr(used, "cache_creation_input_tokens", None) or 0
        cost = cost_of(reply_model, used.input_tokens, used.output_tokens,
                       cache_read, cache_write)
        # Recorded before the answer is looked at: a refused or cut-off reply is still charged.
        self.usage.record({
            "purpose": purpose, "document_name": document_name, "model": reply_model,
            "input_tokens": used.input_tokens, "output_tokens": used.output_tokens,
            "cache_read_tokens": cache_read, "cache_write_tokens": cache_write,
            "cost_usd": cost,
        })

        if message.stop_reason == "refusal":
            raise ClaudeError("Claude declined this request.")
        if message.stop_reason == "max_tokens":
            raise ClaudeError(f"Claude's answer was cut off at {max_tokens} tokens.")
        text = "".join(block.text for block in message.content if block.type == "text")
        data = None
        if schema is not None:
            try:
                data = json.loads(text)
            except ValueError as exc:
                raise ClaudeError("Claude's answer was not the JSON that was asked for.") from exc
        return ClaudeReply(text=text, data=data, model=reply_model,
                           input_tokens=used.input_tokens, output_tokens=used.output_tokens,
                           cost_usd=cost)
