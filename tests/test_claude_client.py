"""
Tests for the optional Claude connection (utils/claude_client.py).

No network, no database and no SDK: a stand-in answers in Claude's place.

    python tests/test_claude_client.py
"""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.claude_client import (ClaudeBudgetReached, ClaudeClient, ClaudeError,
                                 ClaudeUnavailable, cost_of)
from utils.claude_usage import InMemoryClaudeUsageStore


class FakeSDK:
    """Looks like ``anthropic.Anthropic`` as far as the client uses it."""

    def __init__(self, text='OK', stop_reason='end_turn', model='claude-sonnet-5-5',
                 input_tokens=1000, output_tokens=200, error=None):
        self.requests = []
        self.error = error
        self.message = SimpleNamespace(
            model=model, stop_reason=stop_reason,
            content=[SimpleNamespace(type='thinking', thinking=''),
                     SimpleNamespace(type='text', text=text)],
            usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens,
                                  cache_read_input_tokens=None,
                                  cache_creation_input_tokens=None))
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **request):
        self.requests.append(request)
        if self.error:
            raise self.error
        message = self.message

        class Stream:
            def __enter__(self):
                return SimpleNamespace(get_final_message=lambda: message)

            def __exit__(self, *args):
                return False

        return Stream()


def make(sdk=None, **settings):
    options = {'enabled': True, 'model': 'claude-sonnet-5-5', 'effort': 'medium',
               'monthly_budget_usd': 10.0, **settings}
    usage = InMemoryClaudeUsageStore()
    sdk = sdk or FakeSDK()
    return ClaudeClient(usage=usage, sdk_client=sdk, **options), sdk, usage


def raises(kind, work):
    try:
        work()
    except kind as exc:
        return exc
    raise AssertionError(f'{kind.__name__} was not raised')


def ask(client, **extra):
    return client.ask('test', system='Instructions', prompt='A requirement', **extra)


def test_nothing_is_sent_while_switched_off():
    client, sdk, usage = make(enabled=False)
    raises(ClaudeUnavailable, lambda: ask(client))
    assert sdk.requests == [] and usage.rows == []


def test_the_answer_and_its_cost_are_returned_and_recorded():
    client, _, usage = make()
    reply = ask(client, document_name='a.docx')

    assert reply.text == 'OK'
    assert abs(reply.cost_usd - 0.004) < 1e-9          # 1000 in at $2, 200 out at $10
    assert usage.rows[0]['purpose'] == 'test' and usage.rows[0]['document_name'] == 'a.docx'
    assert abs(client.spent_this_month() - 0.004) < 1e-9


def test_nothing_is_sent_once_the_month_is_spent():
    client, sdk, _ = make(monthly_budget_usd=0.004)
    ask(client)
    raises(ClaudeBudgetReached, lambda: ask(client))
    assert len(sdk.requests) == 1


def test_a_schema_gives_a_parsed_answer():
    schema = {'type': 'object', 'properties': {'same': {'type': 'boolean'}},
              'required': ['same'], 'additionalProperties': False}
    client, sdk, _ = make(FakeSDK(text='{"same": true}'))
    assert ask(client, schema=schema).data == {'same': True}
    assert sdk.requests[0]['output_config']['format']['schema'] == schema


def test_a_refused_or_cut_off_answer_is_an_error_but_still_counted():
    for reason in ('refusal', 'max_tokens'):
        client, _, usage = make(FakeSDK(stop_reason=reason))
        raises(ClaudeError, lambda: ask(client))
        assert len(usage.rows) == 1


def test_a_failed_request_is_reported_in_one_kind_of_error():
    client, _, usage = make(FakeSDK(error=ConnectionError('no network')))
    error = raises(ClaudeError, lambda: ask(client))
    assert 'no network' in str(error) and usage.rows == []


def test_a_model_without_a_price_is_not_used():
    client, sdk, _ = make(model='claude-unknown')
    raises(ClaudeUnavailable, lambda: ask(client))
    assert sdk.requests == []
    assert cost_of('claude-unknown', 1_000_000, 0) == 5.0      # priced at the dearest


def test_fallback_is_asked_for_only_where_the_model_has_one():
    client, sdk, _ = make()
    ask(client)
    assert sdk.requests[0]['fallbacks'] == 'default'

    client, sdk, _ = make(FakeSDK(model='claude-haiku-5-5'), model='claude-haiku-5-5')
    ask(client)
    assert 'fallbacks' not in sdk.requests[0] and 'betas' not in sdk.requests[0]


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  ok    {name}")
        except Exception as exc:  # noqa: BLE001 - report every failure, keep going
            failed += 1
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
