"""Offline comparison of recorded DeepSeek V4.1 EXL3 runs reports where outputs diverge."""

from qualify.dsv41_exl3_compare import compare


def _run(*serial):
    return {"serial": [{"kind": "code", "tokens": tokens, "logprobs": logprobs} for tokens, logprobs in serial]}


def test_identical_runs_have_no_divergence():
    run = _run((["a", "b"], [-0.1, -0.2]))
    assert compare(run, run)[0].first_divergence is None
    assert compare(run, run)[0].max_logprob_delta_until_divergence == 0


def test_divergence_reports_first_differing_token_and_prior_logprob_delta():
    a = _run((["a", "b", "c"], [-0.1, -0.2, -0.3]))
    b = _run((["a", "x", "c"], [-0.15, -1.0, -0.3]))
    item, = compare(a, b)
    assert item.first_divergence == 1
    assert abs(item.max_logprob_delta_until_divergence - 0.05) < 1e-9


def test_length_mismatch_diverges_at_the_shorter_end():
    item, = compare(_run((["a"], [-0.1])), _run((["a", "b"], [-0.1, -0.2])))
    assert item.first_divergence == 1


def test_conversation_differs_only_in_session_nonce():
    from qualify.dsv41_exl3_compare import conversation

    (system_a, user_a), questions = conversation("a")
    (system_b, user_b), _ = conversation("b")
    assert system_a != system_b and user_a == user_b and len(questions) == 4
