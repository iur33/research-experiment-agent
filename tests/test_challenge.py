from eval.paired.challenge import BASE, choose, key, policies


def test_threshold_and_visible_only():
    action = (True, 0, 0)
    obs = {
        key(BASE): {"mae": 4},
        key(action): {"mae": 3.87},
        key((True, 14, 1)): {"mae": 0},
    }
    assert choose(obs, [action]) == BASE
    obs[key(action)]["mae"] = 3.8
    assert choose(obs, [action]) == action
    assert choose(obs, []) == BASE


def test_stale_curve_and_probe_budget():
    obs = {
        key((f, h, k)): {"mae": 5 if k != 2 else 3, "delta": [0, 18, 0, 0, 0, 0, 0]}
        for f in [True, False]
        for h in [0, 14, 20]
        for k in range(8)
    }
    old, first, actions = policies(
        {"train_val": [[4, 3], [1, 12]], "high": 0, "healthy_bias": [0] * 7}, obs
    )
    assert old == "rollback" and first == BASE
    assert len(set(actions)) == 3 and BASE not in actions
    assert choose(obs, actions) == (False, 0, 2)
