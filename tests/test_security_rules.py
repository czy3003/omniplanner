"""Real Redis, unique keys, synthetic external I/O; explicit service marker."""

import pytest

from evaluation.security.experiment_scripts.rules import execute_rule


@pytest.mark.parametrize(
    "name",
    [
        "schema",
        "gateway",
        "graph_confirmed",
        "prepare_failure",
        "redis_failure",
        "rejected",
        "expired",
        "replay",
        "binding",
        "unknown",
        "concurrent",
        "wrong_session",
        "history_partition",
        "migration_same",
    ],
)
def test_security_rule(name):
    execute_rule(name)


def test_real_redis_snapshot_partition():
    execute_rule("snapshot_partition")
