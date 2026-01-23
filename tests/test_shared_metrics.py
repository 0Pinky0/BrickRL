from brl.runner.components import SharedMetrics


def test_shared_metrics_update_and_get():
    metrics = SharedMetrics()
    metrics.update('env_step', 10)
    metrics.update('train_step', 5)

    assert metrics.get('env_step') == 10
    assert metrics.get('train_step') == 5

    metrics.update('custom_metric', 3.14)
    assert metrics.get('custom_metric') == 3.14
