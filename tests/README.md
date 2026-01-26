Test layout

unit
  - Fast, isolated unit tests for core components.

integration
  - Multi-component tests (runner, workers, env wiring).

stress
  - Concurrency and load-safety tests (may be slower or more resource intensive).

How to run

  conda run -n smac env PYTHONPATH=. pytest tests/unit
  conda run -n smac env PYTHONPATH=. pytest tests/integration
  conda run -n smac env PYTHONPATH=. pytest tests/stress
