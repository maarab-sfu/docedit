# docedit

A small model that finds AI-edited fields on receipts and forms.

**Research question:** does a detector still work when the edit comes from a generator it never saw, and the page is then compressed, resized or photographed?

Status: week 1, setting up a fair test. There are no results yet.

- Test rules: [docs/rules.md](docs/rules.md)
- Design choices: [docs/decisions.md](docs/decisions.md)

## Development

```bash
python -m venv .venv
.venv/Scripts/activate      # Windows; use .venv/bin/activate elsewhere
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest
```
