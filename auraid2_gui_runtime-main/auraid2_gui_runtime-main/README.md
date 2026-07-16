# auraid2_gui_runtime

Deterministic desktop GUI runtime for AuraID2 v3.

It exposes only low-level GUI primitives over HTTP:

- `GET /health`
- `POST /screenshot`
- `POST /action`
- `POST /actions`
- `POST /window`

There is intentionally no GUI Agent here. Perception and decisions belong to the
workflow/agent layer; this process only captures screenshots and executes fixed
actions.

Run:

```bash
python -m auraid2_gui_runtime --host 127.0.0.1 --port 8765
```

Dry run, useful for SDK and Studio testing without touching the desktop:

```bash
python -m auraid2_gui_runtime --dry-run
```
