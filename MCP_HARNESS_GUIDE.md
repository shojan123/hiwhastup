# MCP Harness v3.1 — Guide & Customization Map

- `harness.json`: Main control panel (`models`, `prefill_mode`, `timeout_sec`, `thought_prefill`, `refusal_recovery`, `system_prompt`, `plugins`, `disabled_tools`, `mcp_servers`, `stages`, `playbooks`).
- `mcp_harness/`: Lean core (`registry.py`, `policy.py`, `middleware.py`, `mcp_client.py`, `adapters.py`, `orchestrator.py`, `playbooks.py`, `cli.py`).
- `mcp_harness/plugins/`: Opt-in plugins (`toolkit`, `web_surface`, `analyzers`, `supply_chain`, `knowledge`, `_template`).
- `tests/test_harness.py`: Run `python -m unittest discover -s tests -v`.

## Quickstart (PowerShell)

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m mcp_harness --stage web_audit --max-cost 0.50
~~~
