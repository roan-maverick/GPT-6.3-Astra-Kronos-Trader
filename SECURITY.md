<!-- Edited manually. -->
# Security policy

## Reporting

Please report vulnerabilities privately through GitHub's "Report a vulnerability" button on the Security tab. You will get a reply within 7 days.

## Scope

- Handling of API keys and Telegram tokens
- The GPT-6.3 Astra client, including prompt injection through market data or packet fields
- File writes under `reports/`, `state/` and `.cache/`
- Download and execution of the pinned Kronos source

## Recommendations

- Keep keys in `.env` or your environment; `.env` is ignored by git.
- Run the live loop under an account without access to exchange credentials. This project never needs them.
- Review changes to `vendor.py` carefully: it decides which Kronos code runs on your machine.
