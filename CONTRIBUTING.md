# Contribution and research workflow

See [한국어](CONTRIBUTING.ko.md).

- `main` holds tested reference code, experimental modes and recorded limitations; avoid replacing a verified baseline merely because of a simulated rate gain.
- Use a short `feat/` or `experiment/` branch for each substantial algorithm; include clear commit messages and a matching bilingual research record.
- A change must be backed by `make test`. Before publishing a performance claim, measure actual complete bitstreams and decoded quality, record the parameter grid and evaluation dataset, and separate training from fixed test data. Label failed or exploratory results.
- Keep private originals, binary output, model weights, credentials, build products and local benchmark folders out of source control. Add public data only after license and attribution review.
- CI tests numerical behavior and format compatibility, not the project's 30% compression goal. The CI workflow must run on the remote repository before claiming remote CI success.
- License selection is pending; no additional reuse license has been granted.
