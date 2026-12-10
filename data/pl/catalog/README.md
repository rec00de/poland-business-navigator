# Obligation cards

One YAML file per obligation. `navigator.catalog.load_catalog()` validates them all at start.

- `applies_when` tests FactSheet facts (see `navigator/schemas.py`) plus derived facts
  (`citizenship_eu_eea`, see `navigator/rules.py`). Operators: `eq`, `ne`, `gt`, `gte`,
  `lt`, `lte`, `in`, `contains`; combine with `all`, `any`, `not`.
- `legal_basis.act` must be a source id from `../sources/` (one manifest per act).
- `status: draft` until the legal basis has been checked against the act; then set
  `status: reviewed` and `reviewed_on`.
