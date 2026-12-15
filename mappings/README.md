# Source mappings

One YAML file per data source, saying how its raw files become the contract tables
(`docs/spec/data-contract-tables.md`). This folder sits outside the frozen fingerprint, so
adding or correcting a source never changes the specification (D-24).

- The format, with an annotated example, is in `src/friction/intake/mapping.py`.
- `friction templates --out <folder>` writes blank CSV templates, the data dictionary and a
  mapping that reads the templates as filled in.
- `friction ingest --mapping mappings/<source>.yaml --raw <raw folder> --out <dataset>`
  maps the files; `friction check-data --data <dataset>` audits the result.

Every assumption a mapping makes (a knowledge date set by a lag, a time zone, a time of day,
a constant) is written to the dataset's `intake-log.md`. Anything it cannot map stops the
intake; nothing is guessed.
