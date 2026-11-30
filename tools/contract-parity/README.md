# Contract derivability

Fix a set of obligations before comparing two compiler runs. Each obligation names a projection, a field, and the expected normalized value from the authored contract. Capture the actual value independently from each generated artifact. Use `null` for a projection the run cannot produce.

`Derivability.lean` counts exact matches and proves that retaining every previously satisfied obligation makes the score nondecreasing. Its executable rejects an omitted obligation, a changed reference value, or a lost match even when another projection improves. Evidence producers record regeneration and extraction from their own source formats. Behavioral acceptance remains a separate check.

```sh
lean -DwarningAsError=true --run tools/contract-parity/Derivability.lean baseline.json candidate.json
```

Each evidence file is a JSON array. Use stable `target` and `field` strings and normalized JSON values for `expected` and `actual`. A consumer can use the same format for Lean declarations, SQLC types, or Liquid Proto and OpenAPI schema projections. Freeze fields the target can express and verify any behavioral constraints independently.
