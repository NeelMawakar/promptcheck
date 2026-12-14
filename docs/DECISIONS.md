# Decisions

## Case files: validate the YAML node tree, not just the parsed data
Plain `yaml.safe_load` loses line numbers. We compose the node tree, build the Python value from it, validate the value, and look up each error's path in the node tree to get its line. Cost: a little path-walking code. Benefit: errors point at the exact line, and all of them are reported in one run instead of one at a time.

## Strict keys
Unknown keys, unused variables and duplicate ids are errors. A typo such as `expcet:` would otherwise silently produce a case with no checks.

## Few dependencies
Only PyYAML at runtime. Validation is hand-written rather than using a schema library, because the cross-field rules (prompt variables vs case vars) do not fit JSON Schema well.
