# Test cases

Real model pairs from the study with the stored score of every question. They run without models or a GPU: on the dashboard's **Test cases** page, or with `beforeafter selftest`.

Every question was scored on both models, so the true shift is known. A case passes if every verdict of the sequential test matches it, although the test looks at only part of the questions.
`experiments/make_cases.py` writes these files. For harmful requests only the scores are included.
