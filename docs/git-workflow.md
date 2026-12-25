# Git checkpoint and recovery workflow

The project should be treated as a normal Git repository. Keep each verified phase in a small commit so a later integration change can be reversed without losing unrelated work.

## Initialize Git after extracting the source archive

If the archive contains a `.git` directory, history is already present. Verify it with:

```powershell
git status --short --branch
git log --oneline --decorate -10
```

If you received a source-only copy without `.git`, initialize it once:

```powershell
git init
git add .
git commit -m "chore: import RAG project source"
```

## Create checkpoints

After a phase passes its tests:

```powershell
git add pyproject.toml README.md docs src tests
# Add data/config changes intentionally; do not add .env, models, Chroma storage or reports.
git status --short
git commit -m "feat: complete phase N - short description"
```

Do not commit `.env` or API keys. `.gitignore` excludes them, plus model cache, Chroma files and generated reports.

## Recover from a bad change

Inspect history and the working tree first:

```powershell
git log --oneline --decorate -10
git status --short
```

To discard one uncommitted file change:

```powershell
git restore -- src/rag_app/path/to/file.py
```

To create a new commit that reverses a previously committed change (recommended for shared history):

```powershell
git revert <commit-hash>
```

To inspect an older revision without changing the current branch:

```powershell
git switch --detach <commit-hash>
```

Avoid `git reset --hard` unless you have intentionally decided to permanently discard all uncommitted work. Make a backup branch before risky refactors:

```powershell
git branch backup/before-reranker-refactor
```
