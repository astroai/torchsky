# LAB.md

Rules for the private `sfabbro/torchsky-lab` repository. Where they differ
from [AGENTS.md](AGENTS.md), which is shared with `sfabbro/torchsky`, these
win in this repository.

## What the lab is

`torchsky-lab` is the workhorse: new and unpublished work lands here first.
Its `main` is `sfabbro/torchsky` `main` plus that work, so it is always ahead
of torchsky and never behind it.

| Branch | Holds | Flows to |
| --- | --- | --- |
| `sfabbro/torchsky` `main` | the public package | lab `main`, by merge |
| lab `main` | torchsky `main` plus unpublished work | `onesky`, by merge; torchsky only through a public branch (below) |
| lab `onesky` | lab `main` plus One Sky experiments | nowhere public |

## Invariant

`sfabbro/torchsky` `main` is an ancestor of lab `main`. Check it with:

```bash
git fetch https://github.com/sfabbro/torchsky main
git merge-base --is-ancestor FETCH_HEAD origin/main && echo "lab main tracks torchsky"
```

## Bringing torchsky in

- The [Sync torchsky](.github/workflows/sync-torchsky.yml) workflow runs every
  day (and on demand). When torchsky has moved, it merges torchsky `main` into
  the branch `sync/torchsky` and opens a pull request to `main`. On a conflict
  the branch holds torchsky `main` as it is and the pull request says how to
  resolve it locally; where the two sides differ, lab's side usually wins,
  because lab is ahead.
- By hand: `git fetch https://github.com/sfabbro/torchsky main` then
  `git merge --no-ff FETCH_HEAD` on a branch from lab `main`.
- Merge sync pull requests with a merge commit. A squash or rebase drops the
  ancestry, and the next sync merges the same commits again.

## Publishing lab work

Nothing flows from lab to torchsky by merge: lab `main` holds unpublished work.
To publish part of it, branch from torchsky `main`, bring in only that part
(cherry-pick or re-apply), and open a pull request to `sfabbro/torchsky`
`main`. After it merges, the next sync brings it back into lab, where both
sides hold the same change and the merge is clean. Never merge, push or open a
pull request from a lab branch to torchsky, and keep One Sky code and names
out of torchsky.

## Keeping syncs clean

- Put lab-only material in lab-only files (this file, `notes/`, new modules,
  new tests) rather than in files torchsky also edits.
- Do not merge torchsky's `wip/wizardly-tesla-c8wnq1`: it is a snapshot of
  `src/` on an older `main`, and merging it reverts weeks of work. The real
  history of that work is lab's branch of the same name, already in lab `main`.
