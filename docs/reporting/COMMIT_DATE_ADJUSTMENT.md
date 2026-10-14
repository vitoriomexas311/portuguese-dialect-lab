# Commit-date adjustment

At the owner's request, published Git author and committer dates are reassigned
to randomized, chronologically ordered timestamps during **October 1–14, 2026**.
These dates are presentation metadata, not the dates the research was performed.
The actual December experiment timestamps, measured results and source-file
contents remain unchanged.

Changing a Git timestamp changes that commit's ID and every descendant ID.
Historical IDs embedded in scientific evidence remain the original IDs. Use
[the commit map](commit-date-map.csv) beside this document to find the corresponding rewritten
commit with the same file tree. Original history is also preserved in a verified
local Git bundle outside the repository and a local archival ref. Neither the
backup nor unpublished worker branches is pushed as rewritten research history.

`scripts/reassign_commit_dates.py` prepares new commit objects and a mapping,
checking unchanged trees/messages/authorship and preserved parent topology. It
does not update branches or contact a remote. The coordinator verifies the result
before moving the two published refs and pushing with exact force-with-lease
expectations. At the owner's further request, `main` and the research branch
both point to the full rewritten research history. Auxiliary local worktrees
retain their original histories.

[Verification metadata](commit-date-verification.json) records the randomized date window, seed, unchanged-tree checks and publication method.
