## Tooling and environment

- **GitHub's merge button and its "mergeable" check ignore `.gitattributes` merge drivers such as `merge=union`.** A local `git merge` honours them; GitHub does not, so two branches that each insert lines at the same place in a file conflict on GitHub even with `merge=union` set. That is why the logs became one file per entry: a file only one branch adds can't conflict. To check a branch the way GitHub sees it, read `gh pr view <n> --json mergeable` (`MERGEABLE` or `CONFLICTING`; it may read `UNKNOWN` for a few seconds after a push). Source: #164, #163.
