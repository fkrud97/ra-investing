# Installed third-party skills

| Folder | Source | Commit | License |
|---|---|---|---|
| `ui-ux-pro-max/` | github.com/nextlevelbuilder/ui-ux-pro-max-skill (`.claude/skills/ui-ux-pro-max`) | a1f412b | MIT |
| `design-taste-frontend/` | github.com/Leonxlnx/taste-skill (`skills/taste-skill`, install name from SKILL.md) | 952435f | MIT |

Installed 2026-12-13 by copying (the upstream `install.sh` only symlinks into `~/.claude/skills`).

Local change: the `hooks:` block (a skill-scoped `Stop` hook running `scripts/gate.mjs`) was removed
from `design-taste-frontend/SKILL.md` frontmatter. No hooks or `settings.json` were added.
`references/gate.md` still documents how to add that hook manually; it is not active.
