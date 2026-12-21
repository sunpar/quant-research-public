# pstack model configuration for Claude Code

Use this project file for all pstack model settings, including reads, fallbacks, writes, and setup reruns. `.claude/settings.json` excludes ~/.claude/rules/pstack-models.md here. Keep these preferences project-local.

Pass each entry's model and effort separately to Agent. Panel lists run one seat per entry.

# budget: mixed (opus medium, sonnet xhigh)
feature, refactoring: opus medium
bug-fix: opus medium
perf-issue: opus medium
hillclimb: opus medium
judgment and prose: opus medium
hardest tasks: opus medium
how explorer: opus medium
how explainer: opus medium
why investigators: opus medium
why synthesizer: opus medium
reflect tooling: opus medium
reflect judgment, divergent, synthesizer: opus medium
arena runners: opus medium, sonnet xhigh
arena cross-judge pool: opus medium, sonnet xhigh
swarm workers: opus medium
architect runners: opus medium, sonnet xhigh
interrogate reviewers: opus medium, sonnet xhigh
