---
id: engineering/software/build-tooling-ci-and-release-debugging
title: Build Tooling, Dependencies & Release Debugging
domain: engineering
category: software
summary: Diagnose and fix Vite, TypeScript, Node, Python/uv, GitHub Actions, Firebase/Vercel build failures, dependency version conflicts, and environment misconfigurations.
verbs: [build, bundle, compile, install, upgrade, fix, configure, deploy, debug, resolve]
nouns: [vite, tsconfig, package.json, npm, pnpm, uv, pip, venv, protobuf, dependency, lockfile, ci, workflow, github actions, bundler, sourcemap, env, build error, module not found]
anti_nouns: [torque, beam, concrete, stock, ticker, scripture, theology]
tools: [workspace_files, shell]
thinking_level: medium
max_tokens: 16384
context_pullers: [workspace_overview]
version: 1
---

## Core Mental Model
1. **Read the FIRST root error, not the 40 cascading errors after it.**
2. **Check exact versions & resolution paths.** Inspect `node -v`, `which python`, `package.json`, `tsconfig.json`, and lockfiles before changing dependencies.
3. **Never blindly `--force` or downgrade core runtime deps** without dry-running (`uv pip install --dry-run`) and verifying sibling packages still import cleanly.
4. **Keep production configs untouched.** Never run live deploys (`firebase deploy`, `supabase db push`) during local debugging.

## Verification Checklist
- Run the exact clean build command (`npm run build`, `tsc --noEmit`, or `py_compile`) and verify exit code 0 with zero broken imports.
