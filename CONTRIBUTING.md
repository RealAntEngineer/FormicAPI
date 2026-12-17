# Contributing to FormicAPI

Thanks for your interest in contributing! Whether you're fixing a bug, improving the docs, or proposing a new feature, your help is appreciated.

By participating, you agree to abide by our CLA.

## Table of Contents

- [Ways to Contribute](#ways-to-contribute)
- [Contributor License Agreement](#contributor-license-agreement)
- [Getting Started](#getting-started)
- [Development Workflow](#development-workflow)
- [Version Support](#version-support)
- [Branch Structure](#branch-structure)
- [Coding Guidelines](#coding-guidelines)
- [LLM and code generation policy](#llm-and-code-generation-policy)
- [Testing](#testing)
- [Commit Messages](#commit-messages)
- [Submitting a Pull Request](#submitting-a-pull-request)
- [Reporting Bugs](#reporting-bugs)
- [Requesting Features](#requesting-features)
- [Security Issues](#security-issues)

## Ways to Contribute

- Report bugs or unexpected behavior
- Suggest new features or improvements
- Improve documentation, Javadoc, or examples
- Fix bugs or implement features
- Review pull requests

If you're new, look for issues labeled `good first issue` or `help wanted`.

## Contributor License Agreement

All contributors must sign our Contributor License Agreement (CLA) before a pull request can be merged. This is handled automatically by [CLA Assistant](https://cla-assistant.io/): when you open your first pull request, a bot will comment with a link to sign. It only takes a minute, and you only have to do it once.

The philosophy of this license is that you drop all right over your contribution to the profit of the open source project.

Pull requests from contributors who haven't signed the CLA cannot be merged.

## Getting Started

### Prerequisites

- JDK 21
- Git

### Setup

**Direct contributions are not accepted.** All changes must come from a fork through a pull request.

1. Fork the repository on GitHub.
2. Clone your fork:
   ```bash
   git clone https://github.com/<YOUR_USERNAME>/<REPO_NAME>.git
   cd <REPO_NAME>
   ```
3. Add the upstream remote:
   ```bash
   git remote add upstream https://github.com/<OWNER>/<REPO_NAME>.git
   ```

## Development Workflow

1. Sync your fork with upstream:
   ```bash
   git fetch upstream
   git checkout main
   git merge upstream/main
   ```
2. Create a branch with a descriptive name:
   ```bash
   git checkout -b feature/short-description
   # or: fix/short-description, docs/short-description
   ```
3. Make your changes, add tests, and update documentation.
4. Build the project and make sure all tests pass.
5. Push to your fork and open a pull request against `main`.

For large changes, please **open an issue first** to discuss your approach. This avoids wasted effort.

## Version Support

FormicAPI supports multiple Minecraft versions. **If you contribute a change, you are responsible for maintaining it across every supported version.** Your pull request must work on all of them, and you are expected to fix version-specific issues that come up later with your contribution.

If a change can't be done on every supported version, discuss it in an issue before starting.

## Branch Structure

Each supported Minecraft version has two branches: a `released` branch for stable code and a `dev` branch for unstable work. The `dev` branch is forked from its `released` branch, and older versions are forked from the newest `released` branch.

```
1.21.1-released (main)
├── 1.21.1-dev
└── 1.20.1-released
    └── 1.20.1-dev
```

| Branch | Purpose |
|---|---|
| `1.21.1-released` | Default branch (`main`). Latest stable code. |
| `1.21.1-dev` | Unstable work for 1.21.1. Forked from `1.21.1-released`. |
| `1.20.1-released` | Stable code for 1.20.1. Forked from `1.21.1-released`. |
| `1.20.1-dev` | Unstable work for 1.20.1. Forked from `1.20.1-released`. |

### How changes flow

- **Changes made in `released` go up to `dev`.** These are mostly stabilisation and bug fixes coming from real-world usage. Once a fix lands in `released`, it must be escalated (merged) into the matching `dev` branch so the fix isn't lost or reintroduced there.
- **Changes from `dev` go down to `released`.** New and unstable work stays in `dev` until it's ready. Once it is, it's merged down into `released`.

### Why this structure

`released` always holds code that is safe to ship, so users and downstream projects can depend on it. Real-world bugs get fixed there immediately, without waiting on or being blocked by half-finished features. `dev` gives experimental work a place to break things without affecting stability.

### Which branch to target

- **Bug fixes and stabilisation:** open your pull request against the `released` branch, then make sure the fix is also applied to the matching `dev` branch.
- **New features and unstable changes:** open your pull request against the `dev` branch.
- Remember the [Version Support](#version-support) rule: your change must be applied on every supported version.

## Coding Guidelines

### Philosophy

- We **don't follow SOLID principles**. Working with Minecraft means hacking around it and depending heavily on its internals, and we accept that.
- **Performance has priority over clean code.** Pick the faster approach, even if it's less elegant.
- Match the style of the surrounding code (naming, indentation, formatting). The names of variables and functions should be self-explanatory, if too complex make a comment.
- Avoid adding new dependencies unless necessary. If you must, explain why in your PR.
- **Maintain backward compatibility** for public APIs. Breaking changes require discussion and a major version bump. Deprecate before removing.
- Target Java 21. Don't use preview features in released version  



### Formatting

Keep method declarations on a single line.

Avoid:

```java
public void foo(int a,
                int b,
                int c,
                int d,
                int e)
```

Prefer:

```java
public void foo(int a, int b, int c, int d, int e)
```

In the same way if a line gets too long and has to wrap, fill each line and indent the continuation:

```java
foo(longArgumentNumberOne, longArgumentNumberTwo, longArgumentNumberThree, 
    longArgumentNumberFour, longArgumentNumberFive);
```

### Javadoc

- Document **public and reusable classes** and their public methods.
- Internal, package-private, or single-use classes don't need Javadoc.
- **Don't add Javadoc to overridden methods.** They inherit the documentation from the superclass or interface. Just use `@Override`.
- Be precise and short: say what it does, and only add `@param`, `@return`, or `@throws` when they aren't obvious. No long explanations.

## LLM and Code Generation Policy

Since perforant code can be wordy and hard to understand AI-assisted coding is allowed, on the condition that it is **not vibe coded**. You are responsible for every line you submit, and you must understand all of it in its entirety. "The AI wrote it" is not an acceptable answer in a review.

Tolerance is even lower on the `released` branches, where unreviewed or poorly understood code is the most costly. Expect stricter scrutiny of AI-assisted changes there.

### Proposed workflow

1. **Draft with an AI** to see how a feature could come together.
2. **Modify and improve it manually.** This is how you come to understand the generated code, and it lets you guide the AI in the right direction.
3. **Iterate** a second, third, or fourth time, repeating the steps above until the result is something you could have written and can fully explain.

### Beware of degeneration through self-feeding

Don't let the AI build on its own output without your intervention. Feeding generated code back into the AI again and again makes quality degrade with each pass: errors compound, code gets bloated, and the style drifts away from the rest of the project. Review and correct the code yourself between iterations, so that you stay the one steering rather than the AI feeding on itself.

Maintainers may ask you to explain any part of your contribution, and may reject changes that appear to be unreviewed AI output.

## Testing

- New code should include unit tests (we use <JUnit 5 / TestNG>, <Mockito>, etc.).
- Bug fixes should include a regression test that fails without the fix.
- Make sure all tests pass on every supported version before submitting.
- Pull requests with failing tests may not be merged.

## Commit Messages

There's no strict format, but please:

- Write a short, clear summary line in the imperative mood (e.g., "Fix NPE in JsonMapper", not "Fixed" or "Fixes").
- Keep the summary under about 72 characters.
- Add a body if the change needs more explanation, focusing on **why**, not just what.
- Reference related issues where relevant (e.g., `Fixes #123`).

## Submitting a Pull Request

Before opening a PR, check that:

- [ ] You've signed the CLA
- [ ] The build and all tests pass locally
- [ ] The change works on every supported version
- [ ] New public/reusable classes have Javadoc
- [ ] Documentation and `CHANGELOG.md` are updated where relevant
- [ ] The PR description explains **what** changed and **why**, and links the related issue (e.g., `Fixes #123`)
- [ ] I understand all the code I'm submitting (including any AI-assisted parts)
- [ ] 
A maintainer will review your PR as soon as possible. Please be responsive to feedback. PRs that are inactive for a long time may be closed. We squash-merge PRs, so don't worry about a perfectly clean commit history on your branch.

## Reporting Bugs

Please [open an issue](https://github.com/RealAntEngineer/)

---
Create with the help of Claude Sonnet 5.5