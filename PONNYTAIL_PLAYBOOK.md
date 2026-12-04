# PONNYTAIL_GUIDE.md — Senior-Engineer Code Cleanliness, Simplification & Refactoring Playbook

> **Purpose**: A self-contained, general-purpose instruction guide for AI coding agents performing a **Ponytail-style** codebase cleanliness audit and safe refactoring on *any* software project.
>
> **Core Principle**: *"The best code is the code you never wrote — be lazy about the solution, never about reading the codebase, verifying evidence, or protecting invariants."*

---

## 1. The Ponytail Mindset (The 7-Rung Decision Ladder)

Before writing, keeping, or abstracting any code, walk this ladder from top to bottom and **stop at the first rung that works**:

1. **Does this need to exist at all?** If no, delete it (YAGNI).
2. **Does it already exist in this codebase?** Reuse or unify it; never maintain two copies.
3. **Does the language's standard library handle it?** Prefer stdlib primitives over hand-rolled helpers.
4. **Does the native platform/runtime handle it?** Use native features instead of custom wrappers.
5. **Does an already-installed dependency handle it?** Never add a new dependency for a small helper.
6. **Can it be expressed cleanly in 1–5 obvious lines?** Avoid inventing classes/hierarchies for trivial logic.
7. **Only then**: Write the smallest, clearest custom implementation that satisfies the requirement.

**Anti-Ponytail Warning**: Simplification does *not* mean shattering a cohesive 1,000-line module into 20 tiny files with indirection layers, nor golf-compressing readable code into clever one-liners. Optimize for **low cognitive load, fewer moving parts, and obvious control flow**.

---

## 2. Phase 0 — Understand What Matters Most for *This* Project

**Do not apply a generic checklist blindly.** Before suggesting a single deletion or refactor, spend 5 minutes building a project-specific context profile:

### 2.1 Identify the Project Archetype & Stakes
Determine what kind of codebase you are in, because it dictates every trade-off:
- **Public library / SDK (SemVer-bound)**: Public API stability, clean top-level exports, minimal runtime dependencies, and deprecation paths matter most.
- **Internal library / monorepo package**: Scan the actual downstream consumer repo(s) (via AST/grep) to measure the *real* API footprint. Unused internal abstractions can be deleted directly instead of deprecated.
- **Network service / web backend**: Trust-boundary input validation, auth/permissions, idempotency, persistence/migrations, and observability are sacred; simplify routing/handler/DTO boilerplate.
- **Systems / concurrency / ML / GPU pipeline**: Process/thread lifecycle ordering, backpressure, memory/handle lifetimes, and zero-copy hot paths are sacred; never trade correctness or hot-path speed for prettier syntax.
- **CLI / automation tool**: Startup latency, clear error messages, and dependency footprint matter most.

### 2.2 Map the Real Surface Area (Code vs. Docs vs. Tests vs. Consumers)
Run a quick cross-check before judging whether a symbol is "dead":
1. **Exported / public symbols** (e.g., `__all__`, `index.ts`, `pub use`, header files).
2. **Documented symbols** (README, API docs, user guides).
3. **Tested symbols** (unit/integration tests — watch out for test-only scaffolding that leaked into production code).
4. **Downstream consumer symbols** (if consumer repos are accessible, list exact imports and method calls).

Classify every symbol into: **Actively used**, **Documented contract (keep or deprecate)**, **Test-only**, or **Truly dead (0 callers)**.

### 2.3 Establish the Baseline Health & Target Runtime Floor
Record these before touching anything:
- **Declared minimum runtime/language version** (e.g., `requires-python = ">=3.11"`, `engines.node`, MSRV). *Critical*: if your local environment runs a *newer* runtime than the declared floor, watch for syntax or stdlib features that work locally but crash on the minimum supported version!
- **Baseline checks**: Run the project's linter, type checker(s), formatter check, and full test suite. Note pass/fail counts and runtime.
- **Module & function size profile**: Compute LOC per module and list the longest functions (e.g., >= 50 lines) to locate complexity hotspots.

### 2.4 Identify Load-Bearing Invariants ("Do Not Over-Simplify")
Read the architecture docs (`AGENTS.md`, `ARCHITECTURE.md`, ADRs) and core modules to list **load-bearing complexity that earns its keep**. Never "clean up" away:
- Input validation and sanitization at trust boundaries.
- Security, authentication, and access-control checks.
- Error handling that prevents data loss, deadlocks, zombie processes, or resource/memory leaks.
- Deliberate concurrency, locking, shutdown/drain, or ordering protocols.
- Explicit OS/hardware/runtime workarounds (e.g., POSIX vs. Windows quirks, GPU stream ordering, older-runtime compatibility).

---

## 3. Phase 1 — Evidence-First Codebase Audit

Read the actual source files thoroughly — **never infer or guess from filenames**. Every finding must cite exact `file:line` locations and be verified by symbol search.

Audit across five concrete lenses:

### Lens A: Duplicated Boilerplate & Copy-Paste Patterns
Look for:
- Repeated try/except/log/fallback blocks (3+ copies of the same error-handling skeleton).
- Repeated concurrency/batching loops (e.g., thread-pool fan-out, retry loops, polling-with-deadline loops).
- Repeated resource-cleanup or registry-eviction blocks (pop, close, prune empty container, refresh cache).
- Parallel implementations of the same concept across two peers (e.g., manager vs. worker, client vs. server).
- Defensive `getattr`/`hasattr`/null guards added solely because unit tests bypass constructors — fix the test fixture instead of polluting hot paths.

### Lens B: The "Delete List" (Zero-Value Code & Dependencies)
Verify every candidate with a full-repo search (source + tests + examples + docs):
- **Unused runtime dependencies**: Packages declared in core dependencies that are never imported by production code (often only used in tests).
- **Dead functions, methods, classes, and unused parameters** (0 callers anywhere).
- **Over-engineered class hierarchies**: Multi-level inheritance or mixins where intermediate base classes are never instantiated or subclassed independently.
- **Redundant forwarding wrappers**: Properties/methods that manually delegate to an inner object already covered by dynamic delegation (or 1-line trivial aliases).
- **Misleading / half-baked APIs**: Methods whose names lie about behavior (e.g., `*_nowait()` that blocks), or always-`None` / never-populated fields and UI columns.
- **Stale docstrings, dead TODOs, and commented-out checklists** referencing deleted classes or old designs.

### Lens C: Standard Library & Target-Runtime Modernization (Rung 3)
Replace hand-rolled plumbing with standard-library equivalents available on the project's *minimum supported runtime*:
- Manual string-constant classes + duplicate `ALL_VALUES` sets → native string enums (`StrEnum`, TypeScript union/enum, etc.).
- Hand-rolled shallow/dataclass copy or `to_dict()` → stdlib `replace()` / `asdict()` / spread.
- Repeated `try: close() except Exception: pass` → `contextlib.suppress(...)` or RAII/`using`/`defer`.
- Duplicated locked/unlocked branches → `nullcontext()` / scoped lock helpers.
- Repeated numeric/config validation → one shared validator (check edge cases like `bool` subclassing `int`, `NaN`, and `Inf`!).

### Lens D: Module Coupling & Public API Hygiene
- **Transitive imports**: Modules importing a type from an intermediate module instead of its canonical defining module.
- **Bloated top-level exports**: Re-exporting internal wire/protocol/helper types alongside the core user API.
- **Semantic inconsistencies**: Sibling APIs doing the same job differently (e.g., one raises on timeout while its counterpart returns `None`; return type says `dict` while timeout returns `None`).
- **God classes / mega-files**: Resist premature splitting. First delete dead code and consolidate internal boilerplate (often removes 15–25% of LOC cleanly); only extract a collaborator when a distinct, cohesive responsibility clearly emerges.

### Lens E: Subtle Bugs & Edge Cases Spotted Along the Way
A thorough read almost always uncovers latent bugs. Log them separately with severity:
- Resource/slot leaks or hangs on error/disconnect/unsubscribe paths.
- Unchecked edge values (`NaN`, `Inf`, negative timeouts, empty collections).
- Stale caches or snapshots not refreshed inside locks.
- Runtime version traps (e.g., type annotations evaluated at import time on older Python versions).
- Hot-path performance traps (e.g., repeated full-tree walks, expensive runtime protocol checks before fast concrete type checks).

---

## 4. Phase 2 — Backward Compatibility & Bug-Prevention Analysis

Before modifying any code, classify every proposed change by **risk** and **failure mode**:

### 4.1 Risk Tiers
- **Tier A — 100% Drop-In Safe (Patch release)**: Internal deduplication, private dead code deletion, fixing transitive imports, stdlib replacements with identical behavior, stale comment cleanup.
- **Tier B — Soft / Edge-Case Behavioral Changes**: Tightening validation (`NaN`/`Inf`), changing timeout sentinel values (`None` vs `{}`), removing unused transitive dependencies.
- **Tier C — Potentially Breaking (Minor/Major release)**: Removing or renaming public exports, collapsing exported base classes, dropping legacy typo aliases, changing public dataclass schemas.

### 4.2 Mandatory "How Could This Refactor Introduce a Bug?" Table
For **every** non-trivial refactor, explicitly write down:
1. **What subtle bug could occur if done carelessly** (e.g., dropping cleanup on failure when unifying a wait helper; breaking cycle detection or `namedtuple` preservation when unifying recursive traversals; forgetting to refresh a lock-free snapshot cache inside the lock).
2. **The exact guard / invariant** that prevents it.

### 4.3 Release & Checkpoint Strategy
- **Always recommend a clean checkpoint** (commit or patch release) *before* starting structural refactoring if there are recent feature/perf changes in flight. This gives a clean `git bisect` boundary if any regression appears later.
- For public libraries, prefer a **zero-breakage deprecation shim** (e.g., PEP 562 module `__getattr__` emitting `DeprecationWarning`) for 1–2 minor releases before removing legacy top-level exports.

---

## 5. Phase 3 — Safe Execution Protocol

When executing the approved plan:

1. **Work in small, atomic, single-theme commits** (never mix bug fixes, dead-code deletions, and structural refactors in one giant commit).
2. **Fix latent bugs first** (with focused regression tests) before refactoring surrounding code.
3. **Migrate tests before removing test-only production guards** (never leave the test suite red between steps).
4. **Run the full verification gate after EVERY step**:
   - Linter & formatter check
   - Type checker(s) (strict/all configured checkers)
   - Full test suite (not just unit tests — include integration/hardware tests when available)
   - Minimum-supported-version sanity check (watch for runtime-evaluated annotations and stdlib additions)
   - Consumer smoke check (if downstream repos are local)
5. **Keep docs & agent guides aligned** in the same session whenever public APIs, dependencies, or invariants change.

---

## 6. Output Template (`analysis_code_cleanliness.md`)

When asked to produce an audit report for a project, structure it as follows:

```markdown
# <Project Name> Code Cleanliness & Simplification Analysis

> **Scope**: <N files, M LOC, commit hash>. **Baseline**: <linter / typecheck / test status>.
> **Project Profile**: <archetype, min runtime version, consumer footprint>.

## Executive Summary
- High-level verdict & estimated removable LOC.
- Module-by-module scorecard table: `Module | LOC | Cleanliness | Top Opportunity`.

## 1. High-Impact Simplifications (Boilerplate & Duplication)
- Numbered items with exact `file:line` references, brief before/after, and est. LOC savings.

## 2. The "Delete List" (Verified Dead Code, Unused Deps & Over-Abstractions)
- Table: `# | Item | Location | Verification Evidence | Action`.

## 3. Standard Library & Runtime Modernization
- Concrete replacements available on the project's minimum supported runtime.

## 4. Architecture, Imports & Subtle Bugs / Sharp Edges
- Transitive imports, public API surface audit, semantic inconsistencies, latent bugs.

## 5. Guardrails — Complex Code That Earns Its Keep (Do NOT Over-Simplify)
- Explicit list of load-bearing subsystems and why they must remain intact.

## 6. Backward Compatibility & Bug-Prevention Matrix
- Actual consumer footprint (if known).
- Risk tiers (Tier A / B / C).
- Table: `Refactor | Subtle Bug Risk If Done Carelessly | Guard / Required Invariant`.

## 7. Phased Refactoring Roadmap
- **Phase 1**: Zero-risk quick wins (patch-safe, no API changes).
- **Phase 2**: Internal boilerplate consolidation (no public API changes).
- **Phase 3**: Structural & public API polish (minor/major release).
- Mandatory verification gate commands for this repo.
```
