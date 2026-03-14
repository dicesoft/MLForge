# Master Plan: README & GitHub Pages for ForgeML

## Context

**Goal**: Create a comprehensive, slim, visual-first README.md and enhance the existing MkDocs GitHub Pages site for publishing ForgeML to GitHub.

**Current State**:
- README.md is 1095 lines, text-heavy, no visual assets, placeholder URLs (`YOUR_USERNAME`)
- MkDocs Material site exists (26 pages, dark/light mode, deployed via `ci.yml` to GitHub Pages)
- Zero screenshots, GIFs, logos, or diagrams anywhere in the project
- Package not yet on PyPI (`pip install forgeml` won't work)

**Key Decisions** (informed by devil's advocate):
1. The MkDocs site **IS** the GitHub Pages site — no parallel system
2. Start with 3 visual assets, not 14 — prove the workflow first
3. Lead with `git clone` install until PyPI is published
4. No competitor comparison table — use "Why ForgeML?" framing instead
5. Phase the work to ship improvements incrementally

---

## Phase 1: Fix Foundations (Pre-requisite)
> **Estimated effort**: 1-2 hours | **Blocks**: All other phases

| # | Task | Details | Complexity |
|---|------|---------|------------|
| 1.1 | Fix placeholder URLs | Replace all `YOUR_USERNAME` with actual GitHub username throughout README and docs | Trivial |
| 1.2 | Fix exit code bug | Exit code 10 is listed twice (Audio error / Interrupted) — assign unique codes | Trivial |
| 1.3 | Add "Pre-release" badge | Add prominent badge: `![Status](https://img.shields.io/badge/status-pre--release-orange)` | Trivial |
| 1.4 | Fix install instructions | Replace `pip install forgeml` with `git clone` + `pip install -e ".[all]"` until PyPI publish | Low |
| 1.5 | Add CHANGELOG to MkDocs nav | Link existing CHANGELOG.md in mkdocs.yml navigation | Trivial |

---

## Phase 2: README Rewrite (Core)
> **Estimated effort**: 4-6 hours | **Depends on**: Phase 1

### 2A: Content Restructure

| # | Task | Details | Complexity |
|---|------|---------|------------|
| 2.1 | Draft new README structure | Visual-first hierarchy: hero → value prop → feature grid → quick start → modality showcase → install → links | Medium |
| 2.2 | Write hero section | One-liner tagline + badge row (Python 3.10+, License MIT, Pre-release, Docs, Code style ruff) | Low |
| 2.3 | Create feature grid | 6 capability cards: Train, Evaluate, Convert, Serve, Data, Automate — with key features per card | Medium |
| 2.4 | Write minimal quick start | 6-line code block: init → train → convert → chat (real, working commands with git clone install) | Low |
| 2.5 | Write modality showcase | Tabbed or column layout: Text \| Vision \| Audio \| Tabular \| Multimodal with 1-2 example commands each | Medium |
| 2.6 | Write "Why ForgeML?" section | Focus on strengths without naming competitors: 5 modalities, full lifecycle, interactive TUI, zero-config start | Low |
| 2.7 | Add sample config YAML | Show the text-chat config template as "How It Works" — demonstrates YAML-driven approach | Low |
| 2.8 | Write architecture overview | ASCII diagram from tech-architect analysis showing CLI → Config → Registry → Backends → Export/Serve/Eval | Medium |

### 2B: Content Migration

| # | Task | Details | Complexity |
|---|------|---------|------------|
| 2.9 | Move Command Details to docs | Lines 249-601 → CLI Reference page in MkDocs | Medium |
| 2.10 | Move Configuration Guide to docs | Lines 605-698 → Getting Started > Configuration page | Low |
| 2.11 | Move Data Format Reference to docs | Lines 772-826 → new Data Formats docs page | Low |
| 2.12 | Create CONTRIBUTING.md | Extract Development Setup (lines 874-984) into standalone file | Medium |
| 2.13 | Move Troubleshooting to docs | Lines 988-1058 → Troubleshooting docs page | Low |
| 2.14 | Remove duplicate content | Task types listed 3 times — keep one canonical list | Low |
| 2.15 | Add maturity indicators | Mark features as Stable/Beta/Experimental; flag platform-specific features (vLLM: Linux, CoreML: macOS) | Medium |

**Target**: README trimmed from 1095 → 250-350 lines

---

## Phase 3: Visual Assets (Minimum Viable)
> **Estimated effort**: 3-4 hours | **Depends on**: Phase 2A

| # | Task | Details | Complexity |
|---|------|---------|------------|
| 3.1 | Set up VHS tape infrastructure | Install VHS (charmbracelet/vhs), create `docs/assets/scripts/` directory, define standard terminal theme (dark bg, JetBrains Mono 14px, 120x35) | Medium |
| 3.2 | Create hero GIF: `forge init` | VHS tape script for interactive init wizard showing template picker across 5 modalities → config generation. Target: 15-20s, <2MB | Medium |
| 3.3 | Create screenshot: training summary | VHS tape script for `forge train llm` showing Rich training summary table with model/dataset/device info | Low |
| 3.4 | Create screenshot: `forge hardware` | VHS tape script showing GPU detection, VRAM info, CUDA version, recommendations | Low |
| 3.5 | Add Makefile target for asset regeneration | `make screenshots` target that runs all VHS tape scripts | Low |
| 3.6 | Write alt text for all assets | Descriptive alt text for each image/GIF explaining the information shown | Low |
| 3.7 | Embed assets in README | Insert GIF and screenshots at appropriate positions in the new README | Low |

### Asset Storage Strategy
- VHS `.tape` scripts: `docs/assets/scripts/` (version-controlled, reproducible)
- Generated images: `docs/assets/images/` (git-tracked, <2MB each)
- Do NOT use external CDN — keep assets in repo for reliability

---

## Phase 4: MkDocs Site Enhancement
> **Estimated effort**: 4-6 hours | **Depends on**: Phase 2B, Phase 3

| # | Task | Details | Complexity |
|---|------|---------|------------|
| 4.1 | Redesign landing page (index.md) | Logo/tagline centered → install command → feature cards (MkDocs Material grid) → "Get Started" CTA | Medium |
| 4.2 | Restructure navigation | 8-section nav: Home, Getting Started, Training Guides, Evaluation, Export, Serving, Advanced, Reference | Medium |
| 4.3 | Add screenshots to training guides | Embed relevant screenshots on each training guide page (text, vision, audio, ML) | Medium |
| 4.4 | Enable MkDocs social plugin | OpenGraph meta tags for social sharing previews | Low |
| 4.5 | Add social preview image | Create 1200x630px preview image for link sharing | Medium |
| 4.6 | Fix mkdocs.yml site_url | Point to actual deployed URL (once GitHub repo is public) | Trivial |
| 4.7 | Add `mkdocs build --strict` to CI | Catch broken docs in PRs, not just on main deployment | Low |
| 4.8 | Add accessibility CSS | `prefers-reduced-motion` support, ensure WCAG AA contrast | Low |

---

## Phase 5: Polish & SEO (Optional)
> **Estimated effort**: 2-3 hours | **Depends on**: Phase 4

| # | Task | Details | Complexity |
|---|------|---------|------------|
| 5.1 | Add keywords to pyproject.toml | ML, LLM, fine-tuning, training, CLI, etc. for PyPI discoverability | Trivial |
| 5.2 | Create ForgeML logo/wordmark | Simple SVG logo for README hero and docs favicon | Medium |
| 5.3 | Add additional GIFs | `forge chat` session, `forge config` editor, pipeline execution (only if Phase 3 workflow proved manageable) | Medium |
| 5.4 | Add ML glossary to docs | Define LoRA, QLoRA, SFT, DPO, GGUF, etc. for newcomers | Low |
| 5.5 | Enable MkDocs sitemap plugin | For search engine indexing | Trivial |
| 5.6 | Review and test all code examples | Verify every command in README and docs actually works end-to-end | High |

---

## Dependencies

```
Phase 1 ──→ Phase 2A ──→ Phase 3 ──→ Phase 4 ──→ Phase 5
                │                        ↑
                └──→ Phase 2B ───────────┘
```

- Phase 1 blocks everything (must fix foundations first)
- Phase 2A and 2B can run in partial parallel (content restructure vs migration)
- Phase 3 depends on 2A (need new README structure to know where assets go)
- Phase 4 depends on 2B (migrated content) and Phase 3 (visual assets to embed)
- Phase 5 is optional polish, depends on Phase 4

---

## Test Plan

### Content Verification
- [ ] All URLs in README resolve (no 404s, no placeholder `YOUR_USERNAME`)
- [ ] Every code example in README runs successfully when copy-pasted
- [ ] Install instructions work on a clean Python 3.10+ environment
- [ ] Quick start flow (init → train → convert → chat) completes end-to-end
- [ ] Feature claims match actual tested functionality
- [ ] Platform-specific features are labeled (Linux/macOS)

### Visual Assets
- [ ] All GIFs are under 2MB and load quickly
- [ ] All images have descriptive alt text
- [ ] Screenshots display correctly in both GitHub light and dark mode
- [ ] VHS tape scripts reproduce identical output when re-run
- [ ] `make screenshots` regenerates all assets successfully

### MkDocs Site
- [ ] `mkdocs build --strict` passes with no warnings
- [ ] All navigation links work
- [ ] Search returns relevant results for key terms (train, fine-tune, GGUF, etc.)
- [ ] Landing page renders correctly on mobile
- [ ] Dark/light mode toggle works correctly
- [ ] Social preview image displays when URL is shared on Twitter/LinkedIn

### Accessibility
- [ ] All images have alt text
- [ ] GIFs have text descriptions in `<details>` blocks
- [ ] Terminal screenshot colors meet WCAG AA contrast (4.5:1)
- [ ] Page structure uses semantic headings (H1 → H2 → H3, no skips)

---

## Risk Register

| Risk | Severity | Mitigation |
|------|----------|------------|
| **Fictional install commands** (`pip install forgeml` not on PyPI) | CRITICAL | Lead with `git clone` + dev install; add "Pre-release" badge |
| **Unverified feature claims** (low test coverage, platform-specific) | HIGH | Add maturity indicators (Stable/Beta/Experimental); flag platform requirements |
| **Screenshot maintenance burden** (staleness after CLI changes) | HIGH | Use VHS tape scripts; start with 3 assets max; add Makefile regen target |
| **MkDocs/GitHub Pages confusion** (perceived as separate systems) | HIGH | Explicitly document that MkDocs IS the GitHub Pages site; no parallel system |
| **README scope creep** (multi-week design project) | MEDIUM | Phase the work; ship Phase 1+2 first before visual polish |
| **Competitor comparison liability** (outdated, controversial) | MEDIUM | Use "Why ForgeML?" framing without naming competitors |
| **Accessibility gaps** (no alt text, GIF autoplay) | MEDIUM | Enforce alt text on all images; add `prefers-reduced-motion` CSS |
| **SEO gaps** (placeholder URLs, no OpenGraph) | MEDIUM | Fix URLs in Phase 1; add social plugin in Phase 4 |
| **Security in screenshots** (leaked paths/tokens) | LOW | Use sandboxed environment for all captures; review before committing |
| **MkDocs plugin import errors** | LOW | Test `mkdocs build --strict` with `.[docs]` only; avoid importing heavy modules |

---

## References

### Analysis Files
- [UX Analysis](./ux-analysis.md) — CLI visual inventory, screenshot candidates, README redesign, accessibility
- [Technical Architecture](./tech-architecture.md) — Backend catalog, task registry, config system, feature matrix, install extras
- [Devil's Advocate Review](./devils-advocate.md) — 12 risks identified, mitigation strategies, phasing recommendations

### Key Source Files
- `README.md` — Current 1095-line README (to be rewritten)
- `mkdocs.yml` — MkDocs Material configuration
- `docs/` — Existing documentation pages (26 pages)
- `pyproject.toml` — Package metadata, optional extras (26+ groups)
- `src/forgeml/cli/` — CLI command definitions (Rich output)
- `configs/templates/` — 22 YAML config templates
- `.github/workflows/ci.yml` — CI/CD including MkDocs deployment
