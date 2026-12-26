# pymetrix Governance Draft

Draft for discussion with the first collaborators, October 2026. Nothing here is settled until the
first reviewers and collaborators have read it and had a chance to comment.

## Purpose

pymetrix is an integrated workbench for applied macroeconometrics in Python: data, estimation,
testing, model solving, forecasting, reports and reproducible projects in one workflow, usable
from scripts, notebooks and guided forms.

pymetrix is an integration layer, not a new home for every method:

- Where a mature, maintained library implements a method well, such as statsmodels, linearmodels,
  arch, SciPy and others, pymetrix wraps it rather than rewriting it.
- A method written natively must be checked against an independent reference, as described in
  [CONTRIBUTING.md](CONTRIBUTING.md).
- A general-purpose improvement that belongs in an upstream library should go there, with
  pymetrix using it.
- pymetrix aims to work alongside other tools, not to replace them for their users. Importing
  Dynare models, and in future IRIS models and EViews workfiles, is in scope.

## Current Stage

pymetrix is an open-source, founder-led project. Anyone may use it, report problems, review it and
contribute; the first collaborators act as reviewers and advisors. Maintainer status and commit
rights are separate and will be added only after sustained, careful contribution.

pymetrix has been developed with substantial AI assistance. The project lead is responsible for
the accepted code, tests, design decisions and licence compliance of the existing codebase.

## Roles

- **Users** use pymetrix and report problems. Their reports set priorities.
- **Contributors** send changes: code, tests, documentation, course material and validation cases.
- **Reviewers** check work in an area they know, without needing commit rights; for example,
  checking results against another package. Their review is credited.
- **Maintainers** can merge changes and make releases. They are contributors with a record of
  sustained, careful work, invited by the existing maintainers.
- **Project lead:** Geoffrey Heenan, while the project is small. The lead decides when the
  maintainers cannot agree, and is responsible for the project's direction, its name and its
  releases.

## Decision Making

- **Lazy consensus.** Most decisions are made in the open, in issues and pull requests. A proposal
  that draws no objection within a reasonable time, normally a week, is agreed.
- **Objections** come with reasons and, where possible, an alternative. Maintainers try to reach
  agreement; failing that, the project lead decides and records why.
- **Larger decisions** are written up in the design document before they are made. Larger means
  scope, public API, file formats, licence or governance.
- **Moving to a steering group.** When there is a sufficient core of active contributors who can
  move the project forward, at least three active maintainers, they agree a steering group to
  replace the project lead's deciding role as the project lead steps back, and update this
  document.

## Intellectual Property And Clean-Room Rules

pymetrix must be free of others' rights, so that anyone can use it under its licence. Contributors
confirm all of the following:

- **No proprietary material.** Nothing copied or derived from the source code, internal
  documentation or confidential materials of commercial packages, such as EViews, Stata, MATLAB
  toolboxes and others, or of any employer, institution or international organisation, that the
  contributor is not free to share. Published papers, public documentation and published results
  may be used and cited.
- **Clean room for related products.** A contributor who has seen the non-public source code of a
  package that pymetrix overlaps with does not write pymetrix's version of the same feature from
  that knowledge. They are very welcome to review it, test it, and compare its results with that
  package's published output.
- **Employer permission.** Contributors are responsible for having the right to contribute. Work
  done on an employer's time or equipment, or as part of a job, may belong to the employer. Staff of
  institutions with rules on outside activities should check them, and obtain any approval needed,
  before contributing.
- **Data and course material.** Example data and course material must be free to redistribute,
  with their sources and licences recorded. Material from an institution's training programmes is
  not added without its written permission.

## Related Tools And Conflicts

Many people who know this field are tied to related tools: as authors, maintainers, consultants,
trainers or employees. That is an asset, not a barrier.

- **Disclose.** Contributors with such ties mention them to the maintainers, and maintainers list
  theirs in the contributors file.
- **Step back where needed.** On a decision that directly affects a product they are tied to, they
  say so. They may take part in discussion and technical review, but should not be the deciding
  voice on decisions that directly advantage or disadvantage a product they are tied to.
- **Interoperability is welcome.** Making pymetrix read, write or compare with a related tool is
  welcome from anyone, including that tool's authors.

## Contributions, Licence And Credit

- **Licence.** pymetrix is licensed under the BSD 3-Clause License. Contributions are accepted
  under the same licence: inbound equals outbound. There is no contributor licence agreement;
  contributors keep the copyright in their work.
- **Certifying a contribution.** Each commit is signed off under the Developer Certificate of
  Origin, as described in [CONTRIBUTING.md](CONTRIBUTING.md). The sign-off certifies that the
  contributor has the right to submit it under the licence.
- **Credit.** Contributors are listed in a contributors file and in each release's notes.
  Reviewers who validate an area are credited on the [validation page](docs/validation.md).
- **Citation.** A citation file will name the authors to cite. Authorship of papers about pymetrix
  follows substantive contribution, described with the CRediT roles.

## AI-Assisted Contributions

AI-assisted contributions are accepted on the same terms as any other. The contributor is
responsible for the work, must be able to explain it, and must meet the same testing and
validation rules.

Contributors must not submit AI-generated material that they cannot understand, explain, test and
certify under the Developer Certificate of Origin. AI tools must not be used to reproduce
proprietary code, confidential materials, non-public examples or restricted institutional material.

Substantial AI generation should be mentioned in the pull request. Maintainers may ask for tests,
derivations, references or independent validation for any contribution, whether or not AI tools
were used.

How this applies in practice is in [CONTRIBUTING.md](CONTRIBUTING.md#ai-assisted-contributions);
the evidence and reasoning behind it, including the TRACE framework (transparency,
responsibility, attribution, constraints, enforcement), are in the
[AI-assisted development note](docs/notes/ai-assisted-development.md). AI features *inside*
pymetrix are a separate matter: they will propose commands for the user to approve, never act on
their own ([note on AI in the UI](docs/notes/ai-assistance-in-the-ui.md)).

## Commercial Use

The licence allows anyone, including maintainers, to use pymetrix commercially: to teach courses,
consult, or build products on it.

The project name is managed for the benefit of the project. No contributor receives exclusive
commercial rights to it. Maintainers disclose paid work that bears on the project's direction.

## Changes To Governance

Changes to governance are proposed as a pull request and agreed by the maintainers. While there is
a project lead, the lead must also agree.

## Decided

1. **Copyright line.** When others' contributions are first merged, the `LICENSE` copyright line
   becomes "Geoffrey Heenan and the pymetrix contributors".
2. **Steering group.** At least three active maintainers. The decision to move rests on there
   being a sufficient core of active contributors to carry the project forward as the project
   lead steps back (see Decision Making).
3. **Name.** The name is held on PyPI by pymetrix's own pre-releases, and the name and logo are
   covered by the trademark policy (TRADEMARKS.md); whether to register the trademark is decided
   before the 0.1 release.
4. **Sign-off or agreement.** The DCO sign-off is enough; there is no contributor agreement for
   everyone. Current staff of institutions with outside-activity rules are asked directly whether
   their approval says who owns their contributions. If an employer requires a written agreement,
   it is handled for that contributor only.
5. **Release timing.** The repository is public, and pymetrix is on PyPI as pre-releases (0.1.0aN), with its
   plugins. 0.1 follows once the first collaborators' findings are fixed. The name is claimed by those real
   releases, not by an empty placeholder; the name and logo are trademarks (TRADEMARKS.md).
6. **Interoperability, in order.**
   - Dynare `.mod` import, which exists.
   - IRIS model files next.
   - EViews data next: workfiles read through EViews' own Python interface where EViews is
     installed, without reading its file format directly. This is agreed with EViews-connected
     collaborators first.
   - QuantEcon last, shaped by what its maintainers say would help.
7. **AI provenance.** Disclosure is proportionate. The pull-request template asks whether AI tools
   generated a substantial part of the change, and which parts. The same rule applies to code,
   tests, examples and documentation. There is no line-by-line tracking, and no required AI line in
   commit messages. The safeguard is review: maintainers may ask for tests, derivations, references
   or independent validation for any contribution.
8. **The 0.1 beta and what it promises** (24 December 2026; the reasons are in
   [docs/design/beta-plan.md](docs/design/beta-plan.md)).
   - **Versions.** The beta is 0.1.0b1, b2, ..., then 0.1.0. After that, a 0.x minor release may break
     public behaviour, but only through a deprecation, and a 0.1.x patch release may not.
   - **What is public.** A declared list of public modules: the modules plugins may import
     (`pymetrix.extension.STABLE`, called "the public modules for plugins" in the documentation, so
     that "stable" means only a maturity tier) and the modules users are taught, each with an
     `__all__`. Everything else is internal.
   - **Tiers.**
     - Stable: no removal or rename within 0.1.
     - Beta: changes only through a deprecation.
     - Experimental: may change with a CHANGELOG entry.
     - In every tier, results may change as a bug fix marked "results change".

     Functions and recorded calls carry tiers too. A result takes its estimator's tier. Data,
     output, error and session types are stable as interfaces. A test fails on an untiered public
     name.
   - **Experimental features** are marked by their tier, with a badge in dialogs and documentation
     and the tier in provenance and reports. There is no runtime warning and no `experimental`
     namespace. A feature moves into a plugin only when it brings a dependency or a release cadence
     of its own. The experimental plugins stay alpha, outside the promise.
   - **Positional arguments.** The promise covers only each callable's leading arguments by
     position. Passing the rest by position warns from the alpha the plan assigns; they become
     keyword-only in 0.2.
   - **Deprecation.**
     - Beta tier: a deprecated name stays until the next minor version, with at least two betas in
       between before 0.1.0.
     - Stable tier: nothing is removed before 0.2.
     - Warnings: a `DeprecationWarning` first, then a `FutureWarning` in the last minor version
       before removal.

     The renames of 0.1.0a23 go at 0.1.0b1, and their migrations stay.
   - **Saved projects.** Every project from a public release (0.1.0a20 on) opens in every later
     release. Migrations are never removed, and removed steps are kept and marked. There is no
     forward compatibility.
   - **The extension API.**
     - The major version stays 1.
     - Its names are split into supported and provisional, and a test pins them.
     - A previous major version stays supported for at least one minor version of pymetrix.
     - First-party plugins declare `pymetrix>=<floor>,<0.2`.
   - **Python and dependencies.** pymetrix follows SPEC 0 with a lag: each Python version is
     supported for four years and each dependency for two and a half. Floors rise only in minor
     releases. The beta adds Python 3.14 and keeps 3.11 through 0.1.
   - **Names.**
     - Of the open renames, `start` becomes `start_params` (P1); `variable` stays (V1 dropped).
     - The core keeps `pymetrix.FactorModel`; pymetrix-finance's is `pymetrix_finance.FactorModel`.
     - `PlannedError` is deprecated, for removal in 0.2.
   - **Schedule.** Four alphas (0.1.0a32 to a35), with a feature freeze in the core in the last,
     then 0.1.0b1.
   - **Contribution terms.** They stay as in item 4: the DCO, with contributions under
     BSD-3-Clause. Two questions remain open: whether the sign-off is checked automatically, and
     when broad code contributions open.
