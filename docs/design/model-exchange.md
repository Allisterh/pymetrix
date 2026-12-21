# Two-way model and estimation exchange

**P1 requirement for the first economist pilot · Companion to the [framework design](macro-frameworks.md)**

> **Status (21 December 2026).** Drafted by Codex for the owner, with the framework note; accepted by the owner with
> the decisions below. Much of this describes the client application's side: its catalogue, checkout, review,
> promotion, permissions and round bindings stay in the client (client-integration R7). What pymetrix builds is the
> "PyMetrix core" and "pymetrix-macro" rows of the table under *Transport and implementation boundary*. X01–X03 and
> X08 test it alone; X04, X06, X07, X09 and X11 are shared (see *Decisions*); X05 and X10 need the client. Parts exist
> already: recorded `@api` calls with schema versions capture most of a fit's call, a project stores a manifest,
> steps and data, and opening one refuses to run typed code until it is trusted.

An economist can take one model or estimation out of a forecast round, change it in PyMetrix, and bring it back as a revision or an alternative. An economist starting in a blank PyMetrix session can contribute a new model or estimation without a previous Workbench export. Both paths produce a usable, versioned catalogue entry, with a separate action to attach it to a forecasting task.

## Decisions (owner, 21 December 2026)

1. **Exporting work made without the client is first-class.** A model or estimation created in a blank pymetrix
   session (a script, a notebook, the desktop app) packs, inspects and restores exactly as one checked out from the
   client does. A package needs no client parent, catalogue ID or origin; when it has one, the origin is carried
   separately from the analytical content and changes nothing about how pymetrix treats it.
2. **X04, X06, X07, X09 and X11 are shared integration requirements.** The client does its part (catalogue,
   binding, review); pymetrix's part of each is built and tested on its own, with no client running:

   | Test | pymetrix's part, tested without the client |
   |---|---|
   | X04 | `pack` an independently fitted equation (credit on GDP) and an independently written `ModelSource` (an 18% revenue rule) with no origin; `inspect` reads them without executing; `open` restores editable objects whose replay gives the same coefficients, fitted values and solutions. |
   | X06 | A package records each link from a model to the estimations it uses, by stable ID and fingerprint; `inspect` lists dependents; using a different fit needs an explicit rebinding and gives a new package, and the old package still replays unchanged. |
   | X07 | Comparing two specifications or fits reports changes in sample, vintage, units and terms; applying frozen coefficients requires the same named terms and transformations and refuses otherwise; refit, replay and applying fixed parameters are distinct operations, each recorded as such. |
   | X09 | One canonical serialisation: the same object gives the same normalised specification, dependency graph and fingerprint whether it is packed to a file, passed in memory or recorded as a session step. |
   | X11 | The dependency graph keeps a dependency shared by two estimations once, with both named links; broken links and cycles are refused by `pack` and by `inspect`, before anything runs. |

3. **Exchange is part of supporting a family.** Extending pymetrix (or a plugin) to a new model or estimation family
   includes exchange: pack, inspect without execution, restore as an editable object, and replay, with the
   family's capability flags (inspect, edit, refit, apply fixed parameters, forecast) published. A family without
   them is not supported for exchange, and says so on inspection; it is never exported half-working.

## The economist's workflow

| Starting point | Actions | Expected outcome |
|---|---|---|
| A model in a round | Select **Open in PyMetrix** or **Download editable copy**. Choose the whole model or a supported component. Edit equations, parameters, shocks or estimation settings. Run locally. Select **Return to Workbench**. | See the source diff, changed dependencies and effects on the same forecast inputs. Save a revision or fork an alternative. |
| A fitted equation | Open the estimation with its formula, transformations, sample, estimator, settings, data bindings and original fit. Add a regressor, refit and return. | Compare terms, coefficient uncertainty, diagnostics and forecasts. Changed sample or vintage is disclosed. The original fit stays available. |
| Independent research | In PyMetrix select an object and **Export for client** or use a Python API. In Workbench select **Import from PyMetrix** or submit directly. | Create a new draft, assign a catalogue name and map inputs and outputs. No prior checkout or fabricated parent ID required. |
| A historical result without a reproducible recipe | Import the supported labelled results and available provenance. | Offer read-only evidence and list missing dependencies. Never label the object editable or eligible for unattended refresh. |

**Attach to round** is distinct from saving to the catalogue. An economist can use an approved specification in multiple country frameworks, test a draft in a sandbox round, or retain it solely for research. Rounds pin an exact specification revision, fit, binding set and data vintage. Older rounds never follow a moving “latest” pointer.

## Three objects to preserve

1. **Specification revision.** Editable source with comments or a typed estimator recipe, equations, parameter restrictions, priors, sample and exclusions, transformations, lag rules, method and covariance options, solver settings, shocks, seed and declared inputs and outputs. Preserve linked estimation revisions used by a larger model. A source edit invalidates the previous fit for execution.
2. **Run record.** Immutable input fingerprints, release and availability cutoffs, bindings, engine and plugin versions, coefficients with names and covariance, diagnostics, labelled outputs, convergence and run ID. Link each run to the exact specification. The same specification can have several fits.
3. **Workbench binding.** Local series to institutional database keys, units, scaling, frequency, vintage, forecast role, output destinations and dependencies. Keep approval state, user permissions and official status in Workbench. Incoming objects cannot grant themselves these rights.

**Default import policy.** Preserve the submitted local fit as evidence. Validate by replaying the same specification against the permitted frozen vintage. A refit on new data creates another run. For models with calibrated or approved fixed coefficients, allow explicit frozen-parameter execution with matching named terms and transformations. Distinguish re-estimation, replay and applying fixed parameters. If the original data cannot be accessed, mark replication unverified and identify the missing inputs.

## Transport and implementation boundary

Use the same versioned object representation for direct submission, offline file transfer and a recorded Session command. The existing PyMetrix project format already stores a manifest, recorded steps and embedded or referenced data. Extend its object selection and dependency handling where practical. A whole-session replay is unnecessary for exchanging one fit. Keep the wire schema independent of Workbench. The demonstration JSON is a limited test fixture.

| Owner | Proposed additions |
|---|---|
| PyMetrix core | Capture an estimator's complete call at fit time. Export the selected object and its transitive dependencies. Inspect schema, capabilities and data requirements without execution. Restore a typed, editable object and expose explicit replay. |
| pymetrix-macro | Preserve ModelSource text and dialect, parameter and shock declarations, linked estimation IDs, closures and reported variables. Rebuild through supported parsers. Report any unsupported round-trip feature before editing. |
| Workbench | Catalogue, access checks, checkout metadata, mapping, isolated validation, comparison, dependency tracking, review and version-pinned round bindings. Provide a Python client for connected economists and the same checks for uploaded files. |

### Proposed Python interaction

These APIs are illustrative. They are separate from the [working demonstration](../../examples/four-sector-framework/exchange/roundtrip.py).

```python
# Connected edit. Notebook and desktop use the same client.
copy = wb.checkout("imports", revision=2, data="references")
item = pm.exchange.open(copy.file, bindings=authorised_bindings)
edited = item.spec.replace(formula="imports ~ gdp + inv")
fit = edited.fit(item.data)
package = pm.exchange.pack(spec=edited, result=fit, origin=item.origin)
draft = wb.submit(package, intent="revision", expected_revision=2)
review = wb.validate(draft.id, vintage="original", mode="refit")

# An independently built fit has no Workbench parent.
fit = pm.Equation("credit ~ gdp").fit(data, method=pm.OLS())
package = pm.exchange.pack(result=fit, data="references")
draft = wb.submit(package, intent="new", name="Private credit")
wb.bind(draft.id, inputs={"gdp": "NA.GDP", "credit": "MON.CREDIT"},
        outputs={"forecast": "credit_preliminary"})

# Offline exchange of an independently created structural model.
package = pm.exchange.pack(spec=ModelSource(model_text), data="none")
package.write(path)
report = pm.exchange.inspect(path)  # reads metadata only
```

Capture the fitted recipe from recorded fields. If the recipe cannot be recovered, ask for the specification and verify it against the result or permit a result-only import. An analyst who writes arbitrary Python may provide an editable local script alongside the package, but server execution of that script is outside the exchange contract. Custom estimators require an installed, supported adapter. Publish capability flags per type for inspect, edit, refit, apply fixed parameters and forecast.

### Import contract

- Include schema version, kind, stable type ID, spec fingerprint, dependencies, engine requirements, data policy and optional run. For returned edits include source catalogue ID, base revision and base fingerprint. Carry origin separately from analytical content. Forbid name-based overwrite. Identical retries with the same submission ID return the same draft.
- Check access on export and return. Default to references. Embed only permitted frozen snapshots, with no credentials or live connections. Offer an institution-hosted PyMetrix session when data may not leave the network. A researcher can return a specification alone.
- Inspect before executing. Reject unsafe paths and unsupported payloads. Do not run session.py, arbitrary callbacks or network loads on import. Resolve dependencies and approve mappings first. Run supported declarative objects in a controlled worker only after explicit validation.
- Compare against the common base. If the catalogue advanced after checkout, show base, current and incoming versions and offer rebase or fork. Check again atomically on promotion. Never silently merge equations, samples, parameter bindings or locks.
- Separate changes in specification from changes in vintage. Compare the old and new specification on the same vintage first. Show actual sample overlap, changed coefficients, forecast deltas, accounting checks, scenario effects and downstream dependencies. Block invalid mappings, missing exogenous paths and duplicate output producers.
- A standalone estimation may be stored without a forecast role. When attached, expose how its forecasts enter preliminary projections or how its coefficients feed a structural equation. Replacing a linked fit creates a candidate parent revision, invalidates dependent sandbox runs and triggers the relevant checks. Explicit promotion requires the institution's normal review. Rollback rebinds a future run to an earlier revision.

## Acceptance tests

| ID | Action | Pass condition |
|---|---|---|
| X01 | Export the four-sector source and return unchanged. | Preserve source and comments. All eight solved series match the five baseline years within absolute 1e−7. No live revision changes. |
| X02 | Change the revenue coefficient from 0.19 to 0.20, holding expenditure projections fixed. | Annual revenue rises by 1% of nominal GDP. End-2030 debt falls by 71.515742 billion within 1e−6. The earlier round still reproduces. |
| X03 | Export imports on GDP, add investment and return the refit. | Terms are const, gdp and inv. Compare labelled coefficients, covariance, fitted values and sample with the local run. Store the new revision separately. |
| X04 | Import credit on GDP and a separate 18% revenue model created without checkout. | Both are usable new catalogue entries after validation. No dependency on an existing object with the same name. |
| X05 | Another user promotes a revision during editing or review. | Revision conflict on submit or promotion. Fork remains possible. Duplicate network retries cannot create extra drafts. |
| X06 | Replace an estimation referenced by a larger model. | Show affected parents and rounds. A sandbox uses the new fit only after rebinding. Published results and old references stay unchanged. |
| X07 | Change sample, regressor units or vintage, then request frozen coefficients. | Disclose the change, reject incompatible term mappings, preserve local fit and label any separate refit. |
| X08 | Import a package with missing plugin, inaccessible data or executable content. | Inspection makes no external calls, modifications or executions. Report the missing capability or reject unsafe content. Unsupported snapshots cannot be promoted as runnable. |
| X09 | Submit the same supported specification online and by file. | Same normalised specification and dependency graph. Permissions and data export restrictions hold for both channels. |
| X10 | Bind private credit to the monetary block, run a sandbox, approve and later roll back. | With reserves and claims fixed, broad money changes one for one with credit. Both versions remain reproducible. |
| X11 | Import a linked model with two estimations sharing one transformation. | Preserve both named links and one shared dependency. Reject broken links or cycles before registration. |

## Evidence and limits

Run `python exchange/roundtrip.py` from `examples/four-sector-framework` in the pinned environment described in the framework note. The script uses actual PyMetrix OLS fits and ModelSource solutions with synthetic data. A local dictionary simulates the catalogue. Temporary JSON files carry plain source or formula specifications. It checks X01–X04 numerically and the stale-submission part of X05. The import equation is a teaching example with a small sample, unsuitable for policy inference.

The demo recreates fits from recipes on the same data. It does not transfer full fit records, implement a server, authenticate users, handle arbitrary project archives or exercise live promotion. Complete the first pilot with ModelSource and Equation/OLS, then extend adapter coverage to the methods used by the first institution. Treat exchange support as an explicit acceptance condition for each additional model family.
