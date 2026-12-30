# pymetrix.org

The project's site, https://pymetrix.org: a home page and a page for each companion tool, plain HTML in
the documentation site's colours and type (docs/assets/extra.css), linking into https://docs.pymetrix.org.

It is not built: the folder is deployed as it is, to the Cloudflare Pages project on the pymetrix.org domain. The
`docs` workflow does it with the documentation site (each published release, or Actions → docs → Run workflow) once
the repository variable `LANDING_PAGES_PROJECT` names that project (docs/releasing.md, "The documentation site",
step 6). By hand: upload this folder in the dashboard (Workers & Pages → the project → Create deployment), or from a
clone

```bash
npx wrangler pages deploy site/pymetrix.org --project-name=<the pymetrix.org project>
```

Deploy the documentation site first, so the page's links lead somewhere. tests/test_docs_site.py checks that every
link to docs.pymetrix.org names a page the documentation site has, so a renamed page fails the tests here, not on
the live site.

## The pages and what they share

| Address | File |
| --- | --- |
| https://pymetrix.org | `index.html` |
| https://pymetrix.org/timeseriesdesk/ | `timeseriesdesk/index.html`, the companion database program |
| https://pymetrix.org/totalmacro/ | `totalmacro/index.html`, the companion workspace for country teams |
| any address with no page | `404.html` (without it Cloudflare Pages shows the home page for every mistyped address) |
| `/install/`, `/docs/` | `_redirects`: they lead to the documentation; the Windows installer names `/install/` |

Every page has the same header (the tools, with the current one marked) and footer, and "How the tools fit together",
which links each tool to the others. The styles they share are in `site.css`, the icons in `icons/`. The documentation
site links back through "All tools" in its navigation and "Works with" on its home page. To add a tool: its page, its
icon, and its link in every header, footer and "fit together" list, and in `sitemap.xml`; tests/test_docs_site.py checks
that they agree. When TimeSeriesDesk or TotalMacro is released, change its "In development" on the pages and
docs/index.md, and add how to install it.

To look at the pages: `python -m http.server --directory site/pymetrix.org` (`_redirects` and `404.html` work only on
Cloudflare Pages).

## The demo previews

"See it at work" rotates the first slide of four demo stories and opens each as a story: a title slide, then six steps
(`https://pymetrix.org/#demo/<slug>`: capital-flows, gdp-nowcasting, debt-sustainability, canada-qpm). Everything
the section shows comes from one content file, `demos/stories.json`: per story its demo (the id and the name File →
Open demo project… lists), source line and add-on; its title slide (`intro`: kicker, headline, method, three points and
`graphic`, one of the motifs the page draws: heatmap, waterfall, fan, irf, scatter; drawn, not data, so no image to
recapture); and per slide the title, caption, alternative text, an optional
note shown beside it, and an optional crop. The images are captures of the desktop app at 1600×1000: put them in a
folder as `<slug>/01.png` … `06.png` and run

```bash
python scripts/make_site_demos.py <captures folder> --commit <the revision captured>
```

which keeps each PNG (the "full-size screenshot" link) and writes the 800- and 1600-pixel WebP copies the page
shows, cropped as the content file says. Recapture whenever a demo changes what a slide shows, and check each
slide's values, dates and notes against the new images. tests/test_site_demos.py checks the content file against
the app's demos and that every image is there.

The images now are the reference captures that came with the storyboards (each story's capture_commit names the
revision they were taken from, three of them demo branches before they reached main); recapture from the release
build when convenient.
