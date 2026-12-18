// MathJax's settings for the site's formulas: $...$ and $$...$$ in Markdown, as pymdownx.arithmatex (generic) marks
// them. MathJax itself (its SVG build, which needs no font files) is served from the site: assets/javascripts/mathjax.js.
// Typeset again after each page change, as Material's instant navigation loads pages without a full reload.
window.MathJax = {
  tex: { inlineMath: [["\\(", "\\)"]], displayMath: [["\\[", "\\]"]], processEscapes: true, processEnvironments: true },
  options: { ignoreHtmlClass: ".*|", processHtmlClass: "arithmatex" }
};
document$.subscribe(() => {
  if (window.MathJax && MathJax.typesetPromise) {
    if (MathJax.startup.output.clearCache) MathJax.startup.output.clearCache();
    MathJax.typesetClear();
    MathJax.texReset();
    MathJax.typesetPromise();
  }
});
