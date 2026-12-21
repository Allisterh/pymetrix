// The "Download for Windows" buttons (the home page and install.md): a link marked data-pmx-setup downloads the
// pymetrix-setup-<version>.exe of the newest GitHub release that has one. GitHub's /releases/latest/ skips
// pre-releases, and every PyMetrix release is one for now, so the file is looked up when the button is clicked: one
// request to api.github.com, then the download. Nothing is fetched when the page loads. Without JavaScript, or if the
// lookup fails, the link opens the releases page itself (its href).
(function () {
  var API = "https://api.github.com/repos/GeoffHeenan/pymetrix/releases?per_page=30";
  var DOWNLOADS = "https://github.com/GeoffHeenan/pymetrix/releases/download/";
  var SETUP = /^pymetrix-setup-[0-9A-Za-z.+-]+\.exe$/;

  function newestSetup(releases) {
    for (var i = 0; i < releases.length; i++) {
      if (releases[i].draft) continue;
      var assets = releases[i].assets || [];
      for (var j = 0; j < assets.length; j++) {
        var url = assets[j].browser_download_url || "";
        if (SETUP.test(assets[j].name) && url.indexOf(DOWNLOADS) === 0) return url;
      }
    }
    return null;
  }

  document.addEventListener("click", function (event) {
    var link = event.target.closest ? event.target.closest("a[data-pmx-setup]") : null;
    if (!link || event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    var fallback = link.href;
    fetch(API, { headers: { Accept: "application/vnd.github+json" } })
      .then(function (answer) { if (!answer.ok) throw new Error(String(answer.status)); return answer.json(); })
      .then(function (releases) { return newestSetup(releases) || fallback; })
      .catch(function () { return fallback; })
      .then(function (url) { window.location.href = url; });
  });
})();
