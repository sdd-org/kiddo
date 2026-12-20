document.addEventListener("DOMContentLoaded", function () {
  for (const link of document.querySelectorAll("main a[href]")) {
    const url = new URL(link.href, window.location.href);
    if (url.origin !== window.location.origin) {
      link.target = "_blank";
      link.rel = "noopener noreferrer";
    }
  }
});
