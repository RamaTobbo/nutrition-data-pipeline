// Sidebar: highlight the link of the section currently on screen (Dash serves assets/*.js automatically).
// The page is built by Dash after load, so the elements are looked up on every scroll, not once.
(function () {
  function update() {
    var links = document.querySelectorAll(".sidebar .nav-link");
    if (!links.length) return;
    var current = null;
    links.forEach(function (link) {
      var section = document.getElementById(link.getAttribute("href").slice(1));
      if (section && section.getBoundingClientRect().top <= 140) current = link;
    });
    // at the very bottom of the page the last section is the active one
    if (window.innerHeight + window.scrollY >= document.body.scrollHeight - 4) current = links[links.length - 1];
    if (!current) current = links[0];
    links.forEach(function (link) { link.classList.toggle("active", link === current); });
  }
  window.addEventListener("scroll", update, { passive: true });
  window.addEventListener("resize", update);
  document.addEventListener("click", function (e) {
    if (e.target.closest && e.target.closest(".sidebar .nav-link")) setTimeout(update, 400);
  });
})();
