// Brighten the bar under the mouse (style.css: path.is-hover). Dash serves assets/*.js automatically.
// Plotly's hover layer sits above the bars, so CSS :hover never reaches them; Plotly's own
// plotly_hover / plotly_unhover events say which bar it is.
(function () {
  function barPath(gd, point) {
    // index of this trace among the bar traces = its <g class="trace"> in the barlayer
    var barIndex = -1;
    for (var i = 0; i <= point.curveNumber; i++) {
      if (gd._fullData[i] && gd._fullData[i].type === "bar") barIndex++;
    }
    if (gd._fullData[point.curveNumber].type !== "bar") return null;
    var traces = gd.querySelectorAll(".barlayer .trace");
    var trace = traces[barIndex];
    if (!trace) return null;
    var points = trace.querySelectorAll(".point");
    var pt = points[point.pointNumber];
    return pt ? pt.querySelector("path") : null;
  }

  function clear(gd) {
    gd.querySelectorAll(".barlayer path.is-hover").forEach(function (p) { p.classList.remove("is-hover"); });
  }

  function attach(gd) {
    if (gd.__hoverGlow || typeof gd.on !== "function") return;
    gd.__hoverGlow = true;
    gd.on("plotly_hover", function (ev) {
      clear(gd);
      (ev.points || []).forEach(function (pt) {
        var path = barPath(gd, pt);
        if (path) path.classList.add("is-hover");
      });
    });
    gd.on("plotly_unhover", function () { clear(gd); });
  }

  // Graphs are created (and re-created) by Dash after page load: look for new ones as the page changes.
  function scan() { document.querySelectorAll(".js-plotly-plot").forEach(attach); }
  new MutationObserver(scan).observe(document.documentElement, { childList: true, subtree: true });
  window.addEventListener("load", scan);
})();
