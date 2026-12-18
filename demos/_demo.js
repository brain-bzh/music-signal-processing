// Shared by every demo (demos/*.html), loaded last: tells the page that embeds the demo how tall
// the demo is, so the frame takes the height of its content, at any width (theme/handout.lua
// listens, on the slides and in the course text). postMessage works over http(s) and file://.
// The "Try: ..." text of a demo is not in the demo: it sits under the frame, in the lecture (.try).
(function () {
  if (window.parent === window) return;
  var last = -1;
  function send() {
    var h = Math.ceil(document.documentElement.getBoundingClientRect().height);
    if (h !== last) { last = h; window.parent.postMessage({ demoHeight: h }, '*'); }
  }
  window.addEventListener('load', send);
  if (window.ResizeObserver) new ResizeObserver(send).observe(document.documentElement);
  send();
})();
