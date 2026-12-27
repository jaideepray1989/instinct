"use strict";
const base = document.body.dataset.base;
const query = document.querySelector("#search");
const hits = document.querySelector("#hits");
function search() {
  const words = query.value.toLowerCase().trim().split(/\s+/);
  hits.replaceChildren();
  hits.hidden = !words[0];
  if (hits.hidden) return;
  let count = 0;
  for (const [title, path, keys] of window.instinctPages) {
    const text = (title + " " + keys).toLowerCase();
    if (!words.every(w => text.includes(w))) continue;
    const link = document.createElement("a");
    link.href = base + path;
    link.textContent = title;
    const label = document.createElement("small");
    label.textContent = path.slice(0, -5).replaceAll("/", " / ");
    link.append(label);
    hits.append(link);
    if (++count === 18) break;
  }
  if (!count) hits.textContent = "No matches. Try a shorter phrase or a case ID.";
}
query.addEventListener("input", search);
query.addEventListener("focus", search);
document.addEventListener("keydown", e => {
  if (e.key === "Escape" && !hits.hidden) {
    query.focus();
    hits.hidden = true;
  }
  if (e.key === "/" && !e.metaKey && !e.ctrlKey && !e.altKey && document.activeElement !== query) {
    e.preventDefault();
    query.focus();
    query.select();
  }
  if (!hits.hidden && document.activeElement === query && hits.firstElementChild) {
    if (e.key === "Enter") hits.firstElementChild.click();
    if (e.key === "ArrowDown") {
      e.preventDefault();
      hits.firstElementChild.focus();
    }
  }
});
document.addEventListener("click", e => {
  if (!e.target.closest(".finder")) hits.hidden = true;
});
document.querySelectorAll("pre > code").forEach(code => {
  if (!navigator.clipboard) return;
  const wrapper = document.createElement("div");
  wrapper.className = "snippet";
  const pre = code.parentNode;
  pre.before(wrapper);
  const button = document.createElement("button");
  button.textContent = "Copy";
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(code.textContent.trimEnd());
      button.textContent = "Copied";
    } catch {
      window.getSelection().selectAllChildren(code);
      button.textContent = "Selected";
    }
    setTimeout(() => { button.textContent = "Copy"; }, 1600);
  });
  wrapper.append(pre, button);
});
