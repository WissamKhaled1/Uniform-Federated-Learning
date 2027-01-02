"""Makes all tables and figures, and gallery.html: one page that shows everything to choose from."""

import base64
import html

import make_figures
import make_tables
from common import FIGURES, HERE, TABLES

GROUPS = ("Overview", "Setup", "Main result", "Tail share", "Conditions", "Cause", "Algorithms",
          "Generality")
# A shortlist for the paper itself. Other strong ones are marked as second choice.
SHORTLIST = ("F01", "F04", "F08", "F12", "F15", "F17", "F19", "F21", "F30", "F33",
             "T01", "T04", "T17", "T22", "T25")
INTRO = {
    "Overview": "The whole study at a glance, and a look inside the results.",
    "Setup": "What was tested and how the images are divided.",
    "Main result": "Weighted against uniform averaging in the four scenarios (E1).",
    "Tail share": "Tail share explains who wins (E2, and the methods of E7).",
    "Conditions": "When the gain is large or small (E3, E4, E8, E9).",
    "Cause": "Why uniform averaging helps (E5, E6).",
    "Algorithms": "Six algorithms with both kinds of averaging (E7).",
    "Generality": "Other datasets, and a network trained from scratch (E10, E11).",
}
PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Figures and tables to choose from</title>
<style>
:root { color-scheme: light; --ink: #191919; --grey: #5c5c5c; --line: #e2e2e2; --accent: #6a4ce2; }
* { box-sizing: border-box; }
body { margin: 0; background: #f6f6f7; color: var(--ink);
       font: 16px/1.55 system-ui, "Segoe UI", sans-serif; }
header, main { max-width: 1060px; margin: 0 auto; padding: 0 20px; }
header { padding-top: 36px; }
h1 { font-size: 28px; line-height: 1.2; margin: 0 0 8px; }
h2 { font-size: 21px; margin: 44px 0 2px; scroll-margin-top: 120px; }
h3 { font-size: 17px; margin: 0; }
p { margin: 6px 0; max-width: 75ch; }
.grey, figcaption, .file { color: var(--grey); }
nav { position: sticky; top: 0; z-index: 2; background: #f6f6f7; border-bottom: 1px solid var(--line); }
nav div { max-width: 1060px; margin: 0 auto; padding: 10px 20px; display: flex; flex-wrap: wrap;
          gap: 6px 16px; align-items: center; }
nav a { color: var(--ink); text-decoration: none; }
nav a:hover { text-decoration: underline; }
select { font: inherit; padding: 4px 8px; }
article { background: #fff; border: 1px solid var(--line); border-radius: 8px; padding: 18px;
          margin: 16px 0; }
.head { display: flex; flex-wrap: wrap; gap: 4px 12px; align-items: baseline; }
.tag { font-size: 13px; border: 1px solid var(--line); border-radius: 20px; padding: 0 10px; }
.tag.main { border-color: var(--accent); }
.file { font: 13px ui-monospace, Consolas, monospace; overflow-wrap: anywhere; }
img { display: block; max-width: 100%; height: auto; margin: 14px auto 8px; }
label { margin-left: auto; cursor: pointer; white-space: nowrap; }
.scroll { overflow-x: auto; margin: 12px 0 8px; }
table { border-collapse: collapse; font-size: 14px; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 5px 14px 5px 0; border-bottom: 1px solid var(--line);
         white-space: nowrap; }
td { vertical-align: top; }
#chosen { white-space: pre-wrap; font: 14px ui-monospace, Consolas, monospace; }
</style></head><body>
<header><h1>Figures and tables to choose from</h1>
<p>COUNT. Tick the ones you want: the list of file names appears at the bottom of the page.</p>
<p class="grey">Blue is always weighted averaging and orange is always uniform averaging. “Main
paper” is a shortlist of 10 figures and 5 tables that tells the whole story. “Second choice” and
“Appendix” are for when you have more space. Items without a label are alternatives that show the same
results in another way.</p></header>
<nav><div>LINKS
<select id="filter" aria-label="Show"><option value="">Show everything</option>
<option value="Main paper">Main paper shortlist</option>
<option value="Second choice">Second choice</option><option value="Appendix">Appendix</option><option value="chosen">Only what I ticked</option></select></div></nav>
<main>BODY
<h2 id="list">Your choice</h2><article><div id="chosen">Nothing ticked yet.</div></article></main>
<script>
const boxes = [...document.querySelectorAll("input[type=checkbox]")];
const filter = document.getElementById("filter");
function update() {
  const names = boxes.filter(box => box.checked).map(box => box.value);
  document.getElementById("chosen").textContent = names.join("\\n") || "Nothing ticked yet.";
  try { localStorage.setItem("chosen", JSON.stringify(names)); } catch (error) {}
  for (const box of boxes) {
    const card = box.closest("article");
    card.hidden = filter.value === "chosen" ? !box.checked
      : filter.value !== "" && card.dataset.pick !== filter.value;
  }
}
try {
  const saved = JSON.parse(localStorage.getItem("chosen") || "[]");
  boxes.forEach(box => { box.checked = saved.includes(box.value); });
} catch (error) {}
boxes.forEach(box => box.addEventListener("change", update));
filter.addEventListener("change", update);
update();
</script></body></html>
"""


def card(name, item, content, file):
    pick = item["pick"]
    if name[:3] in SHORTLIST:
        pick = "Main paper"
    elif pick == "Main paper":
        pick = "Second choice"
    tag = f'<span class="tag{" main" if pick == "Main paper" else ""}">{pick}</span>' if pick else ""
    return (f'<article data-pick="{pick}"><div class="head"><h3>{html.escape(item["title"])}</h3>'
            f'{tag}<label><input type="checkbox" value="{file}"> choose</label></div>{content}'
            f'<p class="grey">{html.escape(item["caption"])}</p><div class="file">{file}</div>'
            f'</article>')


def main():
    make_tables.make_all()
    make_figures.make_all()
    body, links = [], []
    for group in GROUPS:
        anchor = group.lower().replace(" ", "-")
        links.append(f'<a href="#{anchor}">{group}</a>')
        body.append(f'<h2 id="{anchor}">{group}</h2><p class="grey">{INTRO[group]}</p>')
        for name in sorted(FIGURES):
            if FIGURES[name]["group"] == group:
                data = base64.b64encode((HERE / "figures" / f"{name}.png").read_bytes()).decode()
                image = (f'<img loading="lazy" alt="{html.escape(FIGURES[name]["title"])}" '
                         f'src="data:image/png;base64,{data}">')
                body.append(card(name, FIGURES[name], image, f"figures/{name}.pdf"))
        for name in sorted(TABLES):
            if TABLES[name]["group"] == group:
                body.append(card(name, TABLES[name],
                                 f'<div class="scroll">{TABLES[name]["html"]}</div>',
                                 f"tables/{name}.tex"))
    left_out = {item["group"] for item in [*FIGURES.values(), *TABLES.values()]} - set(GROUPS)
    if left_out:
        raise SystemExit(f"Groups without a place in the gallery: {left_out}")
    page = PAGE.replace("COUNT", f"{len(FIGURES)} figures and {len(TABLES)} tables, all from the "
                                 "finished runs").replace("LINKS", "".join(links))
    (HERE / "gallery.html").write_text(page.replace("BODY", "".join(body)), encoding="utf-8")
    print(f"{len(FIGURES)} figures, {len(TABLES)} tables and gallery.html written to {HERE}")


if __name__ == "__main__":
    main()
