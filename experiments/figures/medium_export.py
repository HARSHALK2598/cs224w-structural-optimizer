"""Turn report/blog.md into a page that pastes cleanly into Medium.

Medium has no tables, so each table is rendered to report/medium/tableN.png
(with the Playwright that ships with Node). Images point at the copies on
GitHub, so push the PNGs to ``--branch`` before pasting.

Usage: python experiments/figures/medium_export.py [--branch main]
Then open report/medium/blog_medium.html in a browser, select all, and paste
into a new Medium story.
"""
import argparse
import json
import re
import subprocess
import textwrap
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'report' / 'medium'
RAW = ('https://raw.githubusercontent.com/HARSHALK2598/'
       'cs224w-structural-optimizer')
TABLE_CSS = """
body { margin: 0; background: #fff; color: #1a1a1a;
       font: 17px/1.45 -apple-system, 'Segoe UI', Helvetica, Arial,
             sans-serif; }
table { border-collapse: collapse; margin: 12px; max-width: 760px; }
th, td { padding: 7px 14px; border-bottom: 1px solid #d9d9d9;
         text-align: left; }
th { border-bottom: 2px solid #1a1a1a; font-weight: 600; }
tr:last-child td { border-bottom: 2px solid #1a1a1a; }
code { font: 15px Menlo, Consolas, monospace; }
"""
SHOT_JS = """
const { chromium } = require('playwright');
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ deviceScaleFactor: 2 });
  for (const [html, png] of JSON.parse(process.argv[1])) {
    await page.goto('file://' + html);
    await page.locator('table').screenshot({ path: png });
  }
  await browser.close();
})();
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--branch', default='main')
    args = parser.parse_args()
    base = f'{RAW}/{args.branch}/report'
    OUT.mkdir(parents=True, exist_ok=True)

    html = markdown.markdown((ROOT / 'report' / 'blog.md').read_text(),
                             extensions=['tables', 'fenced_code',
                                         'codehilite'],
                             extension_configs={'codehilite': {
                                 'noclasses': True,
                                 'pygments_style': 'friendly',
                                 'guess_lang': False}})
    tables = re.findall(r'<table>.*?</table>', html, flags=re.S)
    jobs = []
    for i, table in enumerate(tables, start=1):
        page = OUT / f'table{i}.html'
        page.write_text(f'<!doctype html><meta charset="utf-8">'
                        f'<style>{TABLE_CSS}</style>{table}')
        jobs.append([str(page), str(OUT / f'table{i}.png')])
        html = html.replace(
            table, f'<figure><img src="{base}/medium/table{i}.png" '
            f'alt="Table {i}"></figure>', 1)

    subprocess.run(['node', '-e', SHOT_JS, json.dumps(jobs)], check=True)
    for page, _ in jobs:
        Path(page).unlink()

    html = html.replace('src="figures/', f'src="{base}/figures/')
    # Medium splits a pasted code box at every empty line, so drop them:
    html = re.sub(r'<pre.*?</pre>',
                  lambda m: re.sub(r'\n\s*\n', '\n', m.group(0)), html,
                  flags=re.S)
    (OUT / 'blog_medium.html').write_text(
        textwrap.dedent("""\
        <!doctype html><meta charset="utf-8">
        <title>Blog for Medium</title>
        <style>body { max-width: 720px; margin: 40px auto; padding: 0 16px;
        font: 18px/1.6 Georgia, serif; } img { max-width: 100%; }
        code { font: inherit; color: #b0306a; }
        pre { font: 15px/1.5 Menlo, Consolas, monospace; padding: 12px 16px;
              background: #f6f7f9; white-space: pre-wrap; }
        pre code, pre span { font: inherit; }</style>
        """) + html)
    print(f'{len(tables)} tables -> {OUT}')


if __name__ == '__main__':
    main()
