#!/usr/bin/env node
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';
import MarkdownIt from 'markdown-it';
import texmath from 'markdown-it-texmath';
import katex from 'katex';

const require = createRequire(import.meta.url);
const toolDir = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(toolDir, '..', '..');
const katexCss = pathToFileURL(
  path.join(path.dirname(require.resolve('katex/package.json')), 'dist', 'katex.min.css'),
).href;

const config = JSON.parse(fs.readFileSync(path.join(toolDir, 'config.json'), 'utf8'));
const SKIP_DIRS = new Set(['node_modules', '.git', '.idea', '.vscode']);
const CONCURRENCY = 4;

const HELP = `md2pdf — сборка PDF-дубликатов для .md-конспектов с формулами

Использование:
  node tools/md2pdf/md2pdf.mjs [опции] [путь ...]

Пути: .md-файлы или папки (рекурсивно). Без путей — папки из tools/md2pdf/config.json (поле include).

Опции:
  --all      пересобрать PDF, даже если они свежие
  --check    ничего не собирать, вывести устаревшие/отсутствующие PDF, код 1 если они есть
  --prune    удалить PDF, у которых нет одноимённого .md, и PDF у .md без формул
  --dry-run  показать, что будет сделано, ничего не менять
  -h, --help справка

Браузер: Edge или Chrome находится автоматически, либо задаётся BROWSER_PATH.
`;

function parseArgs(argv) {
  const opts = { all: false, check: false, prune: false, dryRun: false, paths: [] };
  for (const a of argv) {
    if (a === '--all') opts.all = true;
    else if (a === '--check') opts.check = true;
    else if (a === '--prune') opts.prune = true;
    else if (a === '--dry-run') opts.dryRun = true;
    else if (a === '-h' || a === '--help') {
      process.stdout.write(HELP);
      process.exit(0);
    } else if (a.startsWith('--')) {
      process.stderr.write(`Неизвестная опция: ${a}\n`);
      process.exit(2);
    } else opts.paths.push(a);
  }
  return opts;
}

function walk(target, out) {
  const stat = fs.statSync(target);
  if (stat.isFile()) {
    out.push(target);
    return;
  }
  for (const entry of fs.readdirSync(target, { withFileTypes: true })) {
    if (entry.isDirectory()) {
      if (!SKIP_DIRS.has(entry.name)) walk(path.join(target, entry.name), out);
    } else out.push(path.join(target, entry.name));
  }
}

function hasFormulas(source) {
  const text = source.replace(/^( {0,3})(`{3,}|~{3,})[\s\S]*?^\1\2[`~]*[ \t]*$/gm, '').replace(/`[^`\n]*`/g, '');
  if (/\$\$[\s\S]+?\$\$/.test(text)) return true;
  if (/(?<![\\$])\$(?=\S)(?:[^$\n\\]|\\.)*?(?<=\S)\$(?![\d$])/.test(text)) return true;
  if (/\\begin\{[a-z*]+\}/.test(text)) return true;
  return false;
}

function findBrowser() {
  const candidates = [
    process.env.BROWSER_PATH,
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
    'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
    '/usr/bin/google-chrome',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
  ].filter(Boolean);
  const found = candidates.find((p) => fs.existsSync(p));
  if (!found) {
    process.stderr.write('Не найден Edge/Chrome. Укажите путь в переменной BROWSER_PATH.\n');
    process.exit(2);
  }
  return found;
}

const PAGE_BACKGROUND = '#0d1117';

const STYLE = `
@page { size: A4; margin: 14mm 12mm; background: ${PAGE_BACKGROUND}; }
* { box-sizing: border-box; }
html {
  color-scheme: dark;
  background: ${PAGE_BACKGROUND};
  --surface: #161b22;
  --border: #3d4652;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}
body { font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; font-size: 11pt; line-height: 1.55; color: #e6edf3; margin: 0; }
h1, h2, h3, h4 { line-height: 1.25; margin: 1.3em 0 0.5em; break-after: avoid; }
h1 { font-size: 1.7em; border-bottom: 1px solid var(--border); padding-bottom: 0.25em; }
h2 { font-size: 1.4em; border-bottom: 1px solid var(--border); padding-bottom: 0.2em; }
h3 { font-size: 1.2em; }
p, ul, ol, blockquote, table, pre { margin: 0 0 0.9em; }
a { color: #79b8ff; text-decoration: none; }
code { font-family: Consolas, "Courier New", monospace; font-size: 0.9em; background: var(--surface); padding: 0.1em 0.3em; border-radius: 4px; }
pre { background: var(--surface); border-radius: 6px; padding: 10px 12px; white-space: pre-wrap; word-break: break-word; break-inside: avoid; }
pre code { background: none; padding: 0; }
blockquote { border-left: 4px solid var(--border); color: #aab6c4; padding: 0 1em; margin-left: 0; }
table { border-collapse: collapse; max-width: 100%; }
th, td { border: 1px solid var(--border); padding: 5px 10px; }
th { background: var(--surface); }
tr { break-inside: avoid; }
img, svg { max-width: 100%; height: auto; }
hr { border: 0; border-top: 1px solid var(--border); margin: 1.5em 0; }
.katex-display { margin: 0.9em 0; overflow-x: auto; overflow-y: hidden; break-inside: avoid; }
.katex { font-size: 1.05em; }
`;

function createRenderer() {
  const md = new MarkdownIt({ html: true, linkify: true, typographer: false });
  md.use(texmath, {
    engine: katex,
    delimiters: 'dollars',
    katexOptions: { throwOnError: false, errorColor: '#ff938a', strict: 'ignore', output: 'html' },
  });
  return md;
}

function renderHtml(md, source, baseDir) {
  const body = md.render(source);
  const base = pathToFileURL(baseDir + path.sep).href;
  return `<!doctype html>
<html><head><meta charset="utf-8"><base href="${base}">
<link rel="stylesheet" href="${katexCss}">
<style>${STYLE}</style></head><body>${body}</body></html>`;
}

function printPdf(browser, htmlPath, pdfPath, profileDir) {
  return new Promise((resolve, reject) => {
    const args = [
      '--headless=new',
      '--disable-gpu',
      '--no-first-run',
      '--no-default-browser-check',
      '--allow-file-access-from-files',
      '--no-pdf-header-footer',
      '--virtual-time-budget=15000',
      `--user-data-dir=${profileDir}`,
      `--print-to-pdf=${pdfPath}`,
      pathToFileURL(htmlPath).href,
    ];
    const child = spawn(browser, args, { stdio: ['ignore', 'ignore', 'pipe'] });
    let stderr = '';
    child.stderr.on('data', (d) => (stderr += d));
    const timer = setTimeout(() => {
      child.kill();
      reject(new Error('таймаут браузера'));
    }, 60000);
    child.on('error', (e) => {
      clearTimeout(timer);
      reject(e);
    });
    child.on('exit', () => {
      clearTimeout(timer);
      if (fs.existsSync(pdfPath) && fs.statSync(pdfPath).size > 0) resolve();
      else reject(new Error(`PDF не создан. ${stderr.trim().split('\n').slice(-2).join(' ')}`));
    });
  });
}

async function runPool(items, worker) {
  const queue = [...items];
  const results = [];
  await Promise.all(
    Array.from({ length: Math.min(CONCURRENCY, queue.length) }, async () => {
      while (queue.length) {
        const item = queue.shift();
        results.push(await worker(item));
      }
    }),
  );
  return results;
}

const rel = (p) => path.relative(repoRoot, p).split(path.sep).join('/');

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  const roots = opts.paths.length
    ? opts.paths.map((p) => path.resolve(p))
    : config.include.map((p) => path.resolve(repoRoot, p));
  const files = [];
  for (const r of roots) {
    if (!fs.existsSync(r)) {
      process.stderr.write(`Нет такого пути: ${r}\n`);
      process.exit(2);
    }
    walk(r, files);
  }

  const mdFiles = files.filter((f) => f.toLowerCase().endsWith('.md'));
  const pdfFiles = files.filter((f) => f.toLowerCase().endsWith('.pdf'));
  const mdSet = new Set(mdFiles);

  const formulaMd = [];
  const noFormulaMd = new Set();
  for (const f of mdFiles) {
    if (hasFormulas(fs.readFileSync(f, 'utf8'))) formulaMd.push(f);
    else noFormulaMd.add(f);
  }

  const toBuild = [];
  for (const f of formulaMd) {
    const pdf = f.replace(/\.md$/i, '.pdf');
    let reason = null;
    if (!fs.existsSync(pdf)) reason = 'нет PDF';
    else if (opts.all) reason = 'принудительно';
    else if (fs.statSync(f).mtimeMs > fs.statSync(pdf).mtimeMs) reason = 'устарел';
    if (reason) toBuild.push({ md: f, pdf, reason });
  }

  const toPrune = [];
  if (opts.prune) {
    for (const pdf of pdfFiles) {
      const md = pdf.replace(/\.pdf$/i, '.md');
      if (!mdSet.has(md) && !fs.existsSync(md)) toPrune.push({ pdf, reason: 'нет .md' });
      else if (noFormulaMd.has(md)) toPrune.push({ pdf, reason: 'в .md нет формул' });
    }
  }

  if (opts.check) {
    for (const t of toBuild) process.stdout.write(`${t.reason}: ${rel(t.pdf)}\n`);
    process.stdout.write(`С формулами: ${formulaMd.length}, требуют сборки: ${toBuild.length}\n`);
    process.exit(toBuild.length ? 1 : 0);
  }

  for (const p of toPrune) {
    process.stdout.write(`удаление (${p.reason}): ${rel(p.pdf)}\n`);
    if (!opts.dryRun) fs.rmSync(p.pdf);
  }

  if (opts.dryRun) {
    for (const t of toBuild) process.stdout.write(`сборка (${t.reason}): ${rel(t.pdf)}\n`);
    process.stdout.write(`С формулами: ${formulaMd.length}, к сборке: ${toBuild.length}\n`);
    return;
  }

  if (!toBuild.length) {
    process.stdout.write(`С формулами: ${formulaMd.length}, все PDF актуальны\n`);
    return;
  }

  const browser = findBrowser();
  const md = createRenderer();
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'md2pdf-'));
  let ok = 0;
  const failed = [];

  await runPool(toBuild, async (t) => {
    const id = Math.random().toString(36).slice(2);
    const htmlPath = path.join(tmp, `${id}.html`);
    const profile = path.join(tmp, `profile-${id}`);
    try {
      const source = fs.readFileSync(t.md, 'utf8');
      fs.writeFileSync(htmlPath, renderHtml(md, source, path.dirname(t.md)));
      const outPdf = path.join(tmp, `${id}.pdf`);
      await printPdf(browser, htmlPath, outPdf, profile);
      fs.copyFileSync(outPdf, t.pdf);
      ok++;
      process.stdout.write(`готово: ${rel(t.pdf)}\n`);
    } catch (e) {
      failed.push(t.md);
      process.stderr.write(`ошибка: ${rel(t.md)} — ${e.message}\n`);
    }
  });

  fs.rmSync(tmp, { recursive: true, force: true });
  process.stdout.write(`Собрано: ${ok}, ошибок: ${failed.length}\n`);
  if (failed.length) process.exit(1);
}

main();
