#!/usr/bin/env node
/**
 * colab_easy2use v2.1 — Formal Manifest-Closure Frontend Bundle & Asset Budget Gate
 *
 * Implements BP-FE-BLK-02 & BP-FE-MAJ-04:
 *   Let C(S) be the deduplicated recursive static-import closure of manifest roots S.
 *   For each locale l in {en, zh}:
 *     B_l        = C(HTML entry ∪ modulepreloads ∪ {l})
 *     I_l        = B_l ∪ C(CockpitView)
 *     L_l        = (C(LearnView) ∪ C(datasetWorker)) \ B_l
 *     T_learn,l  = B_l ∪ C(LearnView) ∪ C(datasetWorker)   (cold /learn total, reported separately)
 *
 * Reads exact on-disk sizes (.raw / .gz / .br) from static_dist after verifying:
 *   - static_dist/.vite/ does NOT exist
 *   - Current-run frontend/.vite-manifest.json exists and matches index.html entry
 *   - 100% dynamic .gz + .br sidecars for all emitted .js/.css/.html/.svg (no missing,
 *     empty, oversized/negative-savings, stale, orphaned, or byte-mismatched sidecars)
 *   - 4 fixed public files byte-parity against frontend/public/ (ZERO source fallback)
 *   - Distinct strict '<' (R3 acceptance targets) vs '<=' (hard caps)
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FRONTEND_DIR = path.resolve(__dirname, '..');
const DEFAULT_DIST_DIR = path.resolve(FRONTEND_DIR, '../backend/colab_easy2use/static_dist');
const DEFAULT_MANIFEST_PATH = path.resolve(FRONTEND_DIR, '.vite-manifest.json');
const PUBLIC_DIR = path.resolve(FRONTEND_DIR, 'public');

const PRECOMPRESS_EXTS = new Set(['.js', '.css', '.html', '.svg']);
const FIXED_PUBLIC_FILES = [
  'assets/design-tokens.css',
  'assets/lab-primitives.css',
  'favicon.svg',
  'favicon-32.png',
];

const LOCALE_ROOT_KEYS = {
  en: 'src/i18n/en/index.ts',
  zh: 'src/i18n/zh/index.ts',
};
const COCKPIT_ROOT_KEY = 'src/views/CockpitView.tsx';
const LEARN_ROOT_KEY = 'src/views/LearnView.tsx';
const WORKER_ROOT_KEY = 'src/sim/datasetWorker.ts';

export const BUDGETS = Object.freeze({
  // Hard caps (<=)
  totalInitialJsGzHard: 125_000,
  totalInitialJsBrHard: 105_000,
  maxInitialHtmlJsRequests: 4,
  appInitialJsGzHard: 55_000,
  appInitialJsBrHard: 45_000,
  appInitialJsRawHard: 175_000,
  learnIncrementalGzHard: 30_000,
  learnCoreSimVizGzHard: 22_000,
  publicCssGzHard: 8_192,
  appCssGzHard: 8_192,
  combinedCssGzHard: 16_384,
  // R3 acceptance targets (strict <)
  totalInitialJsGzTarget: 119_000,
  totalInitialJsBrTarget: 103_000,
  learnIncrementalGzTarget: 29_000,
  publicCssGzTarget: 7_000,
  appCssGzTarget: 6_000,
  combinedCssGzTarget: 13_000,
});

function walkAllFiles(dir) {
  if (!fs.existsSync(dir)) return [];
  const out = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      out.push(...walkAllFiles(full));
    } else if (entry.isFile()) {
      out.push(full);
    }
  }
  return out;
}

function toPosixRel(distDir, absPath) {
  return path.relative(distDir, absPath).replace(/\\/g, '/');
}

function parseHtmlAssetRefs(html) {
  const jsUrls = new Set();
  const cssUrls = new Set();

  const scriptRe = /<script\b[^>]*\bsrc=["']([^"']+\.js(?:\?[^"']*)?)["'][^>]*>/gi;
  const preloadRe = /<link\b[^>]*\brel=["']modulepreload["'][^>]*\bhref=["']([^"']+\.js(?:\?[^"']*)?)["'][^>]*>/gi;
  const preloadRevRe = /<link\b[^>]*\bhref=["']([^"']+\.js(?:\?[^"']*)?)["'][^>]*\brel=["']modulepreload["'][^>]*>/gi;
  const cssRe = /<link\b[^>]*\brel=["']stylesheet["'][^>]*\bhref=["']([^"']+\.css(?:\?[^"']*)?)["'][^>]*>/gi;
  const cssRevRe = /<link\b[^>]*\bhref=["']([^"']+\.css(?:\?[^"']*)?)["'][^>]*\brel=["']stylesheet["'][^>]*>/gi;

  for (const re of [scriptRe, preloadRe, preloadRevRe]) {
    let m;
    while ((m = re.exec(html)) !== null) {
      jsUrls.add(m[1].split('?')[0].replace(/^\/+/, ''));
    }
  }
  for (const re of [cssRe, cssRevRe]) {
    let m;
    while ((m = re.exec(html)) !== null) {
      cssUrls.add(m[1].split('?')[0].replace(/^\/+/, ''));
    }
  }
  return { jsUrls: [...jsUrls], cssUrls: [...cssUrls] };
}

function isVendorReactFile(relPath) {
  const name = path.basename(relPath);
  return /(?:^|[-_.])vendor-react(?:[-_.]|$)/i.test(name);
}

function isLearnDependencyFile(relPath) {
  const name = path.basename(relPath);
  return /(?:^|[-_.])(?:learn|LearnView|LoraLabTab|VramLabTab|DiffusionLabTab|DatasetLabTab|learn-engine|labUi|sim|viz|datasetWorker)(?:[-_.]|$)/i.test(
    name
  );
}

function isLearnCoreSimVizFile(relPath) {
  const name = path.basename(relPath);
  return /(?:^|[-_.])(?:learn-engine|sim|viz|loraEngine|vramEngine|diffusionEngine|datasetQuality|datasetWorker)(?:[-_.]|$)/i.test(
    name
  );
}

function isLocaleFile(relPath) {
  const name = path.basename(relPath);
  return /(?:^|[-_.])(?:i18n|locale)[-_](?:zh|en)(?:[-_.]|$)/i.test(name);
}

function sumMetrics(items) {
  return items.reduce(
    (acc, item) => ({
      raw: acc.raw + item.raw,
      gz: acc.gz + item.gz,
      br: acc.br + item.br,
    }),
    { raw: 0, gz: 0, br: 0 }
  );
}

function fmtBytes(n) {
  return `${n.toLocaleString('en-US')} B`;
}

function run() {
  const args = process.argv.slice(2);
  let distDir = DEFAULT_DIST_DIR;
  let manifestPath = DEFAULT_MANIFEST_PATH;
  let jsonMode = false;

  for (let i = 0; i < args.length; i += 1) {
    if (args[i] === '--dist' && args[i + 1]) {
      distDir = path.resolve(args[i + 1]);
      i += 1;
    } else if (args[i] === '--manifest' && args[i + 1]) {
      manifestPath = path.resolve(args[i + 1]);
      i += 1;
    } else if (args[i] === '--json') {
      jsonMode = true;
    }
  }

  const failures = [];
  const checks = [];

  function record(label, actual, limit, unit = 'B', comparator = '<=') {
    let ok = false;
    if (comparator === '===') ok = actual === limit;
    else if (comparator === '<') ok = actual < limit;
    else ok = actual <= limit;
    checks.push({ label, actual, limit, unit, comparator, ok });
    if (!ok) {
      failures.push(`${label}: actual ${actual} ${unit} failed (${comparator} ${limit} ${unit})`);
    }
  }

  // 0. Ensure static_dist/.vite/ does NOT exist
  const forbiddenViteDir = path.join(distDir, '.vite');
  if (fs.existsSync(forbiddenViteDir)) {
    failures.push(`Forbidden build metadata directory exists in static_dist: ${forbiddenViteDir}`);
  }
  record('static_dist/.vite absent', fs.existsSync(forbiddenViteDir) ? 1 : 0, 0, 'dirs', '===');

  // 1. Verify all 4 fixed public files byte-for-byte with ZERO source fallback
  let publicParityCount = 0;
  for (const rel of FIXED_PUBLIC_FILES) {
    const distFile = path.join(distDir, rel);
    const pubFile = path.join(PUBLIC_DIR, rel);
    if (!fs.existsSync(pubFile)) {
      failures.push(`Missing source public file: ${pubFile}`);
      continue;
    }
    if (!fs.existsSync(distFile)) {
      failures.push(`Missing emitted public file in static_dist (zero source fallback): ${distFile}`);
      continue;
    }
    const pubBuf = fs.readFileSync(pubFile);
    const distBuf = fs.readFileSync(distFile);
    if (Buffer.compare(pubBuf, distBuf) !== 0) {
      failures.push(`Public file byte-parity mismatch: ${rel}`);
      continue;
    }
    publicParityCount += 1;
  }
  record('Fixed public files byte-parity', publicParityCount, FIXED_PUBLIC_FILES.length, 'files', '===');

  // 2. Verify 100% dynamic .gz & .br sidecars across ALL emitted .js/.css/.html/.svg
  const allDistFiles = walkAllFiles(distDir);
  const eligibleAbs = [];
  const sidecarAbs = [];
  for (const abs of allDistFiles) {
    if (abs.endsWith('.gz') || abs.endsWith('.br')) {
      sidecarAbs.push(abs);
    } else if (PRECOMPRESS_EXTS.has(path.extname(abs).toLowerCase())) {
      eligibleAbs.push(abs);
    }
  }
  const eligibleSet = new Set(eligibleAbs);
  const onDiskMetrics = new Map();
  let validSidecarCount = 0;

  for (const sc of sidecarAbs) {
    const base = sc.slice(0, -3);
    if (!eligibleSet.has(base)) {
      failures.push(`Orphaned sidecar file in static_dist: ${toPosixRel(distDir, sc)}`);
    }
  }

  for (const abs of eligibleAbs) {
    const rel = toPosixRel(distDir, abs);
    const rawStat = fs.statSync(abs);
    const rawBuf = fs.readFileSync(abs);
    let gzSize = 0;
    let brSize = 0;

    for (const ext of ['.gz', '.br']) {
      const scPath = `${abs}${ext}`;
      if (!fs.existsSync(scPath)) {
        failures.push(`Missing ${ext} sidecar for ${rel}`);
        continue;
      }
      const scStat = fs.statSync(scPath);
      const scBuf = fs.readFileSync(scPath);
      if (scBuf.byteLength === 0) {
        failures.push(`Empty ${ext} sidecar for ${rel}`);
        continue;
      }
      if (scBuf.byteLength > rawBuf.byteLength) {
        failures.push(
          `Negative compression savings (${ext}) for ${rel}: ${scBuf.byteLength} B > raw ${rawBuf.byteLength} B`
        );
        continue;
      }
      if (scStat.mtimeMs + 10 < rawStat.mtimeMs) {
        failures.push(`Stale ${ext} sidecar for ${rel} (mtime older than raw asset)`);
        continue;
      }
      try {
        const decoded =
          ext === '.gz' ? zlib.gunzipSync(scBuf) : zlib.brotliDecompressSync(scBuf);
        if (Buffer.compare(decoded, rawBuf) !== 0) {
          failures.push(`Decompressed byte mismatch (${ext}) for ${rel}`);
          continue;
        }
      } catch (err) {
        failures.push(`Failed to decode ${ext} sidecar for ${rel}: ${err.message}`);
        continue;
      }
      if (ext === '.gz') gzSize = scBuf.byteLength;
      else brSize = scBuf.byteLength;
      validSidecarCount += 1;
    }

    onDiskMetrics.set(rel, {
      file: rel,
      name: path.basename(rel),
      raw: rawBuf.byteLength,
      gz: gzSize,
      br: brSize,
    });
  }

  const expectedSidecarCount = eligibleAbs.length * 2;
  record(
    `Dynamic .gz/.br sidecars (${eligibleAbs.length} eligible files)`,
    validSidecarCount,
    expectedSidecarCount,
    'sidecars',
    '==='
  );

  // 3. Load manifest and index.html
  const indexHtmlPath = path.join(distDir, 'index.html');
  if (!fs.existsSync(indexHtmlPath)) {
    failures.push(`Built index.html not found at ${indexHtmlPath}. Run "npm run build" first.`);
  }
  if (!fs.existsSync(manifestPath)) {
    failures.push(`Current-run Vite manifest not found at ${manifestPath}. Run "npm run build" first.`);
  }

  let report = null;

  if (fs.existsSync(indexHtmlPath) && fs.existsSync(manifestPath)) {
    let manifest;
    try {
      manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
    } catch (err) {
      failures.push(`Invalid JSON in manifest ${manifestPath}: ${err.message}`);
      manifest = null;
    }

    if (manifest && typeof manifest === 'object') {
      const fileToKey = new Map();
      for (const [key, entry] of Object.entries(manifest)) {
        if (entry && typeof entry.file === 'string') {
          fileToKey.set(entry.file, key);
        }
      }

      const indexHtml = fs.readFileSync(indexHtmlPath, 'utf8');
      const { jsUrls: htmlJsFiles, cssUrls: htmlCssFiles } = parseHtmlAssetRefs(indexHtml);

      // Verify manifest matches current-run index.html entry
      const htmlManifestEntry = manifest['index.html'];
      if (!htmlManifestEntry || !htmlJsFiles.includes(htmlManifestEntry.file)) {
        failures.push(
          `Stale or mismatched manifest: index.html entry ${htmlManifestEntry?.file ?? '<missing>'} not referenced in built index.html`
        );
      }

      const htmlRootKeys = [];
      for (const jsRel of htmlJsFiles) {
        const key = fileToKey.get(jsRel);
        if (!key) {
          failures.push(`HTML initial JS not found in manifest: ${jsRel}`);
        } else {
          htmlRootKeys.push(key);
        }
      }

      const requiredKeys = [
        COCKPIT_ROOT_KEY,
        LEARN_ROOT_KEY,
        WORKER_ROOT_KEY,
        LOCALE_ROOT_KEYS.en,
        LOCALE_ROOT_KEYS.zh,
      ];
      for (const rk of requiredKeys) {
        if (!manifest[rk]) {
          failures.push(`Missing required manifest root key: ${rk}`);
        }
      }

      const metricForRel = (rel) => {
        const m = onDiskMetrics.get(rel);
        if (!m) {
          failures.push(`Manifest/HTML referenced file missing on disk or uncompressed: ${rel}`);
          return null;
        }
        return m;
      };

      // Recursive static-import closure C(S) -> Map<relFilePath, metric>
      const computeClosure = (rootKeys, label) => {
        const visitedKeys = new Set();
        const files = new Map();
        const cssFiles = new Set();
        const stack = [...rootKeys];

        while (stack.length > 0) {
          const key = stack.pop();
          if (visitedKeys.has(key)) continue;
          visitedKeys.add(key);

          const entry = manifest[key];
          if (!entry) {
            failures.push(`Unresolved manifest import "${key}" while computing ${label}`);
            continue;
          }
          if (typeof entry.file === 'string') {
            const m = metricForRel(entry.file);
            if (m) files.set(entry.file, m);
          }
          if (Array.isArray(entry.css)) {
            for (const c of entry.css) cssFiles.add(c);
          }
          if (Array.isArray(entry.imports)) {
            for (const imp of entry.imports) {
              if (!visitedKeys.has(imp)) stack.push(imp);
            }
          }
        }
        return { files, cssFiles };
      };

      const closureMetrics = (fileMap) => sumMetrics([...fileMap.values()]);

      // Per-locale formal closures
      const perLocale = {};
      const initialCssSet = new Set(htmlCssFiles);

      for (const locale of ['en', 'zh']) {
        const localeKey = LOCALE_ROOT_KEYS[locale];
        const base = computeClosure([...htmlRootKeys, localeKey], `B_${locale}`);
        const cockpit = computeClosure([COCKPIT_ROOT_KEY], `C(CockpitView)`);
        const learn = computeClosure([LEARN_ROOT_KEY, WORKER_ROOT_KEY], `C(LearnView ∪ datasetWorker)`);

        for (const c of base.cssFiles) initialCssSet.add(c);
        for (const c of cockpit.cssFiles) initialCssSet.add(c);

        const I_files = new Map([...base.files, ...cockpit.files]);
        const L_files = new Map();
        for (const [f, m] of learn.files.entries()) {
          if (!base.files.has(f)) L_files.set(f, m);
        }
        const T_learn_files = new Map([...base.files, ...learn.files]);

        const I_app_files = [...I_files.values()].filter((m) => !isVendorReactFile(m.file));
        const L_core_files = [...L_files.values()].filter((m) => isLearnCoreSimVizFile(m.file));
        const I_learn_leaks = [...I_files.values()].filter((m) => isLearnDependencyFile(m.file));

        perLocale[locale] = {
          baseCount: base.files.size,
          initialCount: I_files.size,
          learnIncrementalCount: L_files.size,
          coldLearnCount: T_learn_files.size,
          B: closureMetrics(base.files),
          I: closureMetrics(I_files),
          I_app: sumMetrics(I_app_files),
          I_learn_leak_raw: sumMetrics(I_learn_leaks).raw,
          L: closureMetrics(L_files),
          L_core: sumMetrics(L_core_files),
          T_learn: closureMetrics(T_learn_files),
          I_files: [...I_files.values()],
          L_files: [...L_files.values()],
          L_core_files,
          T_learn_files: [...T_learn_files.values()],
        };
      }

      // Max across locales independently per metric
      const maxI_gz = Math.max(perLocale.en.I.gz, perLocale.zh.I.gz);
      const maxI_br = Math.max(perLocale.en.I.br, perLocale.zh.I.br);
      const maxI_app_gz = Math.max(perLocale.en.I_app.gz, perLocale.zh.I_app.gz);
      const maxI_app_br = Math.max(perLocale.en.I_app.br, perLocale.zh.I_app.br);
      const maxI_app_raw = Math.max(perLocale.en.I_app.raw, perLocale.zh.I_app.raw);
      const maxI_learn_leak = Math.max(
        perLocale.en.I_learn_leak_raw,
        perLocale.zh.I_learn_leak_raw
      );
      const maxL_gz = Math.max(perLocale.en.L.gz, perLocale.zh.L.gz);
      const maxL_core_gz = Math.max(perLocale.en.L_core.gz, perLocale.zh.L_core.gz);
      const maxColdLearn_gz = Math.max(perLocale.en.T_learn.gz, perLocale.zh.T_learn.gz);
      const maxColdLearn_br = Math.max(perLocale.en.T_learn.br, perLocale.zh.T_learn.br);

      const htmlLocaleCount = htmlJsFiles.filter((f) => isLocaleFile(f)).length;
      const effectiveRouteRequestCount = Math.max(
        perLocale.en.initialCount,
        perLocale.zh.initialCount
      );

      // JS Gates: Hard Caps (<=) + R3 Targets (<)
      record('Initial / JS (I_l max_l) gz [hard cap]', maxI_gz, BUDGETS.totalInitialJsGzHard, 'B', '<=');
      record('Initial / JS (I_l max_l) gz [R3 target]', maxI_gz, BUDGETS.totalInitialJsGzTarget, 'B', '<');
      record('Initial / JS (I_l max_l) br [hard cap]', maxI_br, BUDGETS.totalInitialJsBrHard, 'B', '<=');
      record('Initial / JS (I_l max_l) br [R3 target]', maxI_br, BUDGETS.totalInitialJsBrTarget, 'B', '<');
      record(
        'Initial / HTML JS entry request count',
        htmlJsFiles.length,
        BUDGETS.maxInitialHtmlJsRequests,
        'files',
        '<='
      );
      record('Initial / HTML locale chunk count', htmlLocaleCount, 1, 'files', '<=');
      record('App-initial JS (I_l max_l excl. vendor-react) gz', maxI_app_gz, BUDGETS.appInitialJsGzHard, 'B', '<=');
      record('App-initial JS (I_l max_l excl. vendor-react) br', maxI_app_br, BUDGETS.appInitialJsBrHard, 'B', '<=');
      record('App-initial JS (I_l max_l excl. vendor-react) raw', maxI_app_raw, BUDGETS.appInitialJsRawHard, 'B', '<=');
      record('Initial / Learn dependency leak in I_l', maxI_learn_leak, 0, 'B', '===');

      // LearnView incremental L_l gates
      if (perLocale.en.L_files.length === 0 || perLocale.zh.L_files.length === 0) {
        failures.push('LearnView incremental closure L_l is empty.');
      }
      if (perLocale.en.L_core_files.length === 0 || perLocale.zh.L_core_files.length === 0) {
        failures.push('LearnView sim+viz core chunks missing from L_l.');
      }
      record('LearnView Incremental (L_l max_l) gz [hard cap]', maxL_gz, BUDGETS.learnIncrementalGzHard, 'B', '<=');
      record('LearnView Incremental (L_l max_l) gz [R3 target]', maxL_gz, BUDGETS.learnIncrementalGzTarget, 'B', '<');
      record('LearnView sim+viz core (in L_l max_l) gz', maxL_core_gz, BUDGETS.learnCoreSimVizGzHard, 'B', '<=');

      // Initial CSS deduplicated via HTML + manifest
      const publicCssRels = ['assets/design-tokens.css', 'assets/lab-primitives.css'];
      for (const rel of publicCssRels) initialCssSet.add(rel);

      const publicCssMetrics = publicCssRels.map(metricForRel).filter(Boolean);
      const appCssMetrics = [...initialCssSet]
        .filter((rel) => !publicCssRels.includes(rel))
        .map(metricForRel)
        .filter(Boolean);
      const combinedCssMetrics = [...initialCssSet].map(metricForRel).filter(Boolean);

      const hasIndexCss = appCssMetrics.some(
        (m) => /^index-.*\.css$/i.test(m.name) && m.raw > 0
      );
      if (!hasIndexCss) {
        failures.push('Missing non-empty App CSS (assets/index-*.css) in initial CSS closure.');
      }
      record('App CSS non-empty index-*.css present', hasIndexCss ? 1 : 0, 1, 'files', '===');

      const publicCssSum = sumMetrics(publicCssMetrics);
      const appCssSum = sumMetrics(appCssMetrics);
      const combinedCssSum = sumMetrics(combinedCssMetrics);

      record('Public CSS gz [hard cap]', publicCssSum.gz, BUDGETS.publicCssGzHard, 'B', '<=');
      record('Public CSS gz [R3 target]', publicCssSum.gz, BUDGETS.publicCssGzTarget, 'B', '<');
      record('App CSS gz [hard cap]', appCssSum.gz, BUDGETS.appCssGzHard, 'B', '<=');
      record('App CSS gz [R3 target]', appCssSum.gz, BUDGETS.appCssGzTarget, 'B', '<');
      record('Combined Initial CSS gz [hard cap]', combinedCssSum.gz, BUDGETS.combinedCssGzHard, 'B', '<=');
      record('Combined Initial CSS gz [R3 target]', combinedCssSum.gz, BUDGETS.combinedCssGzTarget, 'B', '<');

      report = {
        ok: failures.length === 0,
        distDir,
        manifestPath,
        budgets: BUDGETS,
        checks,
        failures,
        sidecars: {
          eligibleFiles: eligibleAbs.length,
          expectedSidecars: expectedSidecarCount,
          validSidecars: validSidecarCount,
        },
        requests: {
          htmlEntryJsRequests: htmlJsFiles.length,
          effectiveRouteJsRequests: effectiveRouteRequestCount,
        },
        summary: {
          initialMaxGz: maxI_gz,
          initialMaxBr: maxI_br,
          appInitialMaxGz: maxI_app_gz,
          appInitialMaxBr: maxI_app_br,
          appInitialMaxRaw: maxI_app_raw,
          learnIncrementalMaxGz: maxL_gz,
          learnCoreMaxGz: maxL_core_gz,
          coldLearnMaxGz: maxColdLearn_gz,
          coldLearnMaxBr: maxColdLearn_br,
          publicCssGz: publicCssSum.gz,
          appCssGz: appCssSum.gz,
          combinedCssGz: combinedCssSum.gz,
        },
        locales: {
          en: {
            B: perLocale.en.B,
            I: perLocale.en.I,
            L: perLocale.en.L,
            T_learn: perLocale.en.T_learn,
            I_files: perLocale.en.I_files,
            L_files: perLocale.en.L_files,
          },
          zh: {
            B: perLocale.zh.B,
            I: perLocale.zh.I,
            L: perLocale.zh.L,
            T_learn: perLocale.zh.T_learn,
            I_files: perLocale.zh.I_files,
            L_files: perLocale.zh.L_files,
          },
        },
        css: {
          public: publicCssMetrics,
          app: appCssMetrics,
          combined: combinedCssSum,
        },
      };
    }
  }

  if (jsonMode) {
    console.log(
      JSON.stringify(
        report ?? { ok: false, distDir, manifestPath, checks, failures },
        null,
        2
      )
    );
  } else {
    console.log('\ncolab_easy2use v2.1 Formal Manifest-Closure Budget Report');
    console.log('=========================================================');
    for (const c of checks) {
      const mark = c.ok ? 'PASS' : 'FAIL';
      const val =
        c.unit === 'B'
          ? `${fmtBytes(c.actual)} (${c.comparator} ${fmtBytes(c.limit)})`
          : `${c.actual} (${c.comparator} ${c.limit} ${c.unit})`;
      console.log(`[${mark}] ${c.label}: ${val}`);
    }
    if (report) {
      console.log(
        `\nRoute Requests: HTML entry=${report.requests.htmlEntryJsRequests} files | Effective / route (I_l)=${report.requests.effectiveRouteJsRequests} files`
      );
      console.log(
        `Cold /learn total (T_learn, max_l): gz ${fmtBytes(report.summary.coldLearnMaxGz)} | br ${fmtBytes(report.summary.coldLearnMaxBr)}`
      );
      console.log('\nInitial / JS closure I_zh:');
      for (const f of report.locales.zh.I_files) {
        console.log(`  - ${f.file}: raw ${fmtBytes(f.raw)} | gz ${fmtBytes(f.gz)} | br ${fmtBytes(f.br)}`);
      }
      console.log('\nLearnView incremental closure L_zh:');
      for (const f of report.locales.zh.L_files) {
        console.log(`  - ${f.file}: raw ${fmtBytes(f.raw)} | gz ${fmtBytes(f.gz)} | br ${fmtBytes(f.br)}`);
      }
      console.log('\nInitial CSS (Public + App):');
      for (const f of [...report.css.public, ...report.css.app]) {
        console.log(`  - ${f.file}: raw ${fmtBytes(f.raw)} | gz ${fmtBytes(f.gz)} | br ${fmtBytes(f.br)}`);
      }
    }
    console.log('');
  }

  if (failures.length > 0) {
    if (!jsonMode) {
      console.error('Budget gate FAILED:');
      for (const err of failures) {
        console.error(`  x ${err}`);
      }
    }
    process.exit(1);
  }
}

run();
