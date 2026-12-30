import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

const PRECOMPRESS_EXTS = new Set(['.js', '.css', '.html', '.svg']);

interface NodeDirent {
  name: string;
  isDirectory(): boolean;
  isFile(): boolean;
}

interface NodeFs {
  existsSync(p: string): boolean;
  readdirSync(p: string, opts: { withFileTypes: true }): NodeDirent[];
  readFileSync(p: string): Uint8Array;
  readFileSync(p: string, enc: 'utf8'): string;
  writeFileSync(p: string, data: Uint8Array | string): void;
  rmSync(p: string, opts: { recursive?: boolean; force?: boolean }): void;
  promises: {
    readFile(p: string): Promise<Uint8Array>;
    writeFile(p: string, data: Uint8Array): Promise<void>;
  };
}

interface NodePath {
  join(...parts: string[]): string;
  resolve(...parts: string[]): string;
  extname(p: string): string;
}

interface NodeZlib {
  constants: {
    BROTLI_PARAM_QUALITY: number;
    BROTLI_PARAM_MODE: number;
    BROTLI_MODE_TEXT: number;
  };
  gzip(
    buf: Uint8Array,
    opts: { level: number },
    cb: (err: Error | null, res: Uint8Array) => void
  ): void;
  brotliCompress(
    buf: Uint8Array,
    opts: { params: Record<number, number> },
    cb: (err: Error | null, res: Uint8Array) => void
  ): void;
}

function loadBuiltin<T>(specifier: string): Promise<T> {
  return import(/* @vite-ignore */ specifier) as Promise<T>;
}

function walkFiles(fs: NodeFs, path: NodePath, dir: string): string[] {
  if (!fs.existsSync(dir)) return [];
  const results: string[] = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...walkFiles(fs, path, full));
    } else if (entry.isFile()) {
      results.push(full);
    }
  }
  return results;
}

function gzipAsync(zlib: NodeZlib, buf: Uint8Array): Promise<Uint8Array> {
  return new Promise((resolve, reject) => {
    zlib.gzip(buf, { level: 9 }, (err, res) => (err ? reject(err) : resolve(res)));
  });
}

function brotliAsync(zlib: NodeZlib, buf: Uint8Array): Promise<Uint8Array> {
  return new Promise((resolve, reject) => {
    zlib.brotliCompress(
      buf,
      {
        params: {
          [zlib.constants.BROTLI_PARAM_QUALITY]: 11,
          [zlib.constants.BROTLI_PARAM_MODE]: zlib.constants.BROTLI_MODE_TEXT,
        },
      },
      (err, res) => (err ? reject(err) : resolve(res))
    );
  });
}

/**
 * Zero-dependency build-time manifest relocation + async precompression plugin:
 * 1. Captures emitted Web Worker metadata from Rollup's generateBundle() and records
 *    `src/sim/datasetWorker.ts` explicitly in `frontend/.vite-manifest.json`.
 * 2. Relocates `static_dist/.vite/manifest.json` -> `frontend/.vite-manifest.json`
 *    and deletes `static_dist/.vite/` so no build metadata leaks into runtime/wheel.
 * 3. Writes `.gz` (level 9) and `.br` (quality 11, BROTLI_MODE_TEXT) sidecars in parallel
 *    alongside every `.js`, `.css`, `.html`, and `.svg` asset in static_dist.
 * 4. Fails the build on empty output or negative compression savings (BP-FE-MAJ-04).
 */
function precompressStaticAssets(): Plugin {
  let rootDir = '';
  let buildOutDir = '../backend/colab_easy2use/static_dist';
  let emittedDatasetWorkerFile: string | null = null;

  return {
    name: 'colab-precompress-static-assets',
    apply: 'build',
    configResolved(config) {
      rootDir = config.root;
      buildOutDir = config.build.outDir;
    },
    generateBundle(_options, bundle) {
      emittedDatasetWorkerFile = null;
      for (const [fileName, output] of Object.entries(bundle)) {
        if (
          output.type === 'asset' &&
          /^assets\/datasetWorker-[^/]+\.js$/.test(fileName)
        ) {
          emittedDatasetWorkerFile = fileName;
          break;
        }
      }
    },
    async closeBundle() {
      const [fs, path, zlib] = await Promise.all([
        loadBuiltin<NodeFs>('node:fs'),
        loadBuiltin<NodePath>('node:path'),
        loadBuiltin<NodeZlib>('node:zlib'),
      ]);

      const resolvedOutDir = path.resolve(rootDir, buildOutDir);
      if (!fs.existsSync(resolvedOutDir)) return;

      // Relocate Vite manifest out of static_dist before precompression
      const viteDir = path.join(resolvedOutDir, '.vite');
      const srcManifest = path.join(viteDir, 'manifest.json');
      const dstManifest = path.resolve(rootDir, '.vite-manifest.json');
      if (!fs.existsSync(srcManifest)) {
        throw new Error(`Expected Vite manifest at ${srcManifest} (build.manifest must be true).`);
      }

      const manifestObj = JSON.parse(fs.readFileSync(srcManifest, 'utf8')) as Record<
        string,
        unknown
      >;
      if (!emittedDatasetWorkerFile) {
        throw new Error(
          'Expected Vite worker asset matching assets/datasetWorker-*.js in generateBundle().'
        );
      }
      manifestObj['src/sim/datasetWorker.ts'] = {
        file: emittedDatasetWorkerFile,
        name: 'datasetWorker',
        src: 'src/sim/datasetWorker.ts',
        isWorker: true,
        imports: [],
      };

      fs.writeFileSync(dstManifest, `${JSON.stringify(manifestObj, null, 2)}\n`);
      fs.rmSync(viteDir, { recursive: true, force: true });

      const eligible = walkFiles(fs, path, resolvedOutDir).filter((filePath) => {
        if (filePath.endsWith('.gz') || filePath.endsWith('.br')) return false;
        return PRECOMPRESS_EXTS.has(path.extname(filePath).toLowerCase());
      });

      await Promise.all(
        eligible.map(async (filePath) => {
          const buf = await fs.promises.readFile(filePath);
          const [gz, br] = await Promise.all([gzipAsync(zlib, buf), brotliAsync(zlib, buf)]);
          if (gz.byteLength === 0 || br.byteLength === 0) {
            throw new Error(`Empty compressed sidecar emitted for ${filePath}`);
          }
          if (gz.byteLength > buf.byteLength) {
            throw new Error(
              `Negative gzip savings for ${filePath}: ${gz.byteLength} B > raw ${buf.byteLength} B`
            );
          }
          if (br.byteLength > buf.byteLength) {
            throw new Error(
              `Negative brotli savings for ${filePath}: ${br.byteLength} B > raw ${buf.byteLength} B`
            );
          }
          await Promise.all([
            fs.promises.writeFile(`${filePath}.gz`, gz),
            fs.promises.writeFile(`${filePath}.br`, br),
          ]);
        })
      );
    },
  };
}

export default defineConfig(async () => {
  const [fs, urlMod] = await Promise.all([
    loadBuiltin<NodeFs>('node:fs'),
    loadBuiltin<{ fileURLToPath(u: string): string }>('node:url'),
  ]);
  const pkgPath = urlMod.fileURLToPath(new URL('./package.json', import.meta.url).href);
  const pkg = JSON.parse(fs.readFileSync(pkgPath, 'utf8')) as { version: string };

  return {
  define: { __APP_VERSION__: JSON.stringify(pkg.version) },
  plugins: [react(), tailwindcss(), precompressStaticAssets()],
  build: {
    outDir: '../backend/colab_easy2use/static_dist',
    emptyOutDir: true,
    manifest: true,
    sourcemap: false,
    target: 'es2022',
    rollupOptions: {
      output: {
        manualChunks(id: string) {
          const normalized = id.replace(/\\/g, '/');
          if (
            normalized.includes('/node_modules/react/') ||
            normalized.includes('/node_modules/react-dom/') ||
            normalized.includes('/node_modules/scheduler/')
          ) {
            return 'vendor-react';
          }
          // RETAIN vendor-icons by default (BP-FE-BLK-01)
          if (normalized.includes('/node_modules/lucide-react/')) {
            return 'vendor-icons';
          }
          if (
            normalized.includes('/src/sim/') ||
            normalized.includes('/src/viz/')
          ) {
            return 'learn-engine';
          }
          if (normalized.includes('/src/i18n/zh/')) {
            return 'i18n-zh';
          }
          if (normalized.includes('/src/i18n/en/')) {
            return 'i18n-en';
          }
          return undefined;
        },
      },
    },
  },
  server: {
    host: '127.0.0.1',
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        ws: true,
      },
    },
  },
  };
});
