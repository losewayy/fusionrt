import { fileURLToPath, URL } from 'node:url'
import { svelte } from '@sveltejs/vite-plugin-svelte'
import tailwind from '@tailwindcss/vite'
import { defineConfig } from 'vite'

export default defineConfig(({ mode }) => ({
  plugins: [tailwind(), svelte()],
  build: {
    license: { fileName: 'THIRD_PARTY_LICENSES.txt' },
    ...(mode === 'dashboard' ? {
      outDir: 'build/dashboard',
      assetsInlineLimit: Number.MAX_SAFE_INTEGER,
      cssCodeSplit: false,
      rollupOptions: {
        input: 'dashboard.html',
        output: { entryFileNames: 'dashboard.js', assetFileNames: 'dashboard.[ext]', inlineDynamicImports: true },
      },
    } : {}),
  },
  resolve: { alias: { $lib: fileURLToPath(new URL('./src/lib', import.meta.url)) } },
}))
