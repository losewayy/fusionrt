import { svelte } from '@sveltejs/vite-plugin-svelte'
import tailwind from '@tailwindcss/vite'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [tailwind(), svelte()],
  build: {
    license: { fileName: 'THIRD_PARTY_LICENSES.txt' },
    outDir: 'build/dashboard',
    assetsInlineLimit: Number.MAX_SAFE_INTEGER,
    cssCodeSplit: false,
    rollupOptions: {
      input: 'dashboard.html',
      output: { entryFileNames: 'dashboard.js', assetFileNames: 'dashboard.[ext]', inlineDynamicImports: true },
    },
  },
})
