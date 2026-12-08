import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  // Caminhos relativos: o build pode ser servido de qualquer subpasta (ex.: GitHub Pages).
  base: './',
  // O TensorFlow.js sozinho passa de 500 kB; o aviso padrão não ajuda neste projeto.
  build: { chunkSizeWarningLimit: 1000 },
})
