import bruto from '../data/prompts.json' with { type: 'json' }
import { CATEGORIAS, ehCategoria, type Categoria } from './categorias.ts'

export interface Exemplo {
  grupo: string
  categoria: Categoria
  texto: string
}

export const VERSAO_DADOS: string = bruto.versao

export function carregarExemplos(): Exemplo[] {
  return bruto.exemplos.map((e) => {
    if (!ehCategoria(e.categoria)) throw new Error(`Categoria desconhecida no conjunto de dados: ${e.categoria}`)
    return { grupo: e.grupo, categoria: e.categoria, texto: e.texto }
  })
}

/** Gerador pseudoaleatório com semente (mulberry32): a divisão é sempre a mesma. */
function geradorComSemente(semente: number): () => number {
  let a = semente >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

export interface Divisao {
  treino: Exemplo[]
  avaliacao: Exemplo[]
}

/**
 * Separa treino e avaliação POR GRUPO (paráfrases ficam juntas) e por categoria
 * (cada categoria reserva a mesma fração dos seus grupos). Feita antes de montar o vocabulário.
 */
export function dividirTreinoAvaliacao(exemplos: Exemplo[], fracaoAvaliacao = 0.25, semente = 2026): Divisao {
  const aleatorio = geradorComSemente(semente)
  const gruposAvaliacao = new Set<string>()

  for (const categoria of CATEGORIAS) {
    const grupos = [...new Set(exemplos.filter((e) => e.categoria === categoria).map((e) => e.grupo))].sort()
    // embaralhamento de Fisher-Yates com semente
    for (let i = grupos.length - 1; i > 0; i--) {
      const j = Math.floor(aleatorio() * (i + 1))
      ;[grupos[i], grupos[j]] = [grupos[j], grupos[i]]
    }
    const quantidade = Math.round(grupos.length * fracaoAvaliacao)
    for (const g of grupos.slice(0, quantidade)) gruposAvaliacao.add(g)
  }

  return {
    treino: exemplos.filter((e) => !gruposAvaliacao.has(e.grupo)),
    avaliacao: exemplos.filter((e) => gruposAvaliacao.has(e.grupo)),
  }
}
