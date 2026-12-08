/**
 * Pré-processamento compartilhado entre treino, avaliação e previsão.
 * Qualquer texto passa exatamente pelas mesmas funções antes de virar números.
 */

/** Minúsculas, sem acentos, sem pontuação. */
export function normalizar(texto: string): string {
  return texto
    .toLowerCase()
    .normalize('NFD')
    .replace(/[̀-ͯ]/g, '') // remove acentos: "investigação" -> "investigacao"
    .replace(/[^a-z0-9]+/g, ' ') // pontuação, hífens e símbolos viram espaço
    .trim()
}

/** Quebra o texto em palavras (tokens). Palavras de uma letra só ("o", "a", "e") são descartadas. */
export function tokenizar(texto: string): string[] {
  const normalizado = normalizar(texto)
  if (normalizado === '') return []
  return normalizado.split(' ').filter((palavra) => palavra.length >= 2)
}

/** Vocabulário: lista ordenada de palavras conhecidas. A posição da palavra é o índice no vetor. */
export interface Vocabulario {
  palavras: string[]
  indice: Map<string, number>
}

/** Monta o vocabulário apenas com os textos recebidos (no projeto: somente os de treino). */
export function montarVocabulario(textos: string[]): Vocabulario {
  const conjunto = new Set<string>()
  for (const texto of textos) {
    for (const palavra of tokenizar(texto)) conjunto.add(palavra)
  }
  const palavras = [...conjunto].sort()
  return { palavras, indice: new Map(palavras.map((p, i) => [p, i])) }
}

export interface TextoVetorizado {
  /** Vetor "saco de palavras": 1 se a palavra do vocabulário aparece no texto, 0 caso contrário. */
  vetor: number[]
  reconhecidas: string[]
  ignoradas: string[]
}

export function vetorizar(texto: string, vocabulario: Vocabulario): TextoVetorizado {
  const vetor = new Array<number>(vocabulario.palavras.length).fill(0)
  const reconhecidas = new Set<string>()
  const ignoradas = new Set<string>()
  for (const palavra of tokenizar(texto)) {
    const i = vocabulario.indice.get(palavra)
    if (i === undefined) {
      ignoradas.add(palavra)
    } else {
      vetor[i] = 1
      reconhecidas.add(palavra)
    }
  }
  return { vetor, reconhecidas: [...reconhecidas], ignoradas: [...ignoradas] }
}
