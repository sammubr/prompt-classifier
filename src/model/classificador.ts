import * as tf from '@tensorflow/tfjs-core'
import '@tensorflow/tfjs-backend-cpu'
import * as tfl from '@tensorflow/tfjs-layers'
import { CATEGORIAS, type Categoria } from './categorias.ts'
import { montarVocabulario, tokenizar, vetorizar, type Vocabulario } from './preprocessamento.ts'

export interface ExemploRotulado {
  texto: string
  categoria: Categoria
}

export const HIPERPARAMETROS = {
  epocas: 150,
  taxaAprendizado: 0.05,
  regularizacaoL2: 0.001,
}

export interface Classificador {
  modelo: tfl.Sequential
  vocabulario: Vocabulario
  /** Cópia dos pesos da camada softmax: pesos[palavra][categoria]. Usada só para explicar a previsão. */
  pesos: number[][]
  vies: number[]
  historicoPerda: number[]
  quantidadeTreino: number
}

let backendPronto: Promise<void> | null = null

/** Usa o backend de CPU: para um modelo deste tamanho é rápido e dá o mesmo resultado no navegador e no Node. */
export function prepararTensorFlow(): Promise<void> {
  backendPronto ??= tf.setBackend('cpu').then(() => tf.ready())
  return backendPronto
}

/**
 * Treina do zero uma regressão logística multinomial:
 * entrada = vetor de palavras (0/1), saída = Dense(4) com softmax.
 */
export async function treinarClassificador(exemplos: ExemploRotulado[]): Promise<Classificador> {
  await prepararTensorFlow()

  const vocabulario = montarVocabulario(exemplos.map((e) => e.texto))
  const tamanho = vocabulario.palavras.length

  const modelo = tfl.sequential()
  modelo.add(
    tfl.layers.dense({
      inputShape: [tamanho],
      units: CATEGORIAS.length,
      activation: 'softmax',
      kernelInitializer: 'zeros', // começa sem preferência por nenhuma categoria: treino determinístico
      biasInitializer: 'zeros',
      kernelRegularizer: tfl.regularizers.l2({ l2: HIPERPARAMETROS.regularizacaoL2 }),
    }),
  )
  modelo.compile({
    optimizer: tf.train.adam(HIPERPARAMETROS.taxaAprendizado),
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy'],
  })

  const xs = tf.tensor2d(exemplos.map((e) => vetorizar(e.texto, vocabulario).vetor), [exemplos.length, tamanho])
  const ys = tf.oneHot(
    tf.tensor1d(exemplos.map((e) => CATEGORIAS.indexOf(e.categoria)), 'int32'),
    CATEGORIAS.length,
  )

  const historico = await modelo.fit(xs, ys, {
    epochs: HIPERPARAMETROS.epocas,
    batchSize: exemplos.length, // lote completo: cada época usa todos os exemplos de treino
    shuffle: false,
    verbose: 0,
  })
  xs.dispose()
  ys.dispose()

  const [kernel, bias] = modelo.layers[0].getWeights()
  const pesos = (await kernel.array()) as number[][]
  const vies = (await bias.array()) as number[]

  return {
    modelo,
    vocabulario,
    pesos,
    vies,
    historicoPerda: historico.history.loss.map(Number),
    quantidadeTreino: exemplos.length,
  }
}

export function descartarClassificador(classificador: Classificador): void {
  classificador.modelo.dispose()
}

export type Pontuacoes = Record<Categoria, number>

export interface Contribuicao {
  palavra: string
  /** Peso aprendido entre a palavra e a categoria sugerida. Positivo puxa a favor, negativo puxa contra. */
  peso: number
}

export type ResultadoClassificacao =
  | { tipo: 'vazio' }
  | { tipo: 'nenhuma-palavra-conhecida'; ignoradas: string[] }
  | {
      tipo: 'ok'
      categoria: Categoria
      pontuacoes: Pontuacoes
      reconhecidas: string[]
      ignoradas: string[]
      contribuicoes: Contribuicao[]
    }

/** Probabilidades do modelo para um lote de textos já conhecidos pelo vocabulário. */
function preverLote(classificador: Classificador, vetores: number[][]): number[][] {
  return tf.tidy(() => {
    const entrada = tf.tensor2d(vetores, [vetores.length, classificador.vocabulario.palavras.length])
    const saida = classificador.modelo.predict(entrada) as tf.Tensor2D
    return saida.arraySync()
  })
}

function paraPontuacoes(probabilidades: number[]): Pontuacoes {
  return Object.fromEntries(CATEGORIAS.map((c, i) => [c, probabilidades[i]])) as Pontuacoes
}

function indiceDoMaior(valores: number[]): number {
  return valores.reduce((melhor, v, i) => (v > valores[melhor] ? i : melhor), 0)
}

export function classificar(classificador: Classificador, texto: string): ResultadoClassificacao {
  if (tokenizar(texto).length === 0) return { tipo: 'vazio' }

  const { vetor, reconhecidas, ignoradas } = vetorizar(texto, classificador.vocabulario)
  if (reconhecidas.length === 0) return { tipo: 'nenhuma-palavra-conhecida', ignoradas }

  const probabilidades = preverLote(classificador, [vetor])[0]
  const indice = indiceDoMaior(probabilidades)
  const contribuicoes = reconhecidas
    .map((palavra) => ({
      palavra,
      peso: classificador.pesos[classificador.vocabulario.indice.get(palavra)!][indice],
    }))
    .sort((a, b) => b.peso - a.peso)

  return {
    tipo: 'ok',
    categoria: CATEGORIAS[indice],
    pontuacoes: paraPontuacoes(probabilidades),
    reconhecidas,
    ignoradas,
    contribuicoes,
  }
}

export interface Avaliacao {
  acertos: number
  total: number
  /** matriz[real][prevista], na ordem de CATEGORIAS. */
  matriz: number[][]
  erros: { texto: string; real: Categoria; prevista: Categoria }[]
}

/** Avalia exemplos reservados. Todos entram na conta, mesmo que nenhuma palavra seja reconhecida. */
export function avaliar(classificador: Classificador, exemplos: ExemploRotulado[]): Avaliacao {
  const matriz = CATEGORIAS.map(() => CATEGORIAS.map(() => 0))
  const erros: Avaliacao['erros'] = []
  if (exemplos.length === 0) return { acertos: 0, total: 0, matriz, erros }

  const vetores = exemplos.map((e) => vetorizar(e.texto, classificador.vocabulario).vetor)
  const probabilidades = preverLote(classificador, vetores)
  let acertos = 0
  exemplos.forEach((exemplo, i) => {
    const real = CATEGORIAS.indexOf(exemplo.categoria)
    const prevista = indiceDoMaior(probabilidades[i])
    matriz[real][prevista]++
    if (real === prevista) acertos++
    else erros.push({ texto: exemplo.texto, real: exemplo.categoria, prevista: CATEGORIAS[prevista] })
  })
  return { acertos, total: exemplos.length, matriz, erros }
}
