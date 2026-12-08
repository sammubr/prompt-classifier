/**
 * Treina e avalia o mesmo modelo da interface, no terminal: `npm run avaliar`.
 * Usa os mesmos módulos (dados, pré-processamento, divisão e modelo) da página.
 */
import { avaliar, classificar, treinarClassificador } from '../src/model/classificador.ts'
import { CATEGORIAS, ROTULOS } from '../src/model/categorias.ts'
import { carregarExemplos, dividirTreinoAvaliacao, VERSAO_DADOS } from '../src/model/dados.ts'

const exemplos = carregarExemplos()
const { treino, avaliacao } = dividirTreinoAvaliacao(exemplos)

console.log(`Conjunto de dados v${VERSAO_DADOS}: ${exemplos.length} exemplos`)
for (const c of CATEGORIAS) {
  const n = (lista: typeof exemplos) => lista.filter((e) => e.categoria === c).length
  console.log(`  ${ROTULOS[c].padEnd(16)} total ${n(exemplos)}  treino ${n(treino)}  avaliação ${n(avaliacao)}`)
}

const gruposTreino = new Set(treino.map((e) => e.grupo))
const vazados = avaliacao.filter((e) => gruposTreino.has(e.grupo))
console.log(`Grupos de paráfrases presentes nos dois lados: ${vazados.length}`)

const classificador = await treinarClassificador(treino)
const perda = classificador.historicoPerda
console.log(`\nVocabulário (só treino): ${classificador.vocabulario.palavras.length} palavras`)
console.log(`Perda no treino: época 1 = ${perda[0].toFixed(4)}, época ${perda.length} = ${perda[perda.length - 1].toFixed(4)}`)

const resultadoTreino = avaliar(classificador, treino)
console.log(`Acertos no próprio treino: ${resultadoTreino.acertos}/${resultadoTreino.total}`)

const resultado = avaliar(classificador, avaliacao)
console.log(`\nAvaliação (exemplos reservados): ${resultado.acertos}/${resultado.total} acertos`)
console.log('\nMatriz de confusão (linhas = categoria real, colunas = prevista)')
console.log(''.padEnd(16) + CATEGORIAS.map((c) => ROTULOS[c].slice(0, 6).padStart(8)).join(''))
CATEGORIAS.forEach((c, i) => {
  console.log(ROTULOS[c].padEnd(16) + resultado.matriz[i].map((v) => String(v).padStart(8)).join(''))
})

if (resultado.erros.length > 0) {
  console.log('\nErros na avaliação:')
  for (const erro of resultado.erros) {
    console.log(`  [real ${ROTULOS[erro.real]} → previsto ${ROTULOS[erro.prevista]}] ${erro.texto}`)
  }
}

const exemplosDoEnunciado = [
  'Quais regras precisamos definir para cancelar uma venda?',
  'Implemente o cancelamento de uma venda.',
  'Escreva um teste para o cancelamento de uma venda já faturada.',
  'Por que cancelar uma venda está devolvendo o estoque duas vezes?',
]
console.log('\nExemplos do enunciado (atenção: podem estar no treino):')
for (const texto of exemplosDoEnunciado) {
  const r = classificar(classificador, texto)
  const local = treino.some((e) => e.texto === texto) ? 'treino' : 'avaliação'
  if (r.tipo === 'ok') {
    console.log(`  ${ROTULOS[r.categoria].padEnd(16)} ${(r.pontuacoes[r.categoria] * 100).toFixed(1)}%  (${local}) ${texto}`)
  }
}
