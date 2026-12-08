import assert from 'node:assert/strict'
import { test } from 'node:test'
import { avaliar, classificar, treinarClassificador } from '../src/model/classificador.ts'
import { CATEGORIAS } from '../src/model/categorias.ts'
import { carregarExemplos, dividirTreinoAvaliacao } from '../src/model/dados.ts'
import { montarVocabulario, normalizar, tokenizar, vetorizar } from '../src/model/preprocessamento.ts'

const exemplos = carregarExemplos()
const divisao = dividirTreinoAvaliacao(exemplos)

test('pré-processamento remove acentos, pontuação e palavras de uma letra', () => {
  assert.equal(normalizar('Investigação: POR QUE o e-mail falhou?'), 'investigacao por que o e mail falhou')
  assert.deepEqual(tokenizar('Por que o e-mail falhou?'), ['por', 'que', 'mail', 'falhou'])
  assert.deepEqual(tokenizar('   ?!  '), [])
})

test('vetorização marca palavras conhecidas e separa as desconhecidas', () => {
  const vocabulario = montarVocabulario(['teste do login', 'cancelar venda'])
  const r = vetorizar('Teste a venda xpto', vocabulario)
  assert.deepEqual(r.reconhecidas.sort(), ['teste', 'venda'])
  assert.deepEqual(r.ignoradas, ['xpto'])
  assert.equal(r.vetor.reduce((a, b) => a + b, 0), 2)
})

test('conjunto de dados tem pelo menos 40 prompts por categoria e nenhum texto repetido', () => {
  for (const c of CATEGORIAS) {
    assert.ok(exemplos.filter((e) => e.categoria === c).length >= 40, c)
  }
  const normalizados = exemplos.map((e) => normalizar(e.texto))
  assert.equal(new Set(normalizados).size, normalizados.length)
})

test('cada grupo de paráfrases tem uma única categoria', () => {
  const categoriaDoGrupo = new Map<string, string>()
  for (const e of exemplos) {
    assert.equal(categoriaDoGrupo.get(e.grupo) ?? e.categoria, e.categoria, e.grupo)
    categoriaDoGrupo.set(e.grupo, e.categoria)
  }
})

test('divisão treino/avaliação é por grupo, estratificada e reprodutível', () => {
  const gruposTreino = new Set(divisao.treino.map((e) => e.grupo))
  assert.ok(divisao.avaliacao.every((e) => !gruposTreino.has(e.grupo)))
  assert.equal(divisao.treino.length + divisao.avaliacao.length, exemplos.length)
  for (const c of CATEGORIAS) {
    assert.ok(divisao.avaliacao.some((e) => e.categoria === c), c)
  }
  assert.deepEqual(dividirTreinoAvaliacao(exemplos), divisao)
})

test('modelo treina, prevê com softmax e trata entradas sem palavras conhecidas', async () => {
  const classificador = await treinarClassificador(divisao.treino)
  const perdas = classificador.historicoPerda
  assert.ok(perdas[perdas.length - 1] < perdas[0], 'a perda deve cair durante o treino')

  // Vocabulário vem apenas do treino.
  const vocabularioTreino = montarVocabulario(divisao.treino.map((e) => e.texto))
  assert.deepEqual(classificador.vocabulario.palavras, vocabularioTreino.palavras)

  assert.equal(classificar(classificador, '').tipo, 'vazio')
  assert.equal(classificar(classificador, '?!').tipo, 'vazio')
  assert.equal(classificar(classificador, 'zzzz qwerty').tipo, 'nenhuma-palavra-conhecida')

  const r = classificar(classificador, 'Por que o login está falhando?')
  assert.equal(r.tipo, 'ok')
  if (r.tipo === 'ok') {
    const soma = CATEGORIAS.reduce((s, c) => s + r.pontuacoes[c], 0)
    assert.ok(Math.abs(soma - 1) < 1e-5)
    assert.ok(CATEGORIAS.every((c) => r.pontuacoes[c] <= r.pontuacoes[r.categoria]))
  }

  const resultado = avaliar(classificador, divisao.avaliacao)
  assert.equal(resultado.total, divisao.avaliacao.length)
  assert.equal(resultado.matriz.flat().reduce((a, b) => a + b, 0), resultado.total)
  const diagonal = resultado.matriz.reduce((s, linha, i) => s + linha[i], 0)
  assert.equal(diagonal, resultado.acertos)
  classificador.modelo.dispose()
})

test('retreino com feedback incorpora palavras novas ao vocabulário', async () => {
  const feedback = { texto: 'Faça um profiling do microsserviço de faturamento', categoria: 'investigacao' as const }
  const classificador = await treinarClassificador([...divisao.treino, feedback])
  assert.ok(classificador.vocabulario.indice.has('profiling'))
  const r = classificar(classificador, feedback.texto)
  assert.equal(r.tipo, 'ok')
  classificador.modelo.dispose()
})
