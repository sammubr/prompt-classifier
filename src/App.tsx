import { useEffect, useMemo, useRef, useState } from 'react'
import {
  avaliar,
  classificar,
  descartarClassificador,
  HIPERPARAMETROS,
  treinarClassificador,
  type Avaliacao,
  type Classificador,
  type ExemploRotulado,
  type ResultadoClassificacao,
} from './model/classificador.ts'
import { CATEGORIAS, DESCRICOES, ROTULOS, type Categoria } from './model/categorias.ts'
import { carregarExemplos, dividirTreinoAvaliacao, VERSAO_DADOS } from './model/dados.ts'
import { normalizar } from './model/preprocessamento.ts'

const EXEMPLOS_CLICAVEIS = [
  'Quais regras precisamos definir para cancelar uma venda?',
  'Implemente o cancelamento de uma venda.',
  'Escreva um teste para o cancelamento de uma venda já faturada.',
  'Por que cancelar uma venda está devolvendo o estoque duas vezes?',
  'O teste de login falhou, descubra a causa.',
  'Implemente um teste de regressão para o desconto progressivo.',
]

// A divisão treino/avaliação acontece uma única vez, antes de qualquer vocabulário ser montado.
const DIVISAO = dividirTreinoAvaliacao(carregarExemplos())
const TEXTOS_AVALIACAO = new Set(DIVISAO.avaliacao.map((e) => normalizar(e.texto)))

interface EstadoModelo {
  versao: number
  classificador: Classificador
  avaliacao: Avaliacao
  correcoesUsadas: number
  concluidoEm: Date
}

interface Feedback {
  texto: string
  sugerida: Categoria
  correta: Categoria
  /** Versão do modelo que já incluiu este feedback no treino (null = ainda não usado). */
  usadoNaVersao: number | null
}

interface Consulta {
  texto: string
  resultado: ResultadoClassificacao
  versaoModelo: number
}

const pct = (valor: number) => `${(valor * 100).toFixed(1).replace('.', ',')}%`

export default function App() {
  const [modelo, setModelo] = useState<EstadoModelo | null>(null)
  const [avaliacaoAnterior, setAvaliacaoAnterior] = useState<{ versao: number; avaliacao: Avaliacao } | null>(null)
  const [treinando, setTreinando] = useState(true)
  const [erroTreino, setErroTreino] = useState<string | null>(null)
  const [texto, setTexto] = useState('')
  const [consulta, setConsulta] = useState<Consulta | null>(null)
  const [feedbacks, setFeedbacks] = useState<Feedback[]>([])
  const modeloRef = useRef<EstadoModelo | null>(null)

  useEffect(() => {
    let cancelado = false
    treinarClassificador(DIVISAO.treino)
      .then((classificador) => {
        if (cancelado) {
          descartarClassificador(classificador)
          return
        }
        const estado: EstadoModelo = {
          versao: 1,
          classificador,
          avaliacao: avaliar(classificador, DIVISAO.avaliacao),
          correcoesUsadas: 0,
          concluidoEm: new Date(),
        }
        modeloRef.current = estado
        setModelo(estado)
        setTreinando(false)
      })
      .catch((e: unknown) => {
        if (!cancelado) {
          setErroTreino(String(e))
          setTreinando(false)
        }
      })
    return () => {
      cancelado = true
    }
  }, [])

  function executarClassificacao(entrada: string) {
    if (!modelo) return
    setConsulta({ texto: entrada, resultado: classificar(modelo.classificador, entrada), versaoModelo: modelo.versao })
  }

  function registrarFeedback(correta: Categoria) {
    if (!consulta || consulta.resultado.tipo !== 'ok') return
    const { texto: t, resultado } = consulta
    setFeedbacks((atual) => [
      ...atual.filter((f) => normalizar(f.texto) !== normalizar(t)),
      { texto: t, sugerida: resultado.categoria, correta, usadoNaVersao: null },
    ])
  }

  async function retreinar() {
    const anterior = modeloRef.current
    if (!anterior || feedbacks.length === 0) return
    setTreinando(true)
    setErroTreino(null)
    const snapshot = feedbacks
    const extras: ExemploRotulado[] = snapshot.map((f) => ({ texto: f.texto, categoria: f.correta }))
    try {
      const classificador = await treinarClassificador([...DIVISAO.treino, ...extras])
      const novo: EstadoModelo = {
        versao: anterior.versao + 1,
        classificador,
        avaliacao: avaliar(classificador, DIVISAO.avaliacao),
        correcoesUsadas: extras.length,
        concluidoEm: new Date(),
      }
      modeloRef.current = novo
      setAvaliacaoAnterior({ versao: anterior.versao, avaliacao: anterior.avaliacao })
      setModelo(novo)
      setFeedbacks((atual) =>
        atual.map((f) => (snapshot.includes(f) ? { ...f, usadoNaVersao: novo.versao } : f)),
      )
      setConsulta((c) =>
        c ? { texto: c.texto, resultado: classificar(classificador, c.texto), versaoModelo: novo.versao } : c,
      )
      descartarClassificador(anterior.classificador)
    } catch (e) {
      setErroTreino(String(e))
    } finally {
      setTreinando(false)
    }
  }

  const feedbackDaConsulta = consulta
    ? feedbacks.find((f) => normalizar(f.texto) === normalizar(consulta.texto))
    : undefined

  return (
    <main>
      <header>
        <h1>Classificador de prompts de desenvolvimento</h1>
        <p className="subtitulo">
          Sugere a intenção principal de um prompt: Planejamento, Desenvolvimento, Testes ou Investigação. O modelo é
          treinado com TensorFlow.js no seu navegador; nenhum texto é enviado pela rede.
        </p>
        <StatusModelo modelo={modelo} treinando={treinando} erro={erroTreino} />
      </header>

      <section aria-labelledby="titulo-classificar">
        <h2 id="titulo-classificar">1. Classificar um prompt</h2>
        <form
          onSubmit={(e) => {
            e.preventDefault()
            executarClassificacao(texto)
          }}
        >
          <label htmlFor="prompt">Prompt</label>
          <textarea
            id="prompt"
            rows={3}
            value={texto}
            placeholder="Ex.: Por que o relatório de vendas está mostrando valores duplicados?"
            onChange={(e) => setTexto(e.target.value)}
          />
          <button type="submit" disabled={!modelo}>
            Classificar
          </button>
        </form>
        <div className="exemplos">
          <span>Exemplos:</span>
          {EXEMPLOS_CLICAVEIS.map((exemplo) => (
            <button
              key={exemplo}
              type="button"
              className="chip"
              disabled={!modelo}
              onClick={() => {
                setTexto(exemplo)
                executarClassificacao(exemplo)
              }}
            >
              {exemplo}
            </button>
          ))}
        </div>

        {consulta && (
          <ResultadoView
            consulta={consulta}
            feedback={feedbackDaConsulta}
            onFeedback={registrarFeedback}
          />
        )}
      </section>

      <section aria-labelledby="titulo-correcoes">
        <h2 id="titulo-correcoes">2. Minhas correções</h2>
        {feedbacks.length === 0 ? (
          <p className="nota">
            Nenhum feedback ainda. Depois de classificar, confirme ou corrija a sugestão. O feedback fica só na memória
            desta aba e se perde ao recarregar a página.
          </p>
        ) : (
          <ul className="feedbacks">
            {feedbacks.map((f) => (
              <li key={f.texto}>
                <span className="texto-feedback">“{f.texto}”</span>
                <span>
                  {f.sugerida === f.correta
                    ? `confirmado como ${ROTULOS[f.correta]}`
                    : `${ROTULOS[f.sugerida]} → corrigido para ${ROTULOS[f.correta]}`}
                </span>
                <span className="nota">
                  {f.usadoNaVersao ? `usado no modelo v${f.usadoNaVersao}` : 'ainda não usado no treino'}
                </span>
                {TEXTOS_AVALIACAO.has(normalizar(f.texto)) && (
                  <span className="alerta">
                    Este texto também está no conjunto de avaliação: após o retreino, o acerto nele deixa de ser uma
                    medida justa.
                  </span>
                )}
              </li>
            ))}
          </ul>
        )}
        <button type="button" onClick={retreinar} disabled={treinando || !modelo || feedbacks.length === 0}>
          {treinando && modelo ? 'Retreinando…' : 'Retreinar com minhas correções'}
        </button>
        <p className="nota">
          O retreino recomeça do zero com os {DIVISAO.treino.length} exemplos de treino mais o seu feedback. O
          vocabulário é remontado e pode ganhar palavras novas. Os exemplos de avaliação nunca entram no treino.
        </p>
      </section>

      <section aria-labelledby="titulo-avaliacao">
        <h2 id="titulo-avaliacao">3. Avaliação em exemplos reservados</h2>
        {modelo ? (
          <AvaliacaoView modelo={modelo} anterior={avaliacaoAnterior} />
        ) : (
          <p className="nota">Aguardando o primeiro treino…</p>
        )}
      </section>

      <section aria-labelledby="titulo-como">
        <h2 id="titulo-como">4. Como o modelo aprende</h2>
        {modelo && <ComoFunciona modelo={modelo} />}
      </section>

      <footer>
        Conjunto de dados v{VERSAO_DADOS} · {DIVISAO.treino.length + DIVISAO.avaliacao.length} prompts fictícios ·
        Projeto acadêmico
      </footer>
    </main>
  )
}

function StatusModelo({
  modelo,
  treinando,
  erro,
}: {
  modelo: EstadoModelo | null
  treinando: boolean
  erro: string | null
}) {
  if (erro) return <p className="status erro">Falha no treino: {erro}</p>
  if (!modelo) return <p className="status">Treinando o modelo inicial no navegador…</p>
  return (
    <p className="status pronto" role="status">
      {modelo.versao === 1
        ? `Modelo v1 pronto: treinado com ${modelo.classificador.quantidadeTreino} exemplos.`
        : `Modelo atualizado para v${modelo.versao}: treinado com ${modelo.classificador.quantidadeTreino} exemplos (${modelo.correcoesUsadas} do seu feedback), concluído às ${modelo.concluidoEm.toLocaleTimeString('pt-BR')}.`}
      {treinando && ' Retreino em andamento; o modelo atual continua respondendo até ele terminar.'}
    </p>
  )
}

function ResultadoView({
  consulta,
  feedback,
  onFeedback,
}: {
  consulta: Consulta
  feedback: Feedback | undefined
  onFeedback: (c: Categoria) => void
}) {
  const { resultado } = consulta

  if (resultado.tipo === 'vazio') {
    return (
      <div className="resultado aviso" role="status">
        Digite um prompt antes de classificar. Sem palavras não há o que transformar em números.
      </div>
    )
  }
  if (resultado.tipo === 'nenhuma-palavra-conhecida') {
    return (
      <div className="resultado aviso" role="status">
        <p>
          Nenhuma palavra deste texto está no vocabulário do modelo, então a entrada vira um vetor só de zeros e
          qualquer categoria seria um palpite arbitrário. Por isso nenhuma sugestão é exibida.
        </p>
        <p className="nota">Palavras desconhecidas: {resultado.ignoradas.join(', ')}</p>
      </div>
    )
  }

  const pro = resultado.contribuicoes.filter((c) => c.peso > 0).slice(0, 6)
  const contra = resultado.contribuicoes.filter((c) => c.peso < 0).slice(-4).reverse()

  return (
    <div className="resultado" role="status">
      <p className="sugestao">
        Categoria sugerida: <strong>{ROTULOS[resultado.categoria]}</strong>
        <span className="nota"> (modelo v{consulta.versaoModelo})</span>
      </p>
      <p className="nota">{DESCRICOES[resultado.categoria]}</p>

      <ul className="barras" aria-label="Pontuação softmax por categoria">
        {CATEGORIAS.map((c) => (
          <li key={c} className={c === resultado.categoria ? 'destaque' : ''}>
            <span className="rotulo">{ROTULOS[c]}</span>
            <span className="trilho">
              <span className="barra" style={{ width: `${resultado.pontuacoes[c] * 100}%` }} />
            </span>
            <span className="valor">{pct(resultado.pontuacoes[c])}</span>
          </li>
        ))}
      </ul>
      <p className="nota">
        A pontuação softmax indica a preferência do modelo entre as quatro categorias. Ela não é a probabilidade de a
        sugestão estar certa.
      </p>

      <details>
        <summary>Por que esta sugestão?</summary>
        <p>
          Palavras reconhecidas ({resultado.reconhecidas.length}): {resultado.reconhecidas.join(', ')}
        </p>
        {resultado.ignoradas.length > 0 && (
          <p>Palavras ignoradas por não estarem no vocabulário: {resultado.ignoradas.join(', ')}</p>
        )}
        {pro.length > 0 && (
          <p>
            Pesos que puxaram para {ROTULOS[resultado.categoria]}:{' '}
            {pro.map((c) => `${c.palavra} (${c.peso.toFixed(2)})`).join(', ')}
          </p>
        )}
        {contra.length > 0 && (
          <p>
            Pesos que puxaram contra: {contra.map((c) => `${c.palavra} (${c.peso.toFixed(2)})`).join(', ')}
          </p>
        )}
      </details>

      <div className="feedback">
        <span>A sugestão está correta?</span>
        <button type="button" onClick={() => onFeedback(resultado.categoria)}>
          Confirmar {ROTULOS[resultado.categoria]}
        </button>
        <span>ou corrigir para:</span>
        {CATEGORIAS.filter((c) => c !== resultado.categoria).map((c) => (
          <button key={c} type="button" className="secundario" onClick={() => onFeedback(c)}>
            {ROTULOS[c]}
          </button>
        ))}
      </div>
      {feedback && (
        <p className="nota">
          Feedback registrado: {ROTULOS[feedback.correta]}.{' '}
          {feedback.usadoNaVersao ? `Já usado no modelo v${feedback.usadoNaVersao}.` : 'Ainda não usado no treino.'}
        </p>
      )}
    </div>
  )
}

function AvaliacaoView({
  modelo,
  anterior,
}: {
  modelo: EstadoModelo
  anterior: { versao: number; avaliacao: Avaliacao } | null
}) {
  const { acertos, total, matriz, erros } = modelo.avaliacao
  return (
    <>
      <p className="placar">
        Modelo v{modelo.versao}: <strong>{acertos}</strong> de <strong>{total}</strong> exemplos reservados
        classificados corretamente ({pct(acertos / total)}).
        {anterior && (
          <span className="nota">
            {' '}
            Antes do retreino (v{anterior.versao}): {anterior.avaliacao.acertos} de {anterior.avaliacao.total}.
          </span>
        )}
      </p>
      <p className="nota">
        São {total} prompts separados por grupo antes de montar o vocabulário. Com tão poucos exemplos, cada acerto
        ou erro muda o percentual em {pct(1 / total)}.
      </p>
      <table className="matriz">
        <caption>Matriz de confusão: linhas = categoria real, colunas = categoria prevista</caption>
        <thead>
          <tr>
            <th scope="col">Real \ Prevista</th>
            {CATEGORIAS.map((c) => (
              <th key={c} scope="col">
                {ROTULOS[c]}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {CATEGORIAS.map((real, i) => (
            <tr key={real}>
              <th scope="row">{ROTULOS[real]}</th>
              {CATEGORIAS.map((prevista, j) => (
                <td key={prevista} className={i === j ? 'diagonal' : matriz[i][j] > 0 ? 'confusao' : ''}>
                  {matriz[i][j]}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      {erros.length > 0 && (
        <details>
          <summary>Ver os {erros.length} erros</summary>
          <ul className="erros">
            {erros.map((e) => (
              <li key={e.texto}>
                “{e.texto}” — real: {ROTULOS[e.real]}, previsto: {ROTULOS[e.prevista]}
              </li>
            ))}
          </ul>
        </details>
      )}
    </>
  )
}

function ComoFunciona({ modelo }: { modelo: EstadoModelo }) {
  const { classificador } = modelo
  const perdas = classificador.historicoPerda
  const caminho = useMemo(() => {
    const max = Math.max(...perdas)
    return perdas
      .map((p, i) => `${i === 0 ? 'M' : 'L'}${((i / (perdas.length - 1)) * 300).toFixed(1)},${(80 - (p / max) * 76).toFixed(1)}`)
      .join(' ')
  }, [perdas])

  return (
    <div className="como">
      <ol>
        <li>
          <strong>Texto → palavras.</strong> O prompt vai para minúsculas, perde acentos e pontuação e é quebrado em
          palavras.
        </li>
        <li>
          <strong>Palavras → números.</strong> Cada uma das {classificador.vocabulario.palavras.length} palavras do
          vocabulário (montado só com o treino) é uma posição de um vetor: 1 se a palavra aparece, 0 se não.
        </li>
        <li>
          <strong>Números → previsão.</strong> Uma camada densa com {CATEGORIAS.length} saídas multiplica o vetor por
          uma matriz de pesos ({classificador.vocabulario.palavras.length} × {CATEGORIAS.length}), soma um viés por
          categoria e aplica softmax, que transforma as quatro somas em pontuações que somam 100%.
        </li>
        <li>
          <strong>Aprendizado.</strong> Os pesos começam em zero. A cada uma das {HIPERPARAMETROS.epocas} épocas, o
          otimizador Adam ajusta os pesos para reduzir a entropia cruzada entre a pontuação e a categoria correta dos{' '}
          {classificador.quantidadeTreino} exemplos de treino.
        </li>
      </ol>
      <figure>
        <svg viewBox="0 0 300 84" role="img" aria-label="Curva da perda durante o treino">
          <path d={caminho} fill="none" stroke="currentColor" strokeWidth="2" />
        </svg>
        <figcaption>
          Perda no treino: {perdas[0].toFixed(3)} na época 1 → {perdas[perdas.length - 1].toFixed(3)} na época{' '}
          {perdas.length}.
        </figcaption>
      </figure>
    </div>
  )
}
