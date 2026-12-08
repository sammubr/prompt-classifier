# Classificador de prompts de desenvolvimento

Projeto acadêmico (pós-graduação em IA). Você digita um prompt em português e a aplicação sugere a **intenção principal** dele:

| Categoria | Intenção | Exemplo |
|---|---|---|
| Planejamento | definir regras, levantar requisitos ou decidir como implementar algo | “Quais regras precisamos definir para cancelar uma venda?” |
| Desenvolvimento | criar ou alterar código para implementar uma funcionalidade | “Implemente o cancelamento de uma venda.” |
| Testes | planejar cenários de teste, escrever testes ou validar um comportamento | “Escreva um teste para o cancelamento de uma venda já faturada.” |
| Investigação | descobrir a causa de um erro ou explicar um comportamento inesperado | “Por que cancelar uma venda está devolvendo o estoque duas vezes?” |

O modelo é treinado com **TensorFlow.js no navegador** toda vez que a página abre. Não há backend, login nem API de IA externa, e nenhum prompt é enviado pela rede.

## Como executar

Requisitos: Node.js 22.18 ou mais recente (testado com Node 24) e npm.

```bash
npm install
npm run dev        # abre em http://localhost:5173
```

Outros comandos:

```bash
npm run build      # checagem de tipos + build de produção em dist/
npm run preview    # serve o build de produção
npm test           # testes automatizados (node:test)
npm run avaliar    # treina e avalia o modelo no terminal, com a matriz de confusão
npm run lint
```

O `npm run avaliar` usa os mesmos módulos da página, então mostra no terminal os mesmos números que a interface. No Node, o TensorFlow.js imprime uma sugestão para instalar `tfjs-node`. Pode ignorar: o projeto usa o backend de CPU de propósito.

## Estrutura

```
src/data/prompts.json          conjunto de dados versionado (184 prompts fictícios)
src/model/preprocessamento.ts  normalização, tokenização, vocabulário e vetorização
src/model/dados.ts             carga dos dados e divisão treino/avaliação por grupo
src/model/classificador.ts     modelo TensorFlow.js: treino, previsão e avaliação
src/App.tsx                    interface (React)
scripts/avaliar.ts             avaliação no terminal
tests/modelo.test.ts           testes
```

## Texto → números → previsão

1. **Texto → palavras.** O prompt vai para minúsculas e perde acentos e pontuação. Depois é quebrado em palavras, e as de uma letra só (“o”, “a”, “e”) são descartadas. Assim, “Investigação: POR QUE o e-mail falhou?” vira `investigacao por que mail falhou`.
2. **Palavras → números.** O vocabulário é a lista de todas as palavras que aparecem nos exemplos de **treino**. Cada prompt vira um vetor com uma posição por palavra do vocabulário, com 1 se a palavra aparece e 0 se não (“saco de palavras”). Palavras fora do vocabulário são ignoradas.
3. **Números → previsão.** Uma única camada densa com 4 saídas e ativação **softmax** (uma regressão logística multinomial). Cada palavra tem um peso para cada categoria. O modelo soma os pesos das palavras presentes, acrescenta um viés por categoria e o softmax transforma as quatro somas em pontuações que somam 100%. A categoria sugerida é a de maior pontuação.
4. **Aprendizado.** Os pesos começam em zero. Durante 150 épocas, o otimizador Adam (taxa 0,05) ajusta os pesos para reduzir a entropia cruzada entre a pontuação prevista e a categoria correta de cada exemplo de treino. Uma regularização L2 leve (0,001) impede que um peso cresça demais por causa de um único exemplo. Palavras que aparecem muito em prompts de Testes, como “teste” ou “testes”, ganham peso positivo em Testes. Palavras de pergunta como “por que” e “causa” ganham peso em Investigação.

O mesmo pré-processamento (`src/model/preprocessamento.ts`) é usado no treino, na avaliação e na previsão. Como o modelo tem uma camada só, dá para ler o que ele aprendeu: em “Por que esta sugestão?”, a página mostra o peso de cada palavra reconhecida para a categoria sugerida.

## Dados e avaliação

- `src/data/prompts.json` (versão 1.0.0) tem **184 prompts inventados**: 48 de Planejamento, 46 de Desenvolvimento, 45 de Testes e 45 de Investigação. Não há nomes de empresas, clientes, repositórios, chamados ou prompts reais.
- Os mesmos assuntos (venda, estoque, login, frete, cupom…) aparecem em categorias diferentes, para o modelo precisar aprender a intenção e não o assunto. Há casos propositalmente difíceis, como “O teste falhou, descubra a causa.” (Investigação) e “Implemente um teste de regressão…” (Testes).
- Cada exemplo pertence a um **grupo**, e paráfrases quase idênticas ficam no mesmo grupo. A divisão separa **25% dos grupos de cada categoria** para avaliação, com uma semente fixa. Assim uma paráfrase nunca fica no treino enquanto a outra está na avaliação, o que deixaria o resultado artificialmente otimista.
- A divisão acontece **antes** de montar o vocabulário. Palavras que só existem nos exemplos de avaliação são desconhecidas para o modelo, como seriam num prompt novo.

### Resultado medido (dados v1.0.0)

Saída de `npm run avaliar`, idêntica à mostrada na página. O treino é determinístico (pesos iniciais zero, lote completo, backend de CPU), então o resultado se repete:

- Treino: 139 exemplos, vocabulário de 507 palavras. A perda caiu de 1,3863 para 0,1950 em 150 épocas.
- **Avaliação: 33 de 45 exemplos reservados corretos (73,3%).**

| Real \ Prevista | Planejamento | Desenvolvimento | Testes | Investigação |
|---|---|---|---|---|
| Planejamento | **6** | 0 | 2 | 4 |
| Desenvolvimento | 0 | **7** | 2 | 3 |
| Testes | 0 | 0 | **10** | 0 |
| Investigação | 0 | 1 | 0 | **10** |

Leitura: Testes e Investigação são bem reconhecidas. Planejamento e Desenvolvimento são as mais confundidas. Com só 45 exemplos de avaliação, cada acerto vale 2,2 pontos percentuais, então diferenças pequenas entre versões não são conclusivas. Os hiperparâmetros foram escolhidos antes desta medição e **não** foram ajustados olhando o conjunto de avaliação.

Os quatro exemplos do enunciado (os da tabela do início) estão no conjunto de **treino**. Acertá-los na demonstração não prova generalização: a métrica que vale é a de avaliação.

## Feedback e retreino

Depois de uma sugestão, você pode **confirmar** ou **corrigir** a categoria. O feedback fica só na memória da aba e se perde ao recarregar a página. O botão **“Retreinar com minhas correções”** treina um modelo novo do zero com os 139 exemplos de treino mais o seu feedback. O vocabulário é remontado e pode ganhar palavras novas. Enquanto isso, o modelo antigo continua respondendo. Só quando o treino termina a página troca o modelo, mostra “Modelo atualizado para vN” e recalcula a avaliação e a matriz de confusão, com o placar anterior ao lado para comparação.

Os exemplos de avaliação nunca entram no treino. Se você der feedback num texto idêntico a um deles, a página avisa que o acerto nesse exemplo deixa de ser uma medida justa.

## Como interpretar um erro do modelo

Quando a sugestão estiver errada, abra **“Por que esta sugestão?”**:

- **Palavras ignoradas.** Se as palavras que carregam a intenção (por exemplo, “profiling” ou “lento”) estão fora do vocabulário, o modelo decidiu com o resto da frase. Isso é falta de exemplos, não um defeito do cálculo.
- **Palavras com peso enganoso.** O modelo só enxerga palavras soltas, sem ordem. “Escreva” aparece muito em “escreva um teste”, então “Escreva as histórias de usuário…” tende a ir para Testes. “Que …?” lembra as perguntas de Investigação, então “Que endpoints a API precisa expor?” pode ir para lá. Esses dois casos aparecem de fato entre os erros da avaliação.
- **Intenção ambígua.** Alguns prompts misturam intenções (“corrija o bug que causa X” é Investigação ou Desenvolvimento?). Às vezes o rótulo também pode ser discutido.

O que fazer: corrigir a sugestão e retreinar ajuda com aquele padrão de frase. Para uma melhora real, é preciso adicionar exemplos variados ao conjunto de dados, gerar uma nova versão e medir de novo no conjunto reservado.

## Por que a pontuação softmax não é garantia de acerto

O softmax só **normaliza** as quatro somas para que fiquem entre 0 e 1 e somem 1. Ele mostra qual categoria o modelo prefere **entre as quatro**, mas não a probabilidade de a sugestão estar certa:

- O modelo é obrigado a escolher uma das quatro, mesmo para textos que não são nenhuma delas.
- Uma ou duas palavras com peso alto podem levar a pontuação para mais de 90% com base num indício superficial.
- Nos dados v1.0.0, o modelo errou exemplos de avaliação dando à categoria errada 74% a 76% de pontuação. Foi o caso de “Escreva a função que calcula o frete por região.” (Desenvolvimento), sugerida como Investigação com 76,4%. Nessa medição, os 8 exemplos de avaliação com pontuação acima de 90% foram todos acertados. Ainda assim, 8 exemplos são poucos para concluir que uma pontuação alta garante acerto.
- A pontuação não sabe nada sobre palavras desconhecidas. Por isso a página se recusa a classificar quando nenhuma palavra é reconhecida.

Para saber se o modelo acerta, use a avaliação em exemplos reservados, não a pontuação de uma previsão isolada.

## Roteiro de demonstração (3 minutos)

1. **(0:00–0:30) Contexto.** Abra a página e mostre o status “Modelo v1 pronto”: o treino acabou de acontecer no navegador. Diga que há 4 categorias, 184 prompts fictícios e nenhum envio pela rede.
2. **(0:30–1:15) Classificação.** Clique nos quatro primeiros exemplos (mesmo assunto, “cancelar venda”, com intenções diferentes) e mostre que a categoria muda com a intenção. Clique em “O teste de login falhou, descubra a causa.” (Investigação, apesar da palavra “teste”) e em “Implemente um teste de regressão…” (Testes, apesar de “implemente”). Abra “Por que esta sugestão?” e mostre os pesos das palavras.
3. **(1:15–1:40) Limites.** Clique em Classificar com o campo vazio e depois com “xablau qwerty”: a página explica em vez de inventar uma categoria. Lembre que a pontuação softmax não é probabilidade de acerto.
4. **(1:40–2:15) Avaliação.** Mostre a seção 3: 33 de 45 corretos e a matriz de confusão. Explique a divisão por grupos de paráfrases e que Planejamento ↔ Investigação/Testes é a confusão mais comum. Abra “Ver os 12 erros” e comente um caso (“Escreva as histórias de usuário…” → Testes).
5. **(2:15–3:00) Feedback e retreino.** Digite “Faça um profiling do serviço de faturamento, ele ficou lento”. O modelo v1 sugere Desenvolvimento, e as palavras “profiling”, “faturamento” e “lento” aparecem como ignoradas. Corrija para Investigação e clique em “Retreinar com minhas correções”. Quando aparecer “Modelo atualizado para v2”, classifique de novo: agora a sugestão é Investigação, e as palavras novas entram no vocabulário. Mostre que a avaliação foi recalculada (no teste feito, continuou em 33 de 45) e explique que corrigir um exemplo muda o modelo, mas não garante melhora geral.

## Fora do escopo

Integrações com Jira, Azure, Copilot, VS Code ou outras ferramentas ficam para uma etapa futura. Persistir o feedback e usar modelos mais ricos (bigramas, embeddings) também.
