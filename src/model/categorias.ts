export const CATEGORIAS = ['planejamento', 'desenvolvimento', 'testes', 'investigacao'] as const

export type Categoria = (typeof CATEGORIAS)[number]

export const ROTULOS: Record<Categoria, string> = {
  planejamento: 'Planejamento',
  desenvolvimento: 'Desenvolvimento',
  testes: 'Testes',
  investigacao: 'Investigação',
}

export const DESCRICOES: Record<Categoria, string> = {
  planejamento: 'Definir regras, levantar requisitos ou decidir como implementar algo.',
  desenvolvimento: 'Criar ou alterar código para implementar uma funcionalidade.',
  testes: 'Planejar cenários de teste, escrever testes ou validar um comportamento.',
  investigacao: 'Descobrir a causa de um erro ou explicar um comportamento inesperado.',
}

export function ehCategoria(valor: string): valor is Categoria {
  return (CATEGORIAS as readonly string[]).includes(valor)
}
