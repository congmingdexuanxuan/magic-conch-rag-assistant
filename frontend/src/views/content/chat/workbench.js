const imageRef = 'slt548-2025-siliconflow-v1::page-0058-visual-01'
let messageSequence = 0

export function createSessionListGate() {
  let version = 0
  return {
    start: () => ++version,
    isCurrent: requested => requested === version,
    invalidate: () => { version += 1 },
  }
}

export function normalizeSources(value) {
  if (!Array.isArray(value)) return []
  return value.filter(source => source && typeof source.id === 'string').slice(0, 3).map(source => ({
    id: source.id,
    standardCode: typeof source.standardCode === 'string' ? source.standardCode : '',
    clause: typeof source.clause === 'string' ? source.clause : '',
    pdfPage: typeof source.pdfPage === 'string' ? source.pdfPage : '',
    excerpt: typeof source.excerpt === 'string' ? source.excerpt : '',
    assetRef: source.assetRef === imageRef ? imageRef : '',
  }))
}

export function startReply(conversation, prompt, retryId = null) {
  if (conversation.messages.some(message => message.status === 'pending')) return null

  const reply = { id: `reply-${++messageSequence}`, role: 'assistant', status: 'pending', content: '', prompt }
  if (retryId !== null) {
    const index = conversation.messages.findIndex(message => message.id === retryId && message.status === 'error')
    if (index < 1 || conversation.messages[index - 1].role !== 'user') return null
    const [question] = conversation.messages.splice(index - 1, 2)
    conversation.messages.push(question, reply)
  } else {
    conversation.messages.push({ id: `ask-${messageSequence}`, role: 'user', content: prompt }, reply)
  }
  return reply
}

export function applyReply(conversation, replyId, response) {
  const reply = conversation.messages.find(message => message.id === replyId && message.status === 'pending')
  if (!reply) return false

  const data = response?.data
  const answer = typeof data === 'string' ? data : data?.answer
  if (![100, 200].includes(Number(response?.code)) || typeof answer !== 'string' || !answer.trim()) {
    reply.status = 'error'
    reply.error = response?.msg || '没有收到有效回答，请稍后重试。'
    return false
  }

  reply.status = 'complete'
  reply.content = answer
  reply.sources = normalizeSources(data?.sources)
  if (conversation.id == null && data?.sessionId != null) conversation.id = data.sessionId
  return true
}
