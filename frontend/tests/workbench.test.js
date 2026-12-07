import assert from 'node:assert/strict'
import { test } from 'node:test'
import * as workbench from '../src/views/content/chat/workbench.js'
const { applyReply, normalizeSources, startReply } = workbench

test('a late reply settles only the originating conversation and message', () => {
  const first = { id: null, messages: [] }
  const second = { id: 27, messages: [] }
  const reply = startReply(first, '原问题')
  const other = startReply(second, '另一个问题')
  assert.equal(applyReply(first, reply.id, { code: 100, data: { answer: '**答复**', sessionId: 26 } }), true)
  assert.equal(first.id, 26)
  assert.equal(first.messages[1].content, '**答复**')
  assert.equal(second.messages[1].id, other.id)
  assert.equal(second.messages[1].status, 'pending')
})

test('failure is not a successful assistant message and retry does not duplicate user text', () => {
  const conversation = { id: null, messages: [] }
  const reply = startReply(conversation, '原问题')
  assert.equal(applyReply(conversation, reply.id, { code: 999, msg: '服务暂不可用' }), false)
  assert.equal(conversation.messages[1].status, 'error')
  assert.equal(conversation.messages[1].content, '')
  const retry = startReply(conversation, '原问题', reply.id)
  assert.equal(conversation.messages.length, 2)
  assert.notEqual(retry.id, reply.id)
  assert.equal(applyReply(conversation, reply.id, { code: 100, data: '迟到的回答' }), false)
  assert.equal(applyReply(conversation, retry.id, { code: 100, data: '旧格式回答' }), true)
})

test('legacy messages have no sources and a supplied URL is never accepted as an image ref', () => {
  assert.deepEqual(normalizeSources(undefined), [])
  const sources = normalizeSources([{ id: '1', excerpt: '实际片段', assetRef: 'http://example.org/image.png' }])
  assert.equal(sources[0].excerpt, '实际片段')
  assert.equal(sources[0].assetRef, '')
})

test('retrying a failed earlier turn keeps the same turn order as persisted history', () => {
  const conversation = { id: 26, messages: [] }
  const failed = startReply(conversation, '第一个问题')
  applyReply(conversation, failed.id, { code: 999 })
  const next = startReply(conversation, '第二个问题')
  applyReply(conversation, next.id, { code: 100, data: '第二个回答' })
  const retry = startReply(conversation, '第一个问题', failed.id)
  applyReply(conversation, retry.id, { code: 100, data: '补回的回答' })
  assert.deepEqual(conversation.messages.map(message => message.content), ['第二个问题', '第二个回答', '第一个问题', '补回的回答'])
})

test('the session list accepts only the latest refresh and invalidates reads on deletion', () => {
  const gate = workbench.createSessionListGate()
  const slow = gate.start()
  const fast = gate.start()
  assert.equal(gate.isCurrent(fast), true)
  assert.equal(gate.isCurrent(slow), false)
  gate.invalidate()
  assert.equal(gate.isCurrent(fast), false)
})
