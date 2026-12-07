<template>
  <div class="workbench" :class="{ 'with-evidence': evidenceOpen, 'with-history': historyOpen }">
    <aside v-if="historyOpen" class="history" aria-label="会话历史" id="workbench-history">
      <div class="brand">
        <img src="@/assets/images/hailuo2.png" alt="">
        <div><strong>水利规范助手</strong><span>Magic Conch</span></div>
      </div>
      <button type="button" class="primary new-chat" @click="newConversation">
        <el-icon><Plus /></el-icon> 新建对话
      </button>
      <p class="history-heading">最近会话</p>
      <p v-if="historyError" class="small"><button class="text-button" @click="fetchSessionList">历史加载失败，重试</button></p>
      <p v-else-if="!historyList.length" class="small">暂无历史会话</p>
      <ul class="history-list">
        <li v-for="item in historyList" :key="item.id" :class="{ active: sameId(active.id, item.id) }">
          <button type="button" class="conversation" :title="item.title" @click="selectConversation(item)">{{ item.title }}</button>
          <button type="button" class="icon-button delete-button" :aria-label="'删除会话：' + item.title" @click="deleteConversation(item)">
            <el-icon><Delete /></el-icon>
          </button>
        </li>
      </ul>
      <RouterLink class="account-link" to="/login">返回登录页</RouterLink>
    </aside>

    <main class="dialogue">
      <header class="topbar">
        <button type="button" class="icon-button" aria-controls="workbench-history" :aria-expanded="historyOpen"
                :aria-label="historyOpen ? '收起会话' : '展开会话'" @click="historyOpen = !historyOpen">
          <el-icon><Menu /></el-icon>
        </button>
        <h1>{{ active.title || '规范问答工作台' }}</h1>
        <button type="button" class="outline" aria-controls="workbench-evidence" :aria-expanded="evidenceOpen"
                @click="evidenceOpen = !evidenceOpen">{{ evidenceOpen ? '收起资料' : '查看资料' }}</button>
      </header>

      <section class="transcript" ref="transcript" aria-label="对话消息" aria-live="polite">
        <div v-if="active.loadingHistory" class="empty">正在读取会话…</div>
        <div v-else-if="active.historyError" class="empty">
          <p>暂时无法读取这段会话。</p>
          <button type="button" class="outline" @click="loadHistory(active)">重新加载</button>
        </div>
        <div v-else-if="!active.messages.length" class="empty">
          <img class="welcome-icon" src="@/assets/images/hailuo2.png" alt="">
          <h2>今天想查哪条水利规范？</h2>
          <p>可以就条款、图表或不同标准的要求发问。</p>
          <div class="examples">
            <button v-for="example in examples" :key="example.label" type="button" class="example"
                    @click="fillExample(example.question)">
              <strong>{{ example.label }}</strong>
              <span>{{ example.teaser }}</span>
            </button>
          </div>
        </div>
        <template v-else>
          <article v-for="message in active.messages" :key="message.id" :class="['message', message.role]">
            <p v-if="message.role === 'user'" class="question">{{ message.content }}</p>
            <template v-else>
              <div class="assistant-label"><img src="@/assets/images/hailuo2.png" alt="">规范助手</div>
              <p v-if="message.status === 'pending'" class="muted" role="status">正在等待回答…</p>
              <div v-else-if="message.status === 'error'" class="reply-error">
                <span>{{ message.error }}</span>
                <button type="button" class="outline" :disabled="pending" @click="send(message.prompt, message.id)">重试</button>
              </div>
              <template v-else>
                <div class="markdown" v-html="renderMarkdown(message.content)"></div>
                <button v-if="message.sources?.length" type="button" class="outline source-button" @click="showSources(message)">
                  查看资料 · {{ message.sources.length }}
                </button>
              </template>
            </template>
          </article>
        </template>
      </section>

      <footer class="compose">
        <form class="compose-form" @submit.prevent="send(draft)">
          <textarea v-model="draft" ref="questionInput" rows="2" aria-label="输入规范问题"
                    placeholder="输入条款或图表问题…（Shift + Enter 换行）" @keydown.enter="handleEnter"></textarea>
          <button type="submit" class="primary send" :disabled="!draft.trim() || pending || active.loadingHistory || active.historyError || active.deleting">
            <el-icon><Promotion /></el-icon>发送
          </button>
        </form>
        <p>工程应用请以适用标准原文为准。</p>
      </footer>
    </main>

    <aside v-if="evidenceOpen" class="evidence" id="workbench-evidence" aria-label="检索到的资料">
      <header class="evidence-header">
        <h2>检索到的资料</h2>
        <button type="button" class="icon-button" aria-label="收起资料" @click="evidenceOpen = false">
          <el-icon><Close /></el-icon>
        </button>
      </header>
      <div class="evidence-body">
        <p class="panel-note">以下是本次问答检索到的资料，不代表逐句核验。请结合标准原文阅读。</p>
        <p v-if="!visibleSources.length" class="panel-empty">当前回答没有可展示的资料。</p>
        <ol v-else class="evidence-list">
          <li v-for="(source, index) in visibleSources" :key="source.id" class="source">
            <h3>{{ source.assetRef ? source.excerpt || '检索图表' : source.standardCode || '检索片段 ' + (index + 1) }}</h3>
            <p v-if="source.clause || source.pdfPage || (source.assetRef && source.standardCode)" class="source-meta">
              <span v-if="source.assetRef && source.standardCode">{{ source.standardCode }}</span>
              <span v-if="source.clause">条款 {{ source.clause }}</span>
              <span v-if="source.pdfPage">PDF 第 {{ source.pdfPage }} 页</span>
            </p>
            <p v-if="source.excerpt && !source.assetRef" class="excerpt">{{ source.excerpt }}</p>
            <el-image v-if="source.assetRef" class="source-image" :src="visualUrl(source.assetRef)" :preview-src-list="[visualUrl(source.assetRef)]"
                      alt="检索到的规范原图，点击放大" fit="contain" preview-teleported>
              <template #error><span class="image-unavailable">原图暂不可用，请核对原 PDF。</span></template>
            </el-image>
            <a v-if="source.assetRef" class="open-image" :href="visualUrl(source.assetRef)" target="_blank" rel="noopener">在新标签打开原图</a>
          </li>
        </ol>
      </div>
    </aside>
  </div>
</template>

<script setup>
import { computed, nextTick, onMounted, reactive, ref, shallowRef } from 'vue'
import { RouterLink } from 'vue-router'
import { Close, Delete, Menu, Plus, Promotion } from '@element-plus/icons-vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import MarkdownIt from 'markdown-it'
import mathjax3 from 'markdown-it-mathjax3'
import { get } from '@/utils/request'
import { API, BASE_URL } from '@/api/config'
import { useUserStore } from '@/store/user'
import { applyReply, createSessionListGate, normalizeSources, startReply } from './workbench.js'

const examples = [
  { label: '查条款', teaser: '组合焊接工艺评定后的限制', question: '同一条焊缝用两种或两种以上焊接方法完成并通过组合焊接工艺评定后，生产中能否只采用其中一种或几种方法？需要满足什么限制？' },
  { label: '读图表', teaser: '图 B.4.1 的测线和测点', question: '根据图B.4.1及B.4.1～B.4.2，测线I至V分别对应哪种测点法，各测点位于相对水深的什么位置？' },
  { label: '对比两份标准', teaser: '涂装开工条件和时间间隔', question: 'SL 105-2007与SL/T 432-2024对涂装开工环境和表面预处理至涂装的最长间隔有何共同点与差异？' },
]
const md = new MarkdownIt({ html: false, breaks: true }).use(mathjax3).disable('image')
const renderMarkdown = value => md.render(typeof value === 'string' ? value : '')
const user = useUserStore()
const historyList = ref([])
const historyError = ref(false)
const draft = ref('')
const transcript = ref(null)
const questionInput = ref(null)
const historyOpen = ref(window.matchMedia('(min-width: 760px)').matches)
const evidenceOpen = ref(window.matchMedia('(min-width: 1100px)').matches)
const selectedSourceMessage = ref(null)
const conversations = new Map()
const sessionListGate = createSessionListGate()
const makeConversation = item => reactive({
  id: item?.id ?? null, title: item?.title || '', messages: [],
  loaded: !item, loadingHistory: false, historyError: false, deleting: false,
})
const active = shallowRef(makeConversation())
const sameId = (a, b) => a != null && b != null && String(a) === String(b)
const pending = computed(() => active.value.messages.some(message => message.status === 'pending'))
const visibleSources = computed(() => {
  const messages = active.value.messages
  return (messages.find(message => message.id === selectedSourceMessage.value) ?? messages.at(-1))?.sources ?? []
})
const succeeded = result => [100, 200].includes(Number(result?.code))
const visualUrl = ref => BASE_URL + '/chat/visual?assetRef=' + encodeURIComponent(ref)

function scrollBottom() {
  nextTick(() => {
    if (transcript.value) transcript.value.scrollTop = transcript.value.scrollHeight
  })
}

async function fetchSessionList() {
  if (!user.userId) return
  const requestVersion = sessionListGate.start()
  try {
    const result = await get('/chat/sessions', { userId: user.userId })
    if (!sessionListGate.isCurrent(requestVersion)) return
    if (!succeeded(result) || !Array.isArray(result.data)) throw new Error('Invalid session list')
    historyList.value = result.data
    for (const item of result.data) {
      const cached = conversations.get(String(item.id))
      if (cached && item.title) cached.title = item.title
    }
    historyError.value = false
  } catch {
    if (sessionListGate.isCurrent(requestVersion)) historyError.value = true
  }
}

async function loadHistory(conversation) {
  if (conversation.loaded || conversation.loadingHistory) return
  conversation.loadingHistory = true
  conversation.historyError = false
  try {
    const result = await get('/chat/history', { sessionId: conversation.id })
    if (!succeeded(result) || !Array.isArray(result.data)) throw new Error('Invalid history')
    conversation.messages = result.data.map((message, index) => ({
      id: 'stored-' + (message.id ?? index),
      role: message.role,
      content: message.content,
      sources: normalizeSources(message.sources),
    }))
    conversation.loaded = true
  } catch {
    conversation.historyError = true
  } finally {
    conversation.loadingHistory = false
    if (active.value === conversation) scrollBottom()
  }
}

function selectConversation(item) {
  const key = String(item.id)
  if (!conversations.has(key)) conversations.set(key, makeConversation(item))
  active.value = conversations.get(key)
  draft.value = ''
  selectedSourceMessage.value = null
  if (!window.matchMedia('(min-width: 760px)').matches) historyOpen.value = false
  loadHistory(active.value)
  scrollBottom()
}

function newConversation() {
  active.value = makeConversation()
  selectedSourceMessage.value = null
  draft.value = ''
  if (!window.matchMedia('(min-width: 760px)').matches) historyOpen.value = false
  nextTick(() => questionInput.value?.focus())
}

function fillExample(question) {
  draft.value = question
  nextTick(() => questionInput.value?.focus())
}

function showSources(message) {
  selectedSourceMessage.value = message.id
  evidenceOpen.value = true
}

function handleEnter(event) {
  if (event.isComposing || event.shiftKey) return
  event.preventDefault()
  send(draft.value)
}

async function send(value, retryId = null) {
  const prompt = value.trim()
  const conversation = active.value
  if (!prompt || !conversation.loaded || conversation.deleting) return
  if (!user.userId) {
    ElMessage.warning('请先登录，再发送问题。')
    return
  }
  const reply = startReply(conversation, prompt, retryId)
  if (!reply) return
  if (retryId == null) draft.value = ''
  selectedSourceMessage.value = reply.id
  const payload = { prompt, userId: user.userId }
  if (conversation.id != null) payload.sessionId = conversation.id
  scrollBottom()

  try {
    const response = await get(API.GENERATE, payload)
    if (applyReply(conversation, reply.id, response) && conversation.id != null) {
      conversation.title ||= prompt
      conversations.set(String(conversation.id), conversation)
      fetchSessionList()
    }
  } catch (error) {
    const timeout = ['ECONNABORTED', 'ETIMEDOUT'].includes(error?.code)
    applyReply(conversation, reply.id, {
      code: 999,
      msg: timeout ? '等待回答超时，请稍后重试。' : '暂时无法连接服务，请确认后端和 Agent 正在运行。',
    })
  } finally {
    if (active.value === conversation) scrollBottom()
  }
}

async function deleteConversation(item) {
  try {
    await ElMessageBox.confirm('确定删除这段对话吗？', '删除对话', { type: 'warning' })
  } catch {
    return
  }
  const key = String(item.id)
  if (!conversations.has(key)) conversations.set(key, makeConversation(item))
  const conversation = conversations.get(key)
  if (conversation.deleting) return
  if (conversation.messages.some(message => message.status === 'pending')) {
    ElMessage.warning('请等待该会话的回答结束，再删除。')
    return
  }
  conversation.deleting = true
  try {
    const result = await get('/chat/deleteSession', { sessionId: item.id })
    if (!succeeded(result)) throw new Error('Delete failed')
    sessionListGate.invalidate()
    conversations.delete(key)
    historyList.value = historyList.value.filter(entry => !sameId(entry.id, item.id))
    if (sameId(active.value.id, item.id)) newConversation()
    fetchSessionList()
  } catch {
    ElMessage.error('删除失败，请稍后重试。')
  } finally {
    conversation.deleting = false
  }
}

onMounted(fetchSessionList)
</script>

<style scoped src="./workbench.css"></style>
