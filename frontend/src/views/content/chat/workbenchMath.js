import MarkdownIt from 'markdown-it'
import mathjax3 from 'markdown-it-mathjax3'

const md = new MarkdownIt({ html: false, breaks: true }).use(mathjax3).disable('image')
const asText = value => typeof value === 'string' ? value : ''
const delimiters = { '\\(': '\\)', '\\[': '\\]', '$': '$', '$$': '$$' }
const renderInline = md.renderer.rules.math_inline
const renderDisplay = md.renderer.rules.math_block
const escape = md.utils.escapeHtml

function openerAt(text, pos) {
  const pair = text.slice(pos, pos + 2)
  if (pair === '\\(' || pair === '\\[') return pair
  if (text[pos] !== '$' || text[pos - 1] === '$') return ''
  if (pair === '$$') return text[pos + 2] === '$' ? '' : pair
  return /\s/.test(text[pos + 1] ?? ' ') ? '' : '$'
}

function readMath(text, pos, limit = text.length) {
  const opener = openerAt(text, pos)
  if (!opener) return null

  const closer = delimiters[opener]
  const start = pos + opener.length
  for (let i = start; i + closer.length <= limit; i++) {
    if (text.startsWith(closer, i)) {
      const adjacentDollar = text[i - 1] === '$' || text[i + closer.length] === '$'
      if (closer === '$' && (adjacentDollar || /\s/.test(text[i - 1]) || /\d/.test(text[i + 1] ?? ''))) return null
      if (closer === '$$' && adjacentDollar) continue
      const content = text.slice(start, i).trim()
      if (!content) return null
      return {
        content, end: i + closer.length, display: opener === '\\[' || opener === '$$',
        markup: text.slice(pos, i + closer.length),
      }
    }
    if (text[i] === '\\') {
      if (opener[0] === '\\' && text.startsWith(opener, i)) return null
      i++ // An escaped delimiter is literal.
    }
  }
  return null
}

function renderMath({ content, display, markup }) {
  // Keep externally sourced math to notation, not links, imported assets, or styling.
  const activeCommand = /\\(?:href|url|style|class|cssId|html[a-z]*|includegraphics|require|def|gdef|edef|xdef|newcommand|renewcommand|csname|unicode)\b/i
  if (content.length > 2048 || activeCommand.test(content)) return escape(markup)
  try {
    const render = display ? renderDisplay : renderInline
    const html = render([{ content }], 0)
    if (/<(?:a|image|foreignObject|merror|script)\b|<g\b[^>]*data-mml-node="merror"|(?:^|\s)(?:on[a-z]+|(?:xlink:)?href)\s*=\s*["']?(?!["'#])[^"'#\s>]/i.test(html)) {
      return escape(markup)
    }
    return html
  } catch {
    return escape(markup)
  }
}

function pushMath(state, formula) {
  const token = state.push('workbench_math', '', 0)
  token.meta = formula
  return token
}

md.renderer.rules.workbench_math = (tokens, index) => renderMath(tokens[index].meta)
md.inline.ruler.disable('math_inline')
md.inline.ruler.before('escape', 'workbench_math', (state, silent) => {
  const formula = readMath(state.src, state.pos, state.posMax)
  if (formula) {
    if (!silent) pushMath(state, formula)
    state.pos = formula.end
    return true
  }

  const opener = openerAt(state.src, state.pos)
  if (!opener) return false
  if (!silent) state.pending += opener
  state.pos += opener.length
  return true
})

// A display formula may span blank lines; only claim the block if it has a closer.
md.block.ruler.at('math_block', (state, start, end, silent) => {
  const pos = state.bMarks[start] + state.tShift[start]
  const opener = openerAt(state.src, pos)
  if (opener !== '\\[' && opener !== '$$') return false

  let text = ''
  for (let line = start; line < end; line++) {
    if (state.tShift[line] < state.blkIndent && !state.isEmpty(line)) return false
    const lineText = state.getLines(line, line + 1, state.blkIndent, false)
    if (/^\s*(?:\x60{3,}|~{3,})/.test(lineText)) return false
    text += line === start ? lineText.trimStart() : '\n' + lineText
    if (text.length > 2052) return false
    if (!lineText.includes(delimiters[opener], line === start ? opener.length : 0)) continue
    const formula = readMath(text, 0)
    if (!formula) continue
    if (text.slice(formula.end).trim()) return false
    if (silent) return true
    const token = pushMath(state, formula)
    token.block = true
    token.map = [start, line + 1]
    state.line = line + 1
    return true
  }
  return false
}, { alt: ['paragraph', 'reference', 'blockquote', 'list'] })

// Some older answers have TeX in ordinary parentheses. Only recover clear
// notation from text tokens, leaving prose, code and already-delimited math alone.
const bareParentheses = /\(([^()\n]+)\)|（([^（）\n]+)）/g
md.core.ruler.after('text_join', 'bare_workbench_math', state => {
  for (const block of state.tokens) {
    if (block.type !== 'inline') continue
    block.children = block.children.flatMap(token => {
      if (token.type !== 'text') return [token]
      const result = []
      let from = 0
      for (const match of token.content.matchAll(bareParentheses)) {
        const content = match[1] ?? match[2]
        if (!/^[\x20-\x7e]+$/.test(content) ||
            !/\\[a-z]+/.test(content) ||
            !/(?:[_^]\s*\{|\\(?:frac|sqrt|sum|int)\b)/.test(content)) continue

        const formula = new state.Token('workbench_math', '', 0)
        formula.meta = { content: '(' + content + ')', display: false, markup: match[0] }
        result.push({ ...token, content: token.content.slice(from, match.index) }, formula)
        from = match.index + match[0].length
      }
      return from ? [...result, { ...token, content: token.content.slice(from) }] : [token]
    })
  }
})

export const renderMarkdown = value => md.render(asText(value))

function renderExcerptText(value) {
  const text = asText(value)
  const endsWithEllipsis = /(?:…|\.{3})\s*$/.test(text)
  let html = ''
  let from = 0
  let clippedStart = -1
  for (let i = 0; i < text.length; i++) {
    const formula = readMath(text, i)
    if (formula) {
      html += escape(text.slice(from, i)) + renderMath(formula)
      from = formula.end
      clippedStart = -1
      i = from - 1
      continue
    }

    if (endsWithEllipsis) {
      const opener = openerAt(text, i)
      if (opener && !text.includes(delimiters[opener], i + opener.length)) {
        const tail = text.slice(i + opener.length)
        // A single dollar can also be currency; require recognizably mathematical syntax.
        if (opener !== '$' || /\\[a-z]+|[_^]\s*[{a-z0-9]/i.test(tail)) clippedStart = i
      }
    }
    if (text[i] === '\\') i++
  }

  if (clippedStart >= 0) {
    return html + escape(text.slice(from, clippedStart).trimEnd()) +
      '<span class="formula-truncated">此处公式在摘录中被截断，请查阅原文。</span>'
  }
  return html + escape(text.slice(from))
}


// Rebuild only table structure. OCR attributes and cell text are never inserted as raw HTML.
const sourceTags = /<!--[\s\S]*?-->|<(\/?)([a-z][\w:-]*)(?=[\s/>])((?:"[^"]*"|'[^']*'|[^'"<>])*)>/gi
const tableNotice = '<span class="table-truncated">部分内容已截断，请查阅原文。</span>'

function cellSpans(attributes) {
  let spans = ''
  const seen = new Set()
  const pairs = /([^\s=/>]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>]+)))?/g
  for (const [, key, double, single, bare] of attributes.matchAll(pairs)) {
    const name = key.toLowerCase()
    const value = double ?? single ?? bare
    if ((name === 'rowspan' || name === 'colspan') && !seen.has(name) &&
        /^[1-9]\d?$/.test(value ?? '')) {
      spans += ' ' + name + '="' + value + '"'
      seen.add(name)
    }
  }
  return spans
}

function renderTableCell(text) {
  let html = ''
  let from = 0
  const renderText = part => renderExcerptText(part.replace(/&(?:#x[0-9a-f]+|#\d+|[a-z][a-z0-9]+);/gi,
    entity => md.utils.unescapeAll(entity)))
  for (const tag of text.matchAll(sourceTags)) {
    if (tag[1] === '' && tag[2]?.toLowerCase() === 'br') {
      html += renderText(text.slice(from, tag.index)) + '<br>'
      from = tag.index + tag[0].length
    }
  }
  return html + renderText(text.slice(from))
}

export function renderMathExcerpt(value) {
  const text = asText(value)
  let html = ''
  let from = 0
  let table = null
  let row = null
  let cell = null

  const flushTable = () => table.rows.length
    ? '<div class="source-table"><table><tbody>' + table.rows.join('') + '</tbody></table></div>'
    : ''

  for (const tag of text.matchAll(sourceTags)) {
    const [, closing, name, attributes] = tag
    const key = name?.toLowerCase()
    const end = tag.index + tag[0].length

    if (!table) {
      if (key === 'table' && !closing) {
        html += renderExcerptText(text.slice(from, tag.index))
        table = { rows: [], incomplete: false }
      }
      continue
    }
    if (key === 'table') {
      if (!closing) return html + flushTable() + tableNotice
      html += flushTable() + (row || table.incomplete ? tableNotice : '')
      from = end
      table = row = cell = null
    } else if (key === 'tr') {
      if (closing) {
        if (row?.length && !cell) table.rows.push('<tr>' + row.join('') + '</tr>')
        else table.incomplete = true
        row = cell = null
      } else {
        if (row) table.incomplete = true
        row = []
        cell = null
      }
    } else if ((key === 'td' || key === 'th') && row) {
      if (closing && cell?.key === key) {
        row.push('<' + key + cell.spans + '>' + renderTableCell(text.slice(cell.start, tag.index)) + '</' + key + '>')
        cell = null
      } else if (!closing && !cell) {
        cell = { key, spans: cellSpans(attributes), start: end }
      } else {
        // A malformed cell makes the whole row unreliable.
        table.incomplete = true
        row = cell = null
      }
    }
  }

  return table ? html + flushTable() + tableNotice : html + renderExcerptText(text.slice(from))
}
