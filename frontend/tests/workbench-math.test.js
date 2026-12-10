import test from 'node:test'
import assert from 'node:assert/strict'
import { renderMarkdown, renderMathExcerpt } from '../src/views/content/chat/workbenchMath.js'

test('the answer renders TeX delimiters and the bare parenthesized formulas from the workbench', () => {
  const answer = String.raw`励磁功率 (P_{\mathrm{LC}}) 按 (P_{\mathrm{LC}} = I_{\mathrm{LC}}U_{\mathrm{LC}} / 1000) 计算。行内 \(\eta\) 和 $x^2$。`
  const html = renderMarkdown(answer)
  assert.equal((html.match(/<mjx-container\b/g) ?? []).length, 4)
  assert.match(html, /励磁功率/)
  assert.doesNotMatch(html, /\\mathrm/)
})

test('the answer preserves Markdown, code and ordinary parenthetical text', () => {
  const inline = '普通说明（PDF 第 25 页） **重点** ' + '`\\(x\\)`'
  const fence = '\n\n```tex\n\\[x\\]\n```'
  const html = renderMarkdown(inline + fence)
  assert.match(html, /普通说明（PDF 第 25 页）/)
  assert.match(html, /<strong>重点<\/strong>/)
  assert.ok(html.includes('<code>\\(x\\)</code>'))
  assert.ok(html.includes('\\[x\\]'))
  assert.doesNotMatch(html, /<mjx-container/)
})

test('standalone display formulas support both delimiter styles', () => {
  const html = renderMarkdown('\\[\n\\frac{a}{b}\n\\]\n\n$$\nx^2\n$$')
  assert.equal((html.match(/<mjx-container\b[^>]*\bdisplay="true"/g) ?? []).length, 2)
  assert.doesNotMatch(html, /\\frac/)
})

test('OCR excerpts render embedded display math without interpreting HTML or Markdown', () => {
  const excerpt = String.raw`按下式：\[P_{\mathrm{LC}} = \frac{IU}{1000}\quad(5.2.3)\] 式中 \(P_{\mathrm{LC}}\)；$$x^2$$ <b>原文</b> [标签](https://example.test)`
  const html = renderMathExcerpt(excerpt)
  assert.equal((html.match(/<mjx-container\b/g) ?? []).length, 3)
  assert.equal((html.match(/<mjx-container\b[^>]*\bdisplay="true"/g) ?? []).length, 2)
  assert.match(html, /&lt;b&gt;原文&lt;\/b&gt;/)
  assert.ok(html.includes('[标签](https://example.test)'))
  assert.doesNotMatch(html, /<a\b/)
})

test('a clipped OCR formula tail is replaced by a notice while keeping the complete formula and surrounding text', () => {
  const excerpt = String.raw`水泵效率 \[\eta=\frac{\rho g Q H}{1000 P}\] 水泵装置效率按下式计算： \[\eta_{i} = \frac{\rho g Q H_{z}}{1000 P_{\mathrm{d}}}\times 100\% \quad (…`
  const html = renderMathExcerpt(excerpt)
  assert.equal((html.match(/<mjx-container\b/g) ?? []).length, 1)
  assert.ok(html.includes('水泵装置效率按下式计算：'))
  assert.ok(html.includes('公式在摘录中被截断'))
  assert.ok(!html.includes(String.raw`\eta_{i}`))
})

test('the notice covers clipped inline and dollar-delimited formula tails', () => {
  for (const tail of ['\\(\\eta…', '$\\eta…', '$$x^2...']) {
    const html = renderMathExcerpt('说明：' + tail)
    assert.ok(html.includes('说明：'))
    assert.ok(html.includes('公式在摘录中被截断'))
    assert.ok(!html.includes(tail))
    assert.ok(!html.includes('<mjx-container'))
  }
})

test('unclipped snippets, literal delimiters and ordinary ellipses are not marked as clipped formulas', () => {
  for (const excerpt of ['普通资料…', '预算 $100…', '\\\\[写法示例…', '\\[\\frac{a}{b', '系数 \\(x^2\\)…']) {
    assert.ok(!renderMathExcerpt(excerpt).includes('公式在摘录中被截断'))
  }
})

test('a malformed or unclosed formula is not rendered by inventing a closing delimiter', () => {
  assert.doesNotMatch(renderMarkdown('$$\n\\frac{a}{…'), /<mjx-container/)
  assert.doesNotMatch(renderMathExcerpt(String.raw`\(\frac{a}{b\)`), /<mjx-container/)
})

test('TeX cannot turn an OCR excerpt into a clickable link', () => {
  const html = renderMathExcerpt(String.raw`公式 \(\href{https://example.test}{x}\) 和 \(y^2\)。`)
  assert.doesNotMatch(html, /<a\b/)
  assert.equal((html.match(/<mjx-container\b/g) ?? []).length, 1)
})

test('a displayed formula in a quote does not consume the Markdown quote markers', () => {
  const html = renderMarkdown('> $$\n> x^2\n> $$')
  assert.match(html, /<blockquote>/)
  assert.match(html, /<mjx-container\b/)
  assert.doesNotMatch(html, /<mo>&gt;<\/mo>/)
})

test('an unfinished display cannot use the closer inside a later code fence', () => {
  const html = renderMarkdown('\\[\n未结束的公式\n\n```tex\n\\]\n```')
  assert.match(html, /<code class="language-tex">\\\]/)
  assert.doesNotMatch(html, /<mjx-container/)
})

test('a currency amount does not eat the following emphasis or formula', () => {
  const html = renderMarkdown('**Price is $5** and math $x$ here.')
  assert.ok(html.includes('<strong>Price is $5</strong>'))
  assert.match(html, /<mi>x<\/mi>/)
})

test('a clipped OCR table keeps finished rows, merged cells, and formulas', () => {
  const excerpt = String.raw`表 E.0.2 <table><tr><th colspan="2">检测项目</th></tr><tr><td rowspan="3">数据</td><td>\(x^2\)<br>采集</td></tr><tr><td>未完整的句子…`
  const html = renderMathExcerpt(excerpt)
  assert.match(html, /<table\b/)
  assert.match(html, /<th colspan="2">检测项目<\/th>/)
  assert.match(html, /<td rowspan="3">数据<\/td>/)
  assert.match(html, /<mjx-container\b/)
  assert.match(html, /<br>采集/)
  assert.equal((html.match(/<tr>/g) ?? []).length, 2)
  assert.doesNotMatch(html, /未完整的句子/)
  assert.match(html, /部分内容已截断，请查阅原文/)
})

test('a complete table is rendered without enabling arbitrary HTML', () => {
  const html = renderMathExcerpt('<table class="discard"><tr><td title="discard">甲 &amp; 乙 <b>文字</b></td></tr></table> 后记')
  assert.match(html, /<td>甲 &amp; 乙 &lt;b&gt;文字&lt;\/b&gt;<\/td>/)
  assert.match(html, /后记/)
  assert.doesNotMatch(html, /discard|部分内容已截断/)
})

test('no row is fabricated when the excerpt ends before the first row finishes', () => {
  const html = renderMathExcerpt('表标题 <table><tr><td>只有一半…')
  assert.match(html, /表标题/)
  assert.match(html, /部分内容已截断，请查阅原文/)
  assert.doesNotMatch(html, /<table\b|只有一半/)
})
