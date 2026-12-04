import { ArrowDown, ArrowUp, Minus } from "lucide-react"

const SUGGESTIONS = [
  "What is a partial index?",
  "How do I speed up queries with an index?",
  "Explain MVCC in PostgreSQL",
]

function fmt(score, digits = 3) {
  if (score === null || score === undefined || Number.isNaN(Number(score))) return "-"
  return Number(score).toFixed(digits)
}

function tauBand(tau) {
  if (tau == null) return "no baseline"
  const t = Number(tau)
  if (t >= 0.7) return "strong agreement"
  if (t >= 0.4) return "moderate agreement"
  if (t >= 0.1) return "weak agreement"
  if (t >= -0.1) return "no agreement"
  return "inverse ordering"
}

function ShiftText({ bgeRank, jevRank }) {
  if (bgeRank == null || jevRank == null) {
    return <span className="text-slate-400/30">-</span>
  }
  const diff = bgeRank - jevRank
  if (diff === 0) {
    return (
      <span className="inline-flex items-center gap-1 text-slate-400/60">
        <Minus className="size-3" />0
      </span>
    )
  }
  const up = diff > 0
  return (
    <span
      className={`inline-flex items-center gap-0.5 ${up ? "text-mint-keyhole" : "text-amber-200/80"}`}
      title={up ? "Jev ranks higher" : "BGE ranks higher"}
    >
      {up ? <ArrowUp className="size-3" /> : <ArrowDown className="size-3" />}
      {up ? `+${diff}` : diff}
    </span>
  )
}

function DocRow({ chunk, index, otherRank, accent }) {
  const score = Number(chunk.score ?? 0)
  const rank = chunk.rank ?? index + 1
  const fallback = (chunk.scoring_method || "reranked") !== "reranked"

  return (
    <div className="py-3.5">
      <div className="flex items-baseline justify-between gap-3">
        <p className="min-w-0 truncate text-[13px] text-slate-100/90">
          <span className="mr-2 font-mono text-[11px] text-slate-400/50">{rank}.</span>
          {chunk.title}
        </p>
        <span className="shrink-0 font-mono text-[12px] text-slate-100">{score.toFixed(3)}</span>
      </div>
      <p className="mt-0.5 truncate text-[11px] text-slate-400/50">
        {chunk.source}
        {otherRank != null && <span className="text-mint-keyhole/70"> · other side #{otherRank}</span>}
        {fallback && <span className="text-amber-200/70"> · fusion fallback</span>}
      </p>
      <p className="mt-1.5 font-mono text-[11px] leading-relaxed whitespace-pre-wrap text-slate-400/75">
        {chunk.snippet}
      </p>
      <details className="mt-1.5">
        <summary className="cursor-pointer list-none text-[11px] text-slate-400/40 hover:text-slate-400/80 hover:underline hover:underline-offset-4">
          Scores{chunk.content && chunk.content !== chunk.snippet ? " · full text" : ""}
        </summary>
        <p className="mt-1 font-mono text-[11px] text-slate-400/60">
          vector {fmt(chunk.vector_score)} · fts {fmt(chunk.fts_score)} · fusion {fmt(chunk.fusion_score)} ·{" "}
          {accent === "jev" ? "noul" : "raw"} {fmt(chunk.rerank_raw)}
        </p>
        {chunk.content && chunk.content !== chunk.snippet && (
          <p className="mt-1.5 max-h-64 overflow-y-auto font-mono text-[11px] leading-relaxed whitespace-pre-wrap text-slate-400/70">
            {chunk.content.slice(0, 4000)}
          </p>
        )}
      </details>
    </div>
  )
}

function rankByContent(chunks) {
  const map = new Map()
  chunks.forEach((c) => {
    if (!map.has(c.content)) map.set(c.content, c.rank)
  })
  return map
}

function BranchHeader({ name, backend, latencyMs, error }) {
  const isJev = name === "jev"
  return (
    <div className="pb-1">
      <p className="text-[13px] font-medium text-slate-100">
        {isJev ? "Jev" : "BGE"}
        <span className="ml-2 font-normal text-slate-400/50">
          {isJev ? "zen jev-1.13-free" : "local cross-encoder"}
        </span>
      </p>
      <p className="mt-0.5 truncate font-mono text-[11px] text-slate-400/50">
        {backend} · {Math.round(latencyMs).toLocaleString()} ms
        {error ? <span className="text-destructive"> · failed</span> : ""}
      </p>
    </div>
  )
}

export function CompareView({
  result,
  isRunning,
  error,
  activeQuery,
  topK,
  candidateK,
  onTopKChange,
  onCandidateKChange,
  onRun,
}) {
  const m = result?.metrics
  const jevRanks = result ? rankByContent(result.jev.chunks) : new Map()
  const bgeRanks = result ? rankByContent(result.bge.chunks) : new Map()
  const bgeMs = result?.bge.latency_ms ?? 0
  const jevMs = result?.jev.latency_ms ?? 0
  const faster = result == null ? null : bgeMs <= jevMs ? "bge" : "jev"
  const speedup = result && faster ? Math.max(bgeMs, jevMs) / Math.max(Math.min(bgeMs, jevMs), 1) : null
  const winnersAgree =
    result?.bge.chunks.length > 0 &&
    result?.jev.chunks.length > 0 &&
    result.bge.chunks[0].content === result.jev.chunks[0].content
  const rewrite = result?.rewrite
  const entities = rewrite ? Object.entries(rewrite.entities || {}).filter(([, v]) => v) : []

  const tableRows = result
    ? (() => {
        const byContent = new Map()
        const put = (c, side) => {
          if (!byContent.has(c.content)) {
            byContent.set(c.content, {
              title: c.title,
              source: c.source,
              vector_score: c.vector_score,
              fts_score: c.fts_score,
              fusion_score: c.fusion_score,
              bgeRank: null, bgeScore: null, jevRank: null, jevScore: null,
            })
          }
          const row = byContent.get(c.content)
          if (side === "bge") { row.bgeRank = c.rank; row.bgeScore = c.score }
          else { row.jevRank = c.rank; row.jevScore = c.score }
        }
        result.bge.chunks.forEach((c) => put(c, "bge"))
        result.jev.chunks.forEach((c) => put(c, "jev"))
        return [...byContent.values()].sort((a, b) => {
          const bestA = Math.min(a.bgeRank ?? 999, a.jevRank ?? 999)
          const bestB = Math.min(b.bgeRank ?? 999, b.jevRank ?? 999)
          return bestA - bestB
        })
      })()
    : []

  return (
    <div className="flex w-full flex-col gap-5 px-3 py-5 sm:px-6">
      <div>
        <h2 className="text-[15px] font-medium text-slate-100">Reranker Showdown: BGE vs Jev</h2>
        <p className="mt-0.5 text-[12px] text-slate-400/60">
          Same query, same {m?.candidate_k ?? candidateK} fusion candidates. Only the scorer differs.
          Type in the chat box below.
        </p>
        {activeQuery && (
          <p className="mt-1.5 truncate font-mono text-[11px] text-slate-400/50" title={activeQuery}>
            query: <span className="text-slate-100/70">{activeQuery}</span>
          </p>
        )}
      </div>

      <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-[12px] text-slate-400/70">
        <label className="inline-flex items-baseline gap-1.5">
          Top K
          <input
            type="number" min="1" max="20" value={topK}
            onChange={(e) => onTopKChange?.(Number(e.target.value) || 5)}
            className="w-10 border-b border-slate-500/25 bg-transparent pb-0.5 text-center font-mono text-[12px] text-slate-100 outline-none focus:border-mint-keyhole/60"
          />
        </label>
        <label className="inline-flex items-baseline gap-1.5">
          Candidates
          <input
            type="number" min="5" max="30" value={candidateK}
            onChange={(e) => onCandidateKChange?.(Number(e.target.value) || 20)}
            className="w-12 border-b border-slate-500/25 bg-transparent pb-0.5 text-center font-mono text-[12px] text-slate-100 outline-none focus:border-mint-keyhole/60"
          />
        </label>
        <span className="inline-flex flex-wrap items-center gap-x-3 gap-y-1">
          <span className="text-slate-400/40">Try:</span>
          {SUGGESTIONS.map((s) => (
            <button
              key={s}
              onClick={() => onRun?.(s)}
              disabled={isRunning}
              className="text-left text-slate-400/80 hover:text-slate-100 hover:underline hover:underline-offset-4 disabled:opacity-40"
            >
              {s}
            </button>
          ))}
        </span>
      </div>

      {error && <p className="text-[13px] text-destructive">{error}</p>}

      {!result && !isRunning && !error && (
        <p className="py-8 text-center text-[13px] text-slate-400/50">
          No comparison yet. Ask a PostgreSQL question below, or tap a suggestion above.
        </p>
      )}

      {isRunning && (
        <p className="py-4 text-[13px] text-slate-400/60">
          Scoring the same candidates with BGE and Jev...
        </p>
      )}

      {result && (
        <>
          <div className="grid grid-cols-2 gap-x-6 gap-y-5 lg:grid-cols-4">
            <div className={`border-l-2 pl-3 ${faster === "bge" ? "border-iris" : "border-slate-500/25"}`}>
              <p className="font-mono text-[26px] leading-none text-slate-100">
                {Math.round(bgeMs).toLocaleString()}<span className="text-[13px] text-slate-400/60"> ms</span>
              </p>
              <p className="mt-1.5 text-[10px] uppercase tracking-[0.06em] text-slate-400/50">BGE latency</p>
              <p className="mt-0.5 font-mono text-[11px] text-slate-400/60">local cross-encoder</p>
            </div>
            <div className={`border-l-2 pl-3 ${faster === "jev" ? "border-mint-keyhole" : "border-slate-500/25"}`}>
              <p className="font-mono text-[26px] leading-none text-slate-100">
                {Math.round(jevMs).toLocaleString()}<span className="text-[13px] text-slate-400/60"> ms</span>
              </p>
              <p className="mt-1.5 text-[10px] uppercase tracking-[0.06em] text-slate-400/50">Jev latency</p>
              <p className="mt-0.5 font-mono text-[11px] text-slate-400/60">zen jev-1.13-free</p>
            </div>
            <div className="border-l-2 border-mint-keyhole/60 pl-3">
              <p className="font-mono text-[26px] leading-none text-slate-100">
                {faster && speedup ? speedup.toFixed(1) : "-"}<span className="text-[13px] text-slate-400/60">x</span>
              </p>
              <p className="mt-1.5 text-[10px] uppercase tracking-[0.06em] text-slate-400/50">Speedup</p>
              <p className="mt-0.5 font-mono text-[11px] text-slate-400/60">
                {faster ? `faster: ${faster === "jev" ? "Jev" : "BGE"}` : "no baseline"}
              </p>
            </div>
            <div className={`border-l-2 pl-3 ${winnersAgree ? "border-mint-keyhole/60" : "border-amber-200/50"}`}>
              <p className="font-mono text-[26px] leading-none text-slate-100">
                {winnersAgree ? "Same" : "Split"}
              </p>
              <p className="mt-1.5 text-[10px] uppercase tracking-[0.06em] text-slate-400/50">Top-1 winner</p>
              <p className="mt-0.5 truncate font-mono text-[11px] text-slate-400/60" title={result.bge.chunks[0]?.title}>
                {winnersAgree ? result.bge.chunks[0]?.title : "each side picks its own"}
              </p>
            </div>
            <div className="border-l-2 border-slate-500/25 pl-3">
              <p className="font-mono text-[26px] leading-none text-slate-100">
                {m?.kendall_tau == null ? "-" : Number(m.kendall_tau).toFixed(2)}
              </p>
              <p className="mt-1.5 text-[10px] uppercase tracking-[0.06em] text-slate-400/50">Kendall tau</p>
              <p className="mt-0.5 font-mono text-[11px] text-slate-400/60">{tauBand(m?.kendall_tau)}</p>
            </div>
            <div className="border-l-2 border-slate-500/25 pl-3">
              <p className="font-mono text-[26px] leading-none text-slate-100">
                {Math.round((m?.overlap_at_5 ?? 0) * 100)}<span className="text-[13px] text-slate-400/60">%</span>
              </p>
              <p className="mt-1.5 text-[10px] uppercase tracking-[0.06em] text-slate-400/50">Top-5 overlap</p>
              <p className="mt-0.5 font-mono text-[11px] text-slate-400/60">
                @1 {Math.round((m?.overlap_at_1 ?? 0) * 100)}% · @3 {Math.round((m?.overlap_at_3 ?? 0) * 100)}%
              </p>
            </div>
            <div className="border-l-2 border-slate-500/25 pl-3">
              <p className="font-mono text-[26px] leading-none text-slate-100">
                {Number(result.jev.input_tokens || 0).toLocaleString()}
              </p>
              <p className="mt-1.5 text-[10px] uppercase tracking-[0.06em] text-slate-400/50">Jev input tokens</p>
              <p className="mt-0.5 font-mono text-[11px] text-slate-400/60">
                {result.jev.calls} call(s) · {result.jev.output_tokens} out
              </p>
            </div>
            <div className="border-l-2 border-slate-500/25 pl-3">
              <p className="font-mono text-[26px] leading-none text-slate-100">{m?.candidate_k ?? "-"}</p>
              <p className="mt-1.5 text-[10px] uppercase tracking-[0.06em] text-slate-400/50">Candidates</p>
              <p className="mt-0.5 font-mono text-[11px] text-slate-400/60">fusion pool · top {m?.top_k ?? topK} shown</p>
            </div>
          </div>

          {(result.bge.error || result.jev.error) && (
            <p className="text-[12px] text-amber-200/90">
              {result.bge.error && <span>BGE failed ({result.bge.error}), showing fusion fallback. </span>}
              {result.jev.error && <span>Jev failed ({result.jev.error}).</span>}
            </p>
          )}

          {rewrite && (
            <details className="border-y border-slate-500/10 py-2.5">
              <summary className="cursor-pointer list-none text-[12px] text-slate-400/70 hover:text-slate-100">
                Query rewrite
                {rewrite.intent && <span className="text-slate-400/40"> · {rewrite.intent}</span>}
                {rewrite.difficulty && <span className="text-slate-400/40"> · {rewrite.difficulty}</span>}
                {rewrite.rerank_query && (
                  <span className="ml-2 font-mono text-[11px] text-slate-400/50">{rewrite.rerank_query}</span>
                )}
              </summary>
              <div className="mt-2.5 grid gap-4 text-[12px] md:grid-cols-2">
                <div className="min-w-0">
                  <p className="mb-1 text-[10px] font-medium uppercase tracking-[0.06em] text-slate-400/40">Search queries</p>
                  <ul className="space-y-1">
                    {(rewrite.search_queries || []).map((q, i) => (
                      <li key={i} className="truncate font-mono text-[11px] text-slate-100/70" title={q}>
                        <span className="mr-1.5 text-slate-400/40">{i + 1}.</span>{q}
                      </li>
                    ))}
                  </ul>
                </div>
                <div className="min-w-0 font-mono text-[11px]">
                  <p className="mb-1 font-sans text-[10px] font-medium uppercase tracking-[0.06em] text-slate-400/40">Details</p>
                  <p className="truncate text-slate-100/70" title={rewrite.rewritten_query}>
                    <span className="text-slate-400/40">rewritten: </span>{rewrite.rewritten_query || "-"}
                  </p>
                  <p className="mt-1 truncate text-slate-100/70">
                    <span className="text-slate-400/40">entities: </span>
                    {entities.length ? entities.map(([k, v]) => `${k}=${v}`).join(", ") : "none"}
                  </p>
                </div>
              </div>
            </details>
          )}

          <div className="grid items-start gap-x-10 gap-y-6 md:grid-cols-2">
            <section className="min-w-0">
              <BranchHeader name="bge" backend={result.bge.backend} latencyMs={bgeMs} error={result.bge.error} />
              <div className="divide-y divide-slate-500/10">
                {result.bge.chunks.map((c, i) => (
                  <DocRow key={c.rank ?? i} chunk={c} index={i} otherRank={jevRanks.get(c.content)} accent="bge" />
                ))}
              </div>
            </section>
            <section className="min-w-0">
              <BranchHeader
                name="jev"
                backend={result.jev.backend}
                latencyMs={jevMs}
                error={result.jev.error}
              />
              <div className="divide-y divide-slate-500/10">
                {result.jev.chunks.map((c, i) => (
                  <DocRow key={c.rank ?? i} chunk={c} index={i} otherRank={bgeRanks.get(c.content)} accent="jev" />
                ))}
              </div>
            </section>
          </div>

          <section className="min-w-0">
            <h3 className="mb-1 text-[12px] font-medium text-slate-100">
              All candidates <span className="font-normal text-slate-400/50">({tableRows.length})</span>
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[720px] border-collapse text-left">
                <thead>
                  <tr className="border-b border-slate-500/15 text-[10px] uppercase tracking-[0.06em] text-slate-400/45">
                    <th className="py-2 pr-3 font-medium">Doc</th>
                    <th className="px-3 py-2 text-right font-medium">BGE #</th>
                    <th className="px-3 py-2 text-right font-medium">BGE</th>
                    <th className="px-3 py-2 text-right font-medium">Jev #</th>
                    <th className="px-3 py-2 text-right font-medium">Jev</th>
                    <th className="px-3 py-2 text-right font-medium">Shift</th>
                    <th className="px-3 py-2 text-right font-medium">Fusion</th>
                    <th className="px-3 py-2 text-right font-medium">Vec</th>
                    <th className="py-2 pl-3 text-right font-medium">FTS</th>
                  </tr>
                </thead>
                <tbody className="font-mono text-[11px]">
                  {tableRows.map((row, i) => (
                    <tr key={i} className="border-b border-slate-500/10 last:border-0">
                      <td className="max-w-[300px] py-2 pr-3">
                        <div className="truncate font-sans text-[12px] text-slate-100/80" title={row.title}>{row.title}</div>
                        <div className="truncate font-sans text-[10px] text-slate-400/40">{row.source}</div>
                      </td>
                      <td className="px-3 py-2 text-right text-slate-100/80">{row.bgeRank ?? "-"}</td>
                      <td className="px-3 py-2 text-right text-slate-100/80">{row.bgeScore == null ? "-" : fmt(row.bgeScore)}</td>
                      <td className="px-3 py-2 text-right text-slate-100/80">{row.jevRank ?? "-"}</td>
                      <td className="px-3 py-2 text-right text-slate-100/80">{row.jevScore == null ? "-" : fmt(row.jevScore)}</td>
                      <td className="px-3 py-2 text-right"><ShiftText bgeRank={row.bgeRank} jevRank={row.jevRank} /></td>
                      <td className="px-3 py-2 text-right text-slate-400/55">{fmt(row.fusion_score)}</td>
                      <td className="px-3 py-2 text-right text-slate-400/55">{fmt(row.vector_score)}</td>
                      <td className="py-2 pl-3 text-right text-slate-400/55">{fmt(row.fts_score)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  )
}
