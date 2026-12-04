import { cn } from "@/lib/utils"
import { ChevronDown, FileText } from "lucide-react"

const sampleChunks = [
  {
    title: "2.5 Querying a Table",
    score: 1.0,
    rank: 1,
    scoring_method: "reranked",
    vector_score: 0.92,
    fts_score: 1.0,
    fusion_score: 0.944,
    rerank_raw: 8.42,
    rerank_norm: 1.0,
    snippet: "SELECT * FROM weather;\nSELECT city, temp_lo, temp_hi FROM weather;",
    source: "The SQL Language",
  },
  {
    title: "2.6 Joins Between Tables",
    score: 0.41,
    rank: 2,
    scoring_method: "reranked",
    vector_score: 1.0,
    fts_score: 0.35,
    fusion_score: 0.805,
    rerank_raw: 2.17,
    rerank_norm: 0.41,
    snippet: "SELECT * FROM weather JOIN cities ON weather.city = cities.name;",
    source: "The SQL Language",
  },
  {
    title: "7.2.1 Aggregate Functions",
    score: 0.0,
    rank: 3,
    scoring_method: "reranked",
    vector_score: 0.0,
    fts_score: 0.61,
    fusion_score: 0.183,
    rerank_raw: -1.05,
    rerank_norm: 0.0,
    snippet: "SELECT COUNT(*), AVG(temp_lo) FROM weather;",
    source: "Functions and Operators",
  },
]

function fmt(score) {
  if (score === null || score === undefined || Number.isNaN(Number(score))) return "-"
  return Number(score).toFixed(3)
}

function fmtRaw(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "-"
  return Number(value).toFixed(2)
}

function ChunkCard({ chunk, index }) {
  const score = Number(chunk.score ?? 0)
  const rank = chunk.rank ?? index + 1
  const method = chunk.scoring_method || (chunk.rerank_raw != null ? "reranked" : "fusion_fallback")
  const scoreColor =
    score > 0.9
      ? "text-mint-keyhole"
      : score > 0.8
        ? "text-iris/80"
        : "text-slate-400/50"

  return (
    <div className="rounded-[8px] bg-slate-950/60 px-4 py-3 ring-1 ring-slate-500/8">
      {/* Title + Score */}
      <div className="flex items-center justify-between gap-3">
        <span className="text-[13px] font-medium text-slate-100/80 truncate">
          <span className="mr-2 inline-flex size-5 items-center justify-center rounded-full bg-slate-900 text-[10px] font-mono text-slate-400/70 ring-1 ring-slate-500/10">
            {rank}
          </span>
          {chunk.title}
        </span>
        <span className={cn("flex shrink-0 items-center gap-2 text-[11px] font-mono font-medium", scoreColor)}>
          {score.toFixed(3)}
          <span
            className={cn(
              "rounded-full px-1.5 py-0.5 text-[9px] font-sans tracking-wide uppercase ring-1",
              method === "reranked"
                ? "text-mint-keyhole/70 ring-mint-keyhole/20"
                : "text-amber-200/70 ring-amber-200/20"
            )}
            title={method === "reranked" ? "Final = rerank min-max norm (0-1 per query)" : "Reranker unavailable: final = fusion score"}
          >
            {method === "reranked" ? "rerank" : "fusion"}
          </span>
        </span>
      </div>

      {/* Source */}
      <span className="text-[11px] text-slate-400/50">{chunk.source}</span>

      {/* Snippet */}
      <pre className="mt-2 overflow-x-auto rounded-[4px] bg-slate-950/60 p-3 text-[11px] leading-[1.5] text-slate-100/50 font-mono ring-1 ring-slate-500/5">
        {chunk.snippet}
      </pre>

      {/* Per-stage breakdown */}
      <details className="group/score mt-2">
        <summary className="cursor-pointer list-none text-[10px] font-medium tracking-[0.06em] uppercase text-slate-400/40 hover:text-slate-400/70">
          Score breakdown
        </summary>
        <dl className="mt-1.5 grid grid-cols-2 gap-x-4 gap-y-1 font-mono text-[11px] text-slate-100/60">
          <dt className="text-slate-400/40">vector (0-1)</dt>
          <dd className="text-right">{fmt(chunk.vector_score)}</dd>
          <dt className="text-slate-400/40">fts (0-1)</dt>
          <dd className="text-right">{fmt(chunk.fts_score)}</dd>
          <dt className="text-slate-400/40">fusion = wᵥ·vec + w_f·fts</dt>
          <dd className="text-right">{fmt(chunk.fusion_score)}</dd>
          <dt className="text-slate-400/40">rerank raw logit</dt>
          <dd className="text-right">{fmtRaw(chunk.rerank_raw)}</dd>
          <dt className="text-slate-400/40">rerank norm (final)</dt>
          <dd className="text-right">{fmt(chunk.rerank_norm ?? (method === "reranked" ? chunk.score : null))}</dd>
        </dl>
      </details>
    </div>
  )
}

export function RetrievalPanel({ chunks = sampleChunks, className, ...props }) {
  return (
    <div
      data-slot="retrieval-panel"
      className={cn("ml-0 sm:ml-11 space-y-3", className)}
      {...props}
    >
      {/* Accordion-style toggle */}
      <details className="group" open>
        <summary className="flex cursor-pointer items-center gap-2 text-[11px] font-medium tracking-[0.06em] uppercase text-slate-400/50 hover:text-slate-400/80 list-none">
          <ChevronDown className="size-3 text-slate-400/40 transition-transform group-open:rotate-180" />
          <FileText className="size-3 text-slate-400/40" />
          <span>Retrieval Inspector ({chunks.length} chunks · 0-1, min-max per query)</span>
        </summary>

        <div className="mt-3 space-y-2">
          {chunks.map((chunk, i) => (
            <ChunkCard key={chunk.rank ?? i} chunk={chunk} index={i} />
          ))}
        </div>
      </details>
    </div>
  )
}
