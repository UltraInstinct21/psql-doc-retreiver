import { useState, useRef, useEffect } from "react"
import { cn } from "@/lib/utils"
import { ArrowUp, Database } from "lucide-react"

export function InputComposer({
  onSend,
  retrievalEnabled,
  onRetrievalToggle,
  isSending,
  placeholder = "Ask a PostgreSQL question...",
  showRetrievalToggle = true,
  contentClassName = "max-w-[768px]",
  className,
  ...props
}) {
  const [input, setInput] = useState("")
  const textareaRef = useRef(null)

  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto"
      textareaRef.current.style.height =
        Math.min(textareaRef.current.scrollHeight, 160) + "px"
    }
  }, [input])

  const handleSend = () => {
    if (!input.trim() || isSending) return
    onSend?.(input.trim())
    setInput("")
  }

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault()
      handleSend()
    }
  }

  return (
    <div
      data-slot="input-composer"
      className={cn(
        "border-t border-slate-500/8 bg-slate-950",
        className
      )}
      {...props}
    >
      <div className={cn("mx-auto flex w-full flex-col gap-2 px-3 py-3 sm:px-4 sm:py-4", contentClassName)}>
        {/* Input row */}
        <div className="relative flex items-end gap-2">
          <div className="relative min-w-0 flex-1">
            <textarea
              ref={textareaRef}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder={placeholder}
              className="min-h-[48px] max-h-[160px] w-full resize-none rounded-[8px] border border-slate-500/15 bg-slate-900/60 px-4 py-3 pr-14 text-[15px] leading-[1.5] text-slate-100 placeholder:text-slate-400/40 font-medium outline-none transition-colors focus:border-mint-keyhole/40 focus:ring-1 focus:ring-mint-keyhole/20"
              rows={1}
            />
            {/* Send button: mint filled pill */}
            <button
              onClick={handleSend}
              disabled={!input.trim() || isSending}
              className="absolute right-2 bottom-2 flex size-9 items-center justify-center rounded-pill bg-mint-keyhole text-slate-950 transition-all hover:bg-mint-keyhole/90 disabled:opacity-30 disabled:cursor-not-allowed active:scale-95"
            >
              <ArrowUp className="size-4" />
            </button>
          </div>
        </div>

        {/* Footer row */}
        <div className="flex items-center justify-between px-1">
          {/* Retrieval toggle */}
          {showRetrievalToggle ? (
            <button
              onClick={() => onRetrievalToggle?.(!retrievalEnabled)}
              className={cn(
                "inline-flex items-center gap-1.5 rounded-pill px-3 py-1.5 text-[11px] font-medium tracking-[0.02em] transition-colors",
                retrievalEnabled
                  ? "bg-mint-keyhole/10 text-mint-keyhole ring-1 ring-mint-keyhole/20"
                  : "text-slate-400/50 hover:text-slate-400/70"
              )}
            >
              <Database className="size-3" />
              Retrieval
            </button>
          ) : (
            <span className="text-[11px] text-slate-400/40">
              Runs BGE and Jev on the same candidates
            </span>
          )}

          {/* Keyboard hint */}
          <span className="hidden sm:inline text-[10px] text-slate-400/30">
            <kbd className="rounded-[4px] border border-slate-500/15 px-1.5 py-0.5 text-[9px] font-mono text-slate-400/40">
              ⌘
            </kbd>
            <kbd className="ml-0.5 rounded-[4px] border border-slate-500/15 px-1.5 py-0.5 text-[9px] font-mono text-slate-400/40">
              ↵
            </kbd>
            {" "}
            <span className="text-slate-400/30">to send</span>
          </span>
        </div>
      </div>
    </div>
  )
}
