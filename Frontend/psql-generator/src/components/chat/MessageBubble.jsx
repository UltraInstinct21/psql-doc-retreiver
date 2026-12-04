import { cn } from "@/lib/utils"
import { User } from "lucide-react"

export function MessageBubble({ children, className, ...props }) {
  return (
    <div
      data-slot="message-bubble"
      className={cn(
        "flex w-full items-start gap-3",
        className
      )}
      {...props}
    >
      {/* User avatar: slate circle */}
      <div className="flex size-8 shrink-0 items-center justify-center rounded-full bg-slate-900 ring-1 ring-slate-500/10">
        <User className="size-4 text-slate-400" />
      </div>

      <div className="min-w-0 flex-1">
        <div className="inline-block max-w-full sm:max-w-[640px] rounded-[8px] bg-slate-900 px-4 py-3 text-[15px] leading-[1.6] text-slate-100 ring-1 ring-slate-500/10">
          {children}
        </div>
      </div>
    </div>
  )
}
