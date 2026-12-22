import { motion, useReducedMotion } from "framer-motion";
import { ArrowUpRight } from "lucide-react";

import { EXAMPLE_QUESTIONS } from "../lib/types";

interface WelcomeStateProps {
  disabled: boolean;
  onPick(question: string): void;
}

export function WelcomeState({ disabled, onPick }: WelcomeStateProps) {
  const reduceMotion = useReducedMotion();

  return (
    <motion.section
      initial={reduceMotion ? false : { opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.35, ease: "easeOut" }}
      className="mx-auto flex w-full max-w-content flex-col items-center py-12 text-center sm:py-20"
    >
      <span className="mb-6 grid h-11 w-11 place-items-center rounded-2xl bg-groww-soft text-xl font-semibold text-groww-dark">
        ●
      </span>
      <h1 className="max-w-[34ch] text-2xl font-semibold tracking-tight text-ink sm:text-[32px] sm:leading-tight">
        Ask anything factual about HDFC Mutual Fund schemes.
      </h1>
      <p className="mt-4 max-w-[62ch] text-[15px] leading-[1.65] text-muted">
        Expense ratio, exit load, minimum SIP, ELSS lock-in, riskometer, benchmark, and
        statement downloads — answered from official Groww pages.
      </p>

      <span className="mt-6 rounded-full border border-groww/25 bg-groww-soft px-3 py-1 text-xs font-medium text-groww-dark">
        Facts-only. No investment advice.
      </span>

      <div className="mt-10 grid w-full gap-3 sm:grid-cols-3">
        {EXAMPLE_QUESTIONS.map((question) => (
          <button
            key={question}
            type="button"
            disabled={disabled}
            onClick={() => onPick(question)}
            className="group flex min-h-[104px] items-start justify-between gap-3 rounded-card border border-line bg-white p-4 text-left text-sm leading-6 text-ink transition-colors hover:border-groww hover:bg-groww-soft disabled:cursor-not-allowed disabled:opacity-50"
          >
            <span>{question}</span>
            <ArrowUpRight
              aria-hidden="true"
              className="mt-1 h-4 w-4 shrink-0 text-muted group-hover:text-groww-dark"
            />
          </button>
        ))}
      </div>

      <p className="mt-8 text-xs text-muted">
        Sources: 5 official Groww pages. No personal data is collected.
      </p>
    </motion.section>
  );
}
