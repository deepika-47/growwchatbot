import { ArrowUp } from "lucide-react";
import {
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
} from "react";

import { MAX_MESSAGE_CHARS } from "../lib/types";

interface ComposerProps {
  disabled: boolean;
  onSend(message: string): void;
}

export function Composer({ disabled, onSend }: ComposerProps) {
  const [value, setValue] = useState("");
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    textareaRef.current?.focus();
  }, []);

  useLayoutEffect(() => {
    const element = textareaRef.current;
    if (!element) return;
    element.style.height = "auto";
    element.style.height = `${Math.min(element.scrollHeight, 160)}px`;
  }, [value]);

  function submit() {
    const message = value.trim();
    if (!message || disabled) return;
    onSend(message);
    setValue("");
    textareaRef.current?.focus();
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    submit();
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      submit();
    }
  }

  return (
    <form
      onSubmit={handleSubmit}
      className="rounded-composer border border-line bg-white p-2 shadow-composer"
    >
      <label htmlFor="message" className="sr-only">
        Message
      </label>
      <div className="flex items-end gap-2">
        <textarea
          id="message"
          ref={textareaRef}
          rows={1}
          value={value}
          maxLength={MAX_MESSAGE_CHARS}
          disabled={disabled}
          aria-describedby="composer-count"
          placeholder="Ask about expense ratio, exit load, minimum SIP…"
          onChange={(event) => setValue(event.target.value)}
          onKeyDown={handleKeyDown}
          className="max-h-40 min-h-[44px] w-full resize-none bg-transparent px-3 py-2.5 text-[15px] leading-6 text-ink placeholder:text-muted focus:outline-none disabled:cursor-not-allowed"
        />
        <button
          type="submit"
          disabled={disabled || value.trim().length === 0}
          aria-label="Send message"
          className="grid h-10 w-10 shrink-0 place-items-center rounded-xl bg-groww text-white transition-colors hover:bg-groww-dark disabled:cursor-not-allowed disabled:bg-line disabled:text-muted"
        >
          <ArrowUp aria-hidden="true" className="h-5 w-5" />
        </button>
      </div>
      <div className="flex justify-end px-3 pb-1 pt-0.5">
        <span id="composer-count" className="text-[11px] text-muted">
          {value.length}/{MAX_MESSAGE_CHARS}
        </span>
      </div>
    </form>
  );
}
