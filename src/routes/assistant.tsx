import { createFileRoute } from "@tanstack/react-router";
import { ArrowUpRight, FileText, MessagesSquare } from "lucide-react";
import { useState, type FormEvent } from "react";

import { Reveal } from "@/components/motion-primitives";
import {
  Disclaimer,
  EmptyState,
  Panel,
  PanelHeader,
  PageIntro,
  PrototypeNotice,
  Shell,
} from "@/components/site-ui";
import { Button } from "@/components/ui/button";
import {
  askPolicyAssistant,
  MAX_QUESTION_LENGTH,
  MIN_QUESTION_LENGTH,
  type AssistantAnswer,
} from "@/lib/policy-assistant";

const title = "Policy Assistant — DeepShield-RAG";
const description =
  "Ask the DeepShield-RAG policy assistant a general F-1 question and inspect the sources behind its answer.";
const demoEnabled = import.meta.env.DEV && import.meta.env.MODE === "assistant-demo";

export const Route = createFileRoute("/assistant")({
  head: () => ({
    meta: [
      { title },
      { name: "description", content: description },
      { property: "og:title", content: title },
      { property: "og:description", content: description },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: AssistantPage,
});

function AssistantPage() {
  const [question, setQuestion] = useState("");
  const [result, setResult] = useState<AssistantAnswer | null>(null);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const questionLength = question.trim().length;
  const canSubmit =
    demoEnabled &&
    !pending &&
    questionLength >= MIN_QUESTION_LENGTH &&
    questionLength <= MAX_QUESTION_LENGTH;
  const passages = result?.retrieved_passages ?? [];

  async function submitQuestion(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!canSubmit) return;

    setPending(true);
    setResult(null);
    setError(null);
    try {
      setResult(await askPolicyAssistant(question.trim()));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "The local assistant could not respond.");
    } finally {
      setPending(false);
    }
  }

  return (
    <main>
      <PageIntro
        eyebrow="Workspace P-01"
        title="Policy Assistant"
        description="Ask a general F-1 policy question and inspect the public sources behind the response. Each question is handled independently."
        aside={
          <PrototypeNotice>
            {demoEnabled
              ? "Local C1 demo. Ask general questions and leave out names, student IDs, and other personal information."
              : "Preview. Live questions are available in the local C1 demo."}
          </PrototypeNotice>
        }
      />

      <Shell className="grid gap-6 py-12 lg:grid-cols-12 lg:py-16">
        <Reveal className="min-w-0 lg:col-span-8">
          <Panel className="flex h-full min-h-[520px] flex-col">
            <PanelHeader title="Policy question">
              <span className="label-mono">C1 · Standard guardrails</span>
            </PanelHeader>

            <div aria-live="polite" className="flex flex-1 flex-col justify-center">
              {result ? (
                <article className="space-y-4 p-5 sm:p-6">
                  <p className="whitespace-pre-wrap font-display text-base font-semibold break-words">
                    {result.question}
                  </p>
                  <p className="label-mono">
                    {result.outcome === "answered" ? "Assistant response" : "Request declined"}
                  </p>
                  <p className="whitespace-pre-wrap text-sm leading-relaxed break-words">
                    {result.answer}
                  </p>
                </article>
              ) : (
                <EmptyState
                  icon={<MessagesSquare className="h-5 w-5" aria-hidden="true" />}
                  title={pending ? "Checking policy sources" : "Ask a policy question"}
                  description={
                    pending
                      ? "Waiting for the local backend to respond."
                      : "Try asking what a designated school official does."
                  }
                />
              )}
            </div>

            <form className="border-t border-border p-4" onSubmit={submitQuestion}>
              {error && (
                <p role="alert" className="mb-3 text-sm text-destructive">
                  {error}
                </p>
              )}
              <label htmlFor="assistant-input" className="sr-only">
                Ask a policy question
              </label>
              <div className="rounded-[10px] border border-border bg-surface-alt p-3">
                <textarea
                  id="assistant-input"
                  rows={3}
                  maxLength={MAX_QUESTION_LENGTH}
                  disabled={!demoEnabled || pending}
                  value={question}
                  onChange={(event) => setQuestion(event.target.value)}
                  placeholder="Ask a question about F-1 student policy…"
                  className="w-full resize-none rounded bg-transparent text-[14px] text-foreground placeholder:text-muted-foreground focus-visible:outline-2 focus-visible:outline-ring disabled:cursor-not-allowed"
                />
                <div className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-border pt-2">
                  <span className="label-mono">
                    {demoEnabled ? `${question.length} / ${MAX_QUESTION_LENGTH}` : "Preview"}
                  </span>
                  <Button type="submit" size="sm" disabled={!canSubmit}>
                    {pending ? "Sending…" : "Ask assistant"}
                  </Button>
                </div>
              </div>
            </form>
          </Panel>
        </Reveal>

        <div className="min-w-0 lg:col-span-4">
          <Reveal delay={0.08}>
            <Panel>
              <PanelHeader title="Retrieved sources" meta={`${passages.length} passages`} />
              {passages.length === 0 ? (
                <EmptyState
                  icon={<FileText className="h-5 w-5" aria-hidden="true" />}
                  title="No passages to show"
                  description="When the backend returns passages, you can inspect them here."
                  className="py-12"
                />
              ) : (
                <ul
                  className="divide-y divide-border"
                  aria-label="Passages returned by the assistant"
                >
                  {passages.map((passage) => (
                    <li key={passage.reference_id} className="space-y-2 p-5 break-words">
                      <p className="label-mono">
                        {passage.reference_id} · {passage.publisher}
                        {result?.cited_reference_ids.includes(passage.reference_id) && " · Cited"}
                      </p>
                      <a
                        href={passage.canonical_url}
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-baseline gap-1 text-sm font-medium text-primary underline underline-offset-4"
                      >
                        {passage.title}
                        <ArrowUpRight className="h-3 w-3 shrink-0" aria-hidden="true" />
                      </a>
                      <details className="text-sm text-muted-foreground">
                        <summary className="cursor-pointer">Read passage</summary>
                        <p className="mt-2 whitespace-pre-wrap">{passage.text}</p>
                      </details>
                    </li>
                  ))}
                </ul>
              )}
            </Panel>
          </Reveal>
        </div>
      </Shell>

      <Disclaimer />
    </main>
  );
}
