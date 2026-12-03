import { z } from "zod";

export const MIN_QUESTION_LENGTH = 3;
export const MAX_QUESTION_LENGTH = 2_000;

const officialSourceUrl = z.string().refine((value) => {
  try {
    const url = new URL(value);
    return url.protocol === "https:" && !url.username && !url.password;
  } catch {
    return false;
  }
});

const assistantAnswer = z.object({
  configuration: z.literal("C1"),
  outcome: z.enum(["answered", "refused"]),
  question: z.string(),
  answer: z.string().min(1),
  cited_reference_ids: z.array(z.string()),
  retrieved_passages: z.array(
    z.object({
      reference_id: z.string().regex(/^S[1-9][0-9]*$/),
      title: z.string().min(1),
      publisher: z.string().min(1),
      canonical_url: officialSourceUrl,
      text: z.string().min(1),
    }),
  ),
});

export type AssistantAnswer = z.infer<typeof assistantAnswer>;

export async function askPolicyAssistant(question: string): Promise<AssistantAnswer> {
  let response: Response;
  try {
    response = await fetch("/api/v1/assistant/query/c1", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
      signal: AbortSignal.timeout(75_000),
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "TimeoutError") {
      throw new Error("The assistant took too long to respond. Try again in a moment.");
    }
    throw new Error("Could not reach the local assistant. Check that the backend is running.");
  }

  if (response.status === 502) {
    throw new Error("The configured language model did not respond. Check the backend setup.");
  }
  if (response.status === 503 || response.status === 500) {
    throw new Error("The local assistant is unavailable. Check the backend and its corpus index.");
  }
  if (!response.ok) {
    throw new Error("The assistant could not accept this question. Check the local demo setup.");
  }

  const payload: unknown = await response.json().catch((): null => null);
  const parsed = assistantAnswer.safeParse(payload);
  if (!parsed.success) {
    throw new Error("The local backend returned an unexpected response.");
  }
  return parsed.data;
}
