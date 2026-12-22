import { expect, test, type Page } from "@playwright/test";

const FLEXI_URL = "https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth";
const GROWW_TITLE = "HDFC Flexi Cap Fund Direct Plan Growth";
const OFFICIAL_URL = "https://groww.in/mutual-funds/amc/hdfc-mutual-funds";
const SEBI_URL = "https://investor.sebi.gov.in/";
const GOOD_ANSWER = "The exit load is 1% if redeemed within 1 year.";
const ADVICE_ANSWER =
  "I can only share factual details from official HDFC Mutual Fund scheme pages, so I can't recommend whether to buy, sell, or hold. You can read SEBI's investor education material here: " +
  SEBI_URL;
const PII_ANSWER =
  "I can't accept personal or account information. Please ask your question without PAN, Aadhaar, account numbers, OTPs, emails, or phone numbers.";
const PII_VALUE = "ABCDE1234F";
const EXAMPLES = [
  "What is the exit load on HDFC Flexi Cap Fund?",
  "What is the lock-in period for HDFC ELSS Tax Saver Fund?",
  "What is the minimum SIP for HDFC Mid Cap Fund?",
];
const EXAMPLE_ONE = EXAMPLES[0];

type EventTuple = [string, Record<string, unknown>];

function sse(events: EventTuple[], finalFrameWithoutNewline = false): string {
  const body = events
    .map(([name, data]) => `event: ${name}\ndata: ${JSON.stringify(data)}\n\n`)
    .join("");
  return finalFrameWithoutNewline ? body.replace(/\n\n$/, "") : body;
}

function happyEvents(): EventTuple[] {
  return [
    ["meta", { request_id: "r1", intent: "fact_lookup", scheme_id: "hdfc-flexi-cap" }],
    ["token", { t: "The exit load is 1% " }],
    ["token", { t: "if redeemed within 1 year." }],
    ["citation", { title: GROWW_TITLE, url: FLEXI_URL }],
    ["footer", { last_updated: "2026-11-29" }],
    ["done", { validator: "pass" }],
  ];
}

function meta(intent: string): EventTuple {
  return ["meta", { request_id: "r", intent, scheme_id: null }];
}

async function mockBasics(page: Page): Promise<void> {
  await page.route("**/api/health", (route) =>
    route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        status: "ok",
        index_loaded: true,
        chunks: 80,
        model: "all-MiniLM-L6-v2",
        llm: "qwen/qwen3.8-27b",
        prompt_version: "v1.0",
        uptime_s: 1,
        version: "1.0.0",
      }),
    }),
  );
  await page.route("**/api/schemes", (route) =>
    route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        schemes: [
          ["hdfc-large-cap", "HDFC Large Cap Fund - Direct Growth", "Large Cap"],
          ["hdfc-flexi-cap", "HDFC Flexi Cap Fund - Direct Plan Growth", "Flexi Cap"],
          ["hdfc-elss", "HDFC ELSS Tax Saver Fund - Direct Plan Growth", "ELSS"],
          ["hdfc-mid-cap", "HDFC Mid Cap Fund - Direct Growth", "Mid Cap"],
          ["amc-hdfc", "HDFC Mutual Fund", "HDFC MF"],
        ].map(([scheme_id, display_name, short_name]) => ({
          scheme_id,
          display_name,
          short_name,
          category: scheme_id,
          page_type: scheme_id === "amc-hdfc" ? "amc" : "scheme",
          url: scheme_id === "amc-hdfc" ? OFFICIAL_URL : FLEXI_URL,
          aliases: [],
        })),
      }),
    }),
  );
}

async function openApp(
  page: Page,
  firstStream: EventTuple[],
  options: { finalFrameWithoutNewline?: boolean } = {},
): Promise<(events: EventTuple[]) => void> {
  await mockBasics(page);
  let queued: EventTuple[][] = [firstStream];
  let withoutNewline = options.finalFrameWithoutNewline ?? false;

  await page.route("**/api/chat/stream", async (route) => {
    const events = queued.shift() ?? happyEvents();
    await route.fulfill({
      status: 200,
      contentType: "text/event-stream",
      body: sse(events, withoutNewline),
    });
  });

  await page.goto("/");
  return (events) => {
    queued = [events];
    withoutNewline = false;
  };
}

function watchErrors(page: Page): string[] {
  const errors: string[] = [];
  page.on("console", (message) => {
    if (message.type() === "error") errors.push(message.text());
  });
  page.on("pageerror", (error) => errors.push(error.message));
  return errors;
}

async function sendFromComposer(page: Page, question: string): Promise<void> {
  const composer = page.getByRole("textbox", { name: "Message" });
  await composer.fill(question);
  await composer.press("Enter");
}

test("happy path streams an answer with citation and footer", async ({ page }) => {
  const errors = watchErrors(page);
  await openApp(page, happyEvents(), { finalFrameWithoutNewline: true });

  await expect(
    page.getByRole("heading", {
      name: "Ask anything factual about HDFC Mutual Fund schemes.",
    }),
  ).toBeVisible();
  await expect(
    page.getByText(
      "Expense ratio, exit load, minimum SIP, ELSS lock-in, riskometer, benchmark, and statement downloads — answered from official Groww pages.",
    ),
  ).toBeVisible();
  for (const example of EXAMPLES) {
    await expect(page.getByRole("button", { name: example })).toBeVisible();
  }
  await expect(
    page.locator("main").getByText("Facts-only. No investment advice."),
  ).toBeVisible();
  await expect(
    page.getByText("Sources: 5 official Groww pages. No personal data is collected."),
  ).toBeVisible();
  await page.getByRole("button", { name: EXAMPLE_ONE }).click();

  await expect(page.getByText(GOOD_ANSWER)).toBeVisible();
  const citation = page.getByRole("link", { name: `Open source: ${GROWW_TITLE}` });
  await expect(citation).toBeVisible();
  await expect(citation).toHaveAttribute("href", FLEXI_URL);
  await expect(citation).toHaveAttribute("target", "_blank");
  await expect(citation).toHaveAttribute("rel", "noopener noreferrer");
  await expect(page.getByText("Last updated from sources: 2026-11-29")).toBeVisible();
  await expect(page.getByRole("textbox", { name: "Message" })).toBeEnabled();
  await expect(
    page.locator("footer").getByText("Facts-only. No investment advice."),
  ).toBeVisible();
  await expect(
    page
      .locator("footer")
      .getByText("Demo project. Not affiliated with or endorsed by Groww or HDFC Mutual Fund."),
  ).toBeVisible();
  expect(errors).toEqual([]);
});

test("advice refusal renders a neutral facts-only card with the SEBI link", async ({
  page,
}) => {
  await openApp(page, [
    meta("advice"),
    ["token", { t: ADVICE_ANSWER }],
    ["done", { validator: "n/a" }],
  ]);

  await sendFromComposer(page, "Should I buy ELSS?");

  await expect(page.getByText(ADVICE_ANSWER)).toBeVisible();
  await expect(page.locator("main").getByText("Facts-only")).toBeVisible();
  const link = page.getByRole("link", { name: SEBI_URL });
  await expect(link).toHaveAttribute("target", "_blank");
  await expect(link).toHaveAttribute("rel", "noopener noreferrer");
});

test("PII block never echoes the submitted value", async ({ page }) => {
  const errors = watchErrors(page);
  await openApp(page, [
    meta("pii_blocked"),
    ["token", { t: PII_ANSWER }],
    ["done", { validator: "n/a" }],
  ]);

  await sendFromComposer(page, `my PAN is ${PII_VALUE}`);

  await expect(page.getByText(PII_ANSWER)).toBeVisible();
  await expect(page.locator("body")).not.toContainText(PII_VALUE);
  expect(errors).toEqual([]);
});

test("replace event swaps the body before citation and footer", async ({ page }) => {
  await openApp(page, [
    meta("fact_lookup"),
    ["token", { t: "One. Two. " }],
    ["token", { t: "Three. Four." }],
    [
      "replace",
      { answer: GOOD_ANSWER, validator: "pass", reason: "sentence_count" },
    ],
    ["citation", { title: GROWW_TITLE, url: FLEXI_URL }],
    ["footer", { last_updated: "2026-11-29" }],
    ["done", { validator: "pass" }],
  ]);

  await sendFromComposer(page, "exit load of flexi cap?");

  await expect(page.getByText(GOOD_ANSWER)).toBeVisible();
  await expect(page.locator("body")).not.toContainText("One. Two. Three. Four.");
  await expect(page.getByText("Last updated from sources: 2026-11-29")).toBeVisible();
});

test("all six message states render from mocked SSE frames", async ({ page }) => {
  const setStream = await openApp(page, happyEvents());

  const states: Array<{ expected: string; events: EventTuple[] }> = [
    { expected: GOOD_ANSWER, events: happyEvents() },
    {
      expected: ADVICE_ANSWER,
      events: [meta("advice"), ["token", { t: ADVICE_ANSWER }], ["done", {}]],
    },
    {
      expected: "Which scheme do you mean:",
      events: [
        meta("clarify"),
        [
          "token",
          {
            t: "Which scheme do you mean: Large Cap, Flexi Cap, ELSS, Mid Cap, or HDFC MF?",
          },
        ],
        ["done", {}],
      ],
    },
    {
      expected: "That detail isn't in my current sources.",
      events: [
        meta("fact_lookup"),
        [
          "token",
          {
            t: `That detail isn't in my current sources. You can check the official page: ${OFFICIAL_URL}`,
          },
        ],
        ["done", {}],
      ],
    },
    {
      expected: PII_ANSWER,
      events: [meta("pii_blocked"), ["token", { t: PII_ANSWER }], ["done", {}]],
    },
    {
      expected: "I couldn't reach the source right now.",
      events: [
        meta("fact_lookup"),
        ["error", { code: "LLM_TIMEOUT", message: "timed out", retryable: true }],
      ],
    },
  ];

  for (const [index, state] of states.entries()) {
    if (index > 0) await page.getByRole("button", { name: "New chat" }).click();
    setStream(state.events);
    await sendFromComposer(page, "exit load of flexi cap?");
    await expect(page.getByText(state.expected, { exact: false })).toBeVisible();

    if (state.expected === "Which scheme do you mean:") {
      await expect(page.getByRole("button", { name: "Flexi Cap" })).toBeVisible();
    }
    if (state.expected === "I couldn't reach the source right now.") {
      await expect(page.getByRole("button", { name: "Retry" })).toBeVisible();
    }
  }
});

test("375px viewport has no horizontal scroll", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 667 });
  await openApp(page, happyEvents());

  await sendFromComposer(page, "exit load of flexi cap?");
  await expect(page.getByText(GOOD_ANSWER)).toBeVisible();

  const widths = await page.evaluate(() => ({
    scrollWidth: document.documentElement.scrollWidth,
    innerWidth: window.innerWidth,
  }));
  expect(widths.scrollWidth).toBeLessThanOrEqual(widths.innerWidth);
  await expect(page.getByRole("button", { name: "Send message" })).toBeVisible();
});

test("keyboard-only flow completes a question and answer", async ({ page }) => {
  await openApp(page, happyEvents());

  let focused = "";
  for (let attempt = 0; attempt < 12; attempt += 1) {
    await page.keyboard.press("Tab");
    focused = await page.evaluate(() => document.activeElement?.id ?? "");
    if (focused === "message") break;
  }
  expect(focused).toBe("message");

  await page.keyboard.type("exit load of flexi cap?");
  await page.keyboard.press("Enter");

  await expect(page.getByText(GOOD_ANSWER)).toBeVisible();
});

test("SSE parser handles partial frames and an unterminated final frame", async ({
  page,
}) => {
  await openApp(page, happyEvents());

  const events = await page.evaluate(async () => {
    const module = (await import(
      /* @vite-ignore */ "/src/lib/sse.ts"
    )) as typeof import("../../src/lib/sse");
    const encoder = new TextEncoder();
    const chunks = [
      'event: meta\ndata: {"intent":"fac',
      't_lookup"}\n\nevent: token\ndata: {"t":"Hel',
      'lo"}\n\nevent: done\ndata: {"validator":"pass"}',
    ];
    const response = new Response(
      new ReadableStream<Uint8Array>({
        start(controller) {
          for (const chunk of chunks) controller.enqueue(encoder.encode(chunk));
          controller.close();
        },
      }),
      { headers: { "content-type": "text/event-stream" } },
    );

    const received: Array<{ name: string; data: Record<string, unknown> }> = [];
    for await (const event of module.frames(response)) received.push(event);
    return received;
  });

  expect(events).toEqual([
    { name: "meta", data: { intent: "fact_lookup" } },
    { name: "token", data: { t: "Hello" } },
    { name: "done", data: { validator: "pass" } },
  ]);
});
