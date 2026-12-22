export function DisclaimerBar() {
  return (
    <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs leading-5 text-muted">
      <span className="rounded-full bg-groww-soft px-2.5 py-0.5 font-medium text-groww-dark">
        Facts-only. No investment advice.
      </span>
      <span>Answers cite one official Groww page. No personal data is collected.</span>
      <span className="w-full sm:w-auto">
        Demo project. Not affiliated with or endorsed by Groww or HDFC Mutual Fund.
      </span>
    </div>
  );
}
