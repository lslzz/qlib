export default function ConstraintBanner({
  text,
  level = "warn",
}: {
  text: string | null | undefined;
  level?: "warn" | "block" | "info";
}) {
  if (!text) return null;
  const tone =
    level === "block"
      ? "border-loss/50 bg-loss/10 text-loss"
      : level === "info"
        ? "border-primary/40 bg-primary/10 text-on-surface"
        : "border-tertiary/50 bg-tertiary/10 text-tertiary";
  return (
    <div className={`rounded border px-3 py-2 text-sm leading-relaxed ${tone}`}>
      <span className="font-medium mr-1">约束</span>
      {text}
    </div>
  );
}
