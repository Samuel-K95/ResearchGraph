import test from "node:test";
import assert from "node:assert/strict";

// Mirror key helpers without TS compile step
function statusPlain(status) {
  if (status === "partial") {
    return { label: "Partial — open issues remain", tone: "warn" };
  }
  if (status === "complete") {
    return { label: "Complete", tone: "ok" };
  }
  return { label: status || "Unknown", tone: "muted" };
}

test("partial status is explained as open issues, not failure", () => {
  const s = statusPlain("partial");
  assert.equal(s.tone, "warn");
  assert.match(s.label, /Partial/);
});

test("complete status is ok", () => {
  assert.equal(statusPlain("complete").tone, "ok");
});
