import test from "node:test";
import assert from "node:assert/strict";

function apiBase(env = process.env) {
  return (env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/$/, "");
}

test("apiBase defaults to localhost:8000", () => {
  assert.equal(apiBase({}), "http://localhost:8000");
});

test("apiBase strips trailing slash", () => {
  assert.equal(apiBase({ NEXT_PUBLIC_API_URL: "http://api:8000/" }), "http://api:8000");
});
