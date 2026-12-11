// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: MIT-0

import reportWebVitals from "./reportWebVitals";

jest.mock("web-vitals", () => {
  const calls = [];
  const fake = (name) => (callback) => calls.push([name, callback]);
  return { calls, onCLS: fake("CLS"), onINP: fake("INP"), onFCP: fake("FCP"), onLCP: fake("LCP"), onTTFB: fake("TTFB") };
});

test("reports every web vital to the callback", async () => {
  const callback = () => {};
  await reportWebVitals(callback);
  const { calls } = require("web-vitals");
  expect(calls).toEqual(["CLS", "INP", "FCP", "LCP", "TTFB"].map((name) => [name, callback]));
});

test("does nothing without a callback function", () => {
  expect(reportWebVitals()).toBeUndefined();
  expect(reportWebVitals("not a function")).toBeUndefined();
});
