// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: MIT-0

const mockCalls = { createRoot: [], render: [], reportWebVitals: 0 };

jest.mock("react-dom/client", () => ({
  createRoot: (element) => {
    mockCalls.createRoot.push(element);
    return { render: (tree) => mockCalls.render.push(tree) };
  },
}));
jest.mock("./App", () => () => <div>app</div>);
jest.mock("./reportWebVitals", () => () => { mockCalls.reportWebVitals += 1; });

test("mounts the app in #root in strict mode and starts web vitals reporting", () => {
  document.body.innerHTML = '<div id="root"></div>';
  require("./index");
  expect(mockCalls.createRoot).toEqual([document.getElementById("root")]);
  expect(mockCalls.render[0].type.toString()).toContain("Symbol(react.strict_mode)");
  expect(mockCalls.reportWebVitals).toBe(1);
});
