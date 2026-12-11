// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: MIT-0

// jest-dom adds custom jest matchers for asserting on DOM nodes, e.g. expect(element).toHaveTextContent(/react/i)
import '@testing-library/jest-dom';
import { TextEncoder, TextDecoder } from 'util';

// jsdom has no TextEncoder/TextDecoder; the AWS SDK and the chat streaming code need them.
if (typeof global.TextEncoder === 'undefined') global.TextEncoder = TextEncoder;
if (typeof global.TextDecoder === 'undefined') global.TextDecoder = TextDecoder;

// The Bedrock runtime client also expects the WHATWG stream classes that browsers provide.
const webStreams = require('stream/web');
for (const name of ['ReadableStream', 'WritableStream', 'TransformStream']) {
  if (typeof global[name] === 'undefined') global[name] = webStreams[name];
}
