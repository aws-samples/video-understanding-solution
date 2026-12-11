// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: MIT-0

import { render, screen, fireEvent, waitFor, act } from "@testing-library/react";
import {
  CreateMultipartUploadCommand,
  UploadPartCommand,
  CompleteMultipartUploadCommand,
  AbortMultipartUploadCommand,
  PutObjectCommand,
} from "@aws-sdk/client-s3";
import { VideoUpload } from "./VideoUpload";

const bytesOf = (text) => new TextEncoder().encode(text);
const textOf = (body) => (body instanceof Uint8Array ? new TextDecoder().decode(body) : `not bytes: ${typeof body}`);
const blobOf = (text) => ({ arrayBuffer: async () => bytesOf(text).buffer });

// A File-like object: real browser Files are Blobs, read with arrayBuffer().
function fakeFile(name, size) {
  return { name, size, arrayBuffer: blobOf(`content of ${name}`).arrayBuffer, slice: jest.fn((start, end) => blobOf(`bytes ${start}-${end}`)) };
}

function setup(send) {
  const s3Client = { send: jest.fn(send) };
  const view = render(<VideoUpload s3Client={s3Client} bucketName="video-bucket" rawFolder="source" />);
  const input = view.container.querySelector('input[type="file"]');
  return { s3Client, input, button: screen.getByRole("button", { name: "Upload" }) };
}

function sent(s3Client, type) {
  return s3Client.send.mock.calls.map(([command]) => command).filter((command) => command instanceof type);
}

test("shows the bucket and folder and only enables Upload after a file is picked", () => {
  const { input, button } = setup(async () => ({}));
  expect(screen.getByText(/upload to Amazon S3 bucket/)).toHaveTextContent('"video-bucket" inside folder "source"');
  expect(button).toBeDisabled();
  expect(input).toHaveAttribute("accept", expect.stringContaining("video/quicktime"));
  fireEvent.change(input, { target: { files: [fakeFile("a.mp4", 10)] } });
  expect(button).toBeEnabled();
});

test("uploads small files with PutObject and cleans unsafe characters from the key", async () => {
  let release;
  const gate = new Promise((resolve) => (release = resolve));
  const { s3Client, input, button } = setup(async (command) => {
    if (command instanceof PutObjectCommand && command.input.Key.endsWith("first.mov")) await gate;
    return {};
  });
  const files = [fakeFile("my clip (1).mp4", 2000), fakeFile("first.mov", 2000)];
  fireEvent.change(input, { target: { files } });
  fireEvent.click(button);

  await screen.findByRole("button", { name: "Uploading . . ." });
  await waitFor(() => expect(screen.getByRole("progressbar")).toHaveAttribute("aria-valuenow", "50"));
  expect(screen.getByRole("button", { name: "Uploading . . ." })).toBeDisabled();
  await act(async () => release());

  await screen.findByRole("button", { name: "Upload" });
  const puts = sent(s3Client, PutObjectCommand);
  expect(puts.map((c) => c.input.Key)).toEqual(["source/my_clip__1_.mp4", "source/first.mov"]);
  // The body is the file's bytes, not the File itself: the SDK's default checksum cannot read a browser Blob.
  expect(puts[0].input).toMatchObject({ Bucket: "video-bucket" });
  expect(textOf(puts[0].input.Body)).toBe("content of my clip (1).mp4");
  expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Upload" })).toBeDisabled();
});

test("shows the reload hint once more than half is uploaded", async () => {
  let release;
  const gate = new Promise((resolve) => (release = resolve));
  const { input, button } = setup(async (command) => {
    if (command.input.Key.endsWith("b.mp4")) await gate;
    return {};
  });
  fireEvent.change(input, { target: { files: [fakeFile("a.mp4", 3000), fakeFile("b.mp4", 1000)] } });
  fireEvent.click(button);
  expect(await screen.findByText(/When upload finishes/)).toBeInTheDocument();
  await act(async () => release());
  await screen.findByRole("button", { name: "Upload" });
});

test("a failed small upload is logged and the next file still uploads", async () => {
  const log = jest.spyOn(console, "log").mockImplementation(() => {});
  const { s3Client, input, button } = setup(async (command) => {
    if (command.input.Key.endsWith("bad.mp4")) throw new Error("AccessDenied");
    return {};
  });
  fireEvent.change(input, { target: { files: [fakeFile("bad.mp4", 5), fakeFile("good.mp4", 5)] } });
  fireEvent.click(button);
  await screen.findByRole("button", { name: "Upload" });
  await waitFor(() => expect(sent(s3Client, PutObjectCommand)).toHaveLength(2));
  expect(log).toHaveBeenCalledWith(expect.objectContaining({ message: "AccessDenied" }));
  expect(screen.getByRole("alert")).toHaveTextContent("Upload failed for bad.mp4. Please try again.");
  log.mockRestore();
});

test("uploads large files in 10 MB parts and completes the multipart upload in part order", async () => {
  const size = 35e6; // 3 parts: 10 MB, 10 MB, 15 MB
  const { s3Client, input, button } = setup(async (command) => {
    if (command instanceof CreateMultipartUploadCommand) return { UploadId: "up-1" };
    if (command instanceof UploadPartCommand) return { ETag: `etag-${command.input.PartNumber}` };
    return {};
  });
  const file = fakeFile("big.mp4", size);
  fireEvent.change(input, { target: { files: [file] } });
  fireEvent.click(button);
  await screen.findByRole("button", { name: "Upload" });

  const parts = sent(s3Client, UploadPartCommand);
  expect(parts.map((c) => c.input.PartNumber)).toEqual([1, 2, 3]);
  expect(file.slice.mock.calls).toEqual([[0, 10e6], [10e6, 20e6], [20e6, 35e6]]);
  expect(parts.map((c) => textOf(c.input.Body))).toEqual(["bytes 0-10000000", "bytes 10000000-20000000", "bytes 20000000-35000000"]);
  const [complete] = sent(s3Client, CompleteMultipartUploadCommand);
  expect(complete.input).toMatchObject({ Bucket: "video-bucket", Key: "source/big.mp4", UploadId: "up-1" });
  expect(complete.input.MultipartUpload.Parts).toEqual([
    { ETag: "etag-1", PartNumber: 1 },
    { ETag: "etag-2", PartNumber: 2 },
    { ETag: "etag-3", PartNumber: 3 },
  ]);
  expect(sent(s3Client, AbortMultipartUploadCommand)).toHaveLength(0);
});

test("a large file is uploaded a few parts at a time, never read into memory all at once", async () => {
  let inFlight = 0;
  let maxInFlight = 0;
  const { s3Client, input, button } = setup(async (command) => {
    if (command instanceof CreateMultipartUploadCommand) return { UploadId: "up-1" };
    if (command instanceof UploadPartCommand) {
      inFlight += 1;
      maxInFlight = Math.max(maxInFlight, inFlight);
      await new Promise((r) => setTimeout(r, 1));
      inFlight -= 1;
      return { ETag: `etag-${command.input.PartNumber}` };
    }
    return {};
  });
  const file = fakeFile("huge.mp4", 100e6); // 10 parts
  fireEvent.change(input, { target: { files: [file] } });
  fireEvent.click(button);
  await screen.findByRole("button", { name: "Upload" }, { timeout: 3000 });

  expect(maxInFlight).toBe(4);
  expect(file.slice).toHaveBeenCalledTimes(10);
  const [complete] = sent(s3Client, CompleteMultipartUploadCommand);
  expect(complete.input.MultipartUpload.Parts.map((p) => p.PartNumber)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
  expect(complete.input.MultipartUpload.Parts[9].ETag).toBe("etag-10");
});

test("aborts a multipart upload when a part fails", async () => {
  const error = jest.spyOn(console, "error").mockImplementation(() => {});
  const { s3Client, input, button } = setup(async (command) => {
    if (command instanceof CreateMultipartUploadCommand) return { UploadId: "up-2" };
    if (command instanceof UploadPartCommand) throw new Error("network");
    return {};
  });
  fireEvent.change(input, { target: { files: [fakeFile("big.mov", 30e6)] } });
  fireEvent.click(button);
  await screen.findByRole("button", { name: "Upload" });
  const [abort] = sent(s3Client, AbortMultipartUploadCommand);
  expect(abort.input).toEqual({ Bucket: "video-bucket", Key: "source/big.mov", UploadId: "up-2" });
  expect(sent(s3Client, CompleteMultipartUploadCommand)).toHaveLength(0);
  expect(screen.getByRole("alert")).toHaveTextContent("Upload failed for big.mov. Please try again.");
  error.mockRestore();
});

test("after a part fails, no more parts are sent and the abort waits for the parts in flight", async () => {
  const error = jest.spyOn(console, "error").mockImplementation(() => {});
  const order = [];
  let inFlight = 0;
  const { s3Client, input, button } = setup(async (command) => {
    if (command instanceof CreateMultipartUploadCommand) return { UploadId: "up-3" };
    if (command instanceof UploadPartCommand) {
      order.push(`part ${command.input.PartNumber}`);
      inFlight += 1;
      await new Promise((r) => setTimeout(r, command.input.PartNumber === 3 ? 1 : 5));
      inFlight -= 1;
      if (command.input.PartNumber === 3) throw new Error("network");
      return { ETag: `etag-${command.input.PartNumber}` };
    }
    if (command instanceof AbortMultipartUploadCommand) order.push(`abort with ${inFlight} in flight`);
    return {};
  });
  fireEvent.change(input, { target: { files: [fakeFile("big.mp4", 200e6)] } }); // 20 parts
  fireEvent.click(button);
  await screen.findByRole("button", { name: "Upload" }, { timeout: 3000 });

  // Parts 1 to 4 start together and part 3 fails first. The other workers finish their part and
  // take no new one, and the abort comes last, with nothing in flight.
  expect(order[order.length - 1]).toBe("abort with 0 in flight");
  const parts = order.filter((o) => o.startsWith("part"));
  expect(parts.slice(0, 4)).toEqual(["part 1", "part 2", "part 3", "part 4"]);
  expect(parts.length).toBe(4);
  expect(sent(s3Client, AbortMultipartUploadCommand)).toHaveLength(1);
  expect(sent(s3Client, CompleteMultipartUploadCommand)).toHaveLength(0);
  expect(screen.getByRole("alert")).toHaveTextContent("Upload failed for big.mp4. Please try again.");
  error.mockRestore();
});

test("a failed abort still shows the error and the next file still uploads", async () => {
  const error = jest.spyOn(console, "error").mockImplementation(() => {});
  const { s3Client, input, button } = setup(async (command) => {
    if (command instanceof CreateMultipartUploadCommand) return { UploadId: "up-4" };
    if (command instanceof UploadPartCommand) throw new Error("network");
    if (command instanceof AbortMultipartUploadCommand) throw new Error("network again");
    return {};
  });
  fireEvent.change(input, { target: { files: [fakeFile("big.mp4", 30e6), fakeFile("small.mp4", 5)] } });
  fireEvent.click(button);
  await screen.findByRole("button", { name: "Upload" });
  expect(sent(s3Client, AbortMultipartUploadCommand)).toHaveLength(1);
  expect(sent(s3Client, PutObjectCommand).map((c) => c.input.Key)).toEqual(["source/small.mp4"]);
  expect(screen.getByRole("alert")).toHaveTextContent("Upload failed for big.mp4. Please try again.");
  expect(error).toHaveBeenCalledWith(expect.objectContaining({ message: "network again" }));
  error.mockRestore();
});

test("does not abort when the multipart upload could not even be created", async () => {
  const error = jest.spyOn(console, "error").mockImplementation(() => {});
  const { s3Client, input, button } = setup(async () => {
    throw new Error("NoSuchBucket");
  });
  fireEvent.change(input, { target: { files: [fakeFile("big.mp4", 26e6)] } });
  fireEvent.click(button);
  await screen.findByRole("button", { name: "Upload" });
  expect(sent(s3Client, AbortMultipartUploadCommand)).toHaveLength(0);
  error.mockRestore();
});
