// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: MIT-0

import React from "react";
import { render, screen, fireEvent, waitFor, act, within } from "@testing-library/react";
import { GetObjectCommand } from "@aws-sdk/client-s3";
import { InvokeModelCommand, InvokeModelWithResponseStreamCommand } from "@aws-sdk/client-bedrock-runtime";
import { VideoTable } from "./VideoTable";

jest.mock("@aws-sdk/s3-request-presigner", () => ({
  getSignedUrl: async (client, command, options) => `https://signed.example/${command.input.Key}?expires=${options.expiresIn}`,
}));

const encode = (value) => new TextEncoder().encode(JSON.stringify(value));
// Current Claude models put a thinking block before the answer.
const textReply = (text) => ({ body: encode({ content: [{ type: "thinking", thinking: "", signature: "sig" }, { type: "text", text }] }) });
async function* stream(events) {
  for (const event of events) yield event;
}
const streamReply = (...texts) => ({
  body: stream([
    { chunk: { bytes: encode({ type: "message_start" }) } },
    { metadata: "no chunk" },
    { chunk: { bytes: encode({ type: "content_block_delta", index: 0, delta: { type: "thinking_delta", thinking: "" } }) } },
    { chunk: { bytes: encode({ type: "content_block_delta", index: 0, delta: { type: "signature_delta", signature: "sig" } }) } },
    ...texts.map((text) => ({ chunk: { bytes: encode({ type: "content_block_delta", index: 1, delta: { type: "text_delta", text } }) } })),
  ]),
});
const apiResponse = (body, ok = true) => ({ ok, status: ok ? 200 : 401, json: async () => body });
const failWith = (message) => async () => {
  throw new Error(message);
};

const OBJECTS = {
  "summary/clip.mp4.txt": "A courier delivers food.",
  "entities/clip.mp4.txt": "courier|positive|Friendly\nfood|neutral|N/A",
  "video_timeline/clip.mp4.txt": "0.0:Voice:Hello",
  "captions/clip.mp4.txt": "0.0:A door",
};

function setup({ videos = ["clip.mp4", "other.mp4"], body, objects = OBJECTS, bedrock } = {}) {
  global.fetch = jest.fn(async () => apiResponse(body || { videos, pageSize: 2 }));
  const s3Client = {
    send: jest.fn(async (command) => {
      if (command.input.Key in objects) return { Body: { transformToString: async () => objects[command.input.Key] } };
      throw new Error("NoSuchKey");
    }),
  };
  const bedrockClient = { send: jest.fn(bedrock || (async () => streamReply("Hi", " there"))) };
  const ref = React.createRef();
  render(
    <VideoTable
      ref={ref}
      bucketName="video-bucket"
      s3Client={s3Client}
      bedrockClient={bedrockClient}
      fastModelId="fast-model"
      balancedModelId="balanced-model"
      rawFolder="source"
      summaryFolder="summary"
      videoScriptFolder="video_timeline"
      videoCaptionFolder="captions"
      entitySentimentFolder="entities"
      transcriptionFolder="audio_transcript/source"
      restApiUrl="https://api.example/prod"
      videosApiResource="videos"
      cognitoTs={Promise.resolve({ idToken: { toString: () => "id-token" } })}
    />
  );
  return { ref, s3Client, bedrockClient };
}

const requestBody = (command) => JSON.parse(command.input.body);
const lastFetchUrl = () => global.fetch.mock.calls.at(-1)[0];

async function openVideo(name = "clip.mp4") {
  fireEvent.click(await screen.findByRole("button", { name }));
  await screen.findByText("A courier delivers food.");
}

async function ask(ref, text, index = 0) {
  const input = document.getElementById(`video-${index}-chat-input`);
  input.value = text;
  fireEvent.keyDown(input, { keyCode: 13 });
  await waitFor(() => expect(ref.current.state.videos[index].chatWaiting).toBe(false));
}

beforeEach(() => {
  Element.prototype.scrollIntoView = jest.fn();
  jest.spyOn(console, "log").mockImplementation(() => {});
  jest.spyOn(console, "error").mockImplementation(() => {});
});
afterEach(() => jest.restoreAllMocks());

// ------------------------------------------------------------------ listing

test("lists the first page of videos with the Cognito ID token and a next-page link", async () => {
  setup({ body: { videos: ["clip.mp4", "other.mp4"], pageSize: 2, nextPage: 1 } });
  expect(await screen.findByRole("button", { name: "clip.mp4" })).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "other.mp4" })).toBeInTheDocument();
  const [url, options] = global.fetch.mock.calls[0];
  expect(url).toBe("https://api.example/prod/videos?page=0&");
  expect(options).toEqual({ method: "GET", headers: { "Content-Type": "application/json", Authorization: "id-token" } });
  expect(screen.getByText("1").closest("li")).toHaveClass("active");
  expect(screen.getByText("2").closest("li")).not.toHaveClass("active");
});

test("says so when the bucket has no videos", async () => {
  setup({ videos: [] });
  expect(await screen.findByText('Found no relevant video in S3 "source" folder')).toBeInTheDocument();
});

test.each([
  ["a non-OK response", async () => apiResponse({ message: "Unauthorized" }, false)],
  ["a network error", failWith("Failed to fetch")],
])("clears the page spinner and shows the empty state after %s", async (_, fetchImpl) => {
  const { ref } = setup();
  await screen.findByRole("button", { name: "clip.mp4" });
  global.fetch.mockImplementation(fetchImpl);
  fireEvent.click(screen.getByRole("button", { name: "Search" }));
  await waitFor(() => expect(global.fetch).toHaveBeenCalledTimes(2));
  await waitFor(() => expect(ref.current.state.pageLoading).toBe(false));
  expect(screen.queryByText("Fetching videos ...")).not.toBeInTheDocument();
  expect(console.error).toHaveBeenCalled();
  expect(screen.queryByRole("button", { name: "clip.mp4" })).not.toBeInTheDocument();
  expect(screen.getByRole("alert")).toHaveTextContent("Could not load videos. Please try again, or sign out and sign in again.");
  // The error explains the empty list, so the "no video" text would only contradict it.
  expect(screen.queryByText('Found no relevant video in S3 "source" folder')).not.toBeInTheDocument();

  global.fetch.mockImplementation(async () => apiResponse({ videos: ["clip.mp4"], pageSize: 2 }));
  fireEvent.click(screen.getByRole("button", { name: "Search" }));
  expect(await screen.findByRole("button", { name: "clip.mp4" })).toBeInTheDocument();
  expect(screen.queryByRole("alert")).not.toBeInTheDocument();
});

test.each([
  [400, { message: "That search text can't be used. Try a shorter or different one." }, "That search text can't be used. Try a shorter or different one."],
  [502, { message: "Search failed. Please try again later." }, "Search failed. Please try again later."],
  [503, { message: "Search is unavailable. Please try again in a moment." }, "Search is unavailable. Please try again in a moment."],
  [502, { message: 42 }, "Search failed. Please try again later."],
  [429, null, "Search is busy. Please try again in a moment."],
])("a search answered with %i shows the function's message", async (status, body, shown) => {
  const { ref } = setup();
  await screen.findByRole("button", { name: "clip.mp4" });
  const json = body ? async () => body : async () => { throw new SyntaxError("not JSON"); };
  global.fetch.mockImplementation(async () => ({ ok: false, status, json }));
  fireEvent.click(screen.getByRole("button", { name: "Search" }));
  await waitFor(() => expect(ref.current.state.pageLoading).toBe(false));
  expect(await screen.findByRole("alert")).toHaveTextContent(shown);
  expect(screen.queryByText('Found no relevant video in S3 "source" folder')).not.toBeInTheDocument();
});

test.each([429, 503])("a busy search (%i) asks to try again without suggesting a new sign-in", async (status) => {
  const { ref } = setup();
  await screen.findByRole("button", { name: "clip.mp4" });
  global.fetch.mockImplementation(async () => ({ ok: false, status, json: async () => ({}) }));
  fireEvent.click(screen.getByRole("button", { name: "Search" }));
  await waitFor(() => expect(ref.current.state.pageLoading).toBe(false));
  expect(await screen.findByRole("alert")).toHaveTextContent("Search is busy. Please try again in a moment.");
  expect(screen.getByRole("alert")).not.toHaveTextContent("sign out");
  expect(screen.queryByRole("button", { name: "clip.mp4" })).not.toBeInTheDocument();
});

test("search sends name, upload date range and semantic filters", async () => {
  const { ref } = setup();
  await screen.findByRole("button", { name: "clip.mp4" });
  fireEvent.change(screen.getByLabelText("SearchName"), { target: { value: "door dash" } });
  fireEvent.change(screen.getByLabelText("SearchAbout"), { target: { value: "food delivery" } });
  // The picker hands over local midnight for both days.
  const start = new Date(2024, 1, 7);
  const end = new Date(2024, 1, 15);
  await act(() => ref.current.handleSearchByDateChange([start, end]));
  fireEvent.click(screen.getByRole("button", { name: "Search" }));
  await waitFor(() => expect(global.fetch).toHaveBeenCalledTimes(2));
  // The end day counts in full, so a range ending today still finds videos uploaded today.
  const endOfEndDay = new Date(2024, 1, 15, 23, 59, 59, 999);
  expect(lastFetchUrl()).toBe(
    "https://api.example/prod/videos?page=0&videoNameContains=door%20dash&" +
      `uploadedBetween=${encodeURIComponent(start.toISOString() + "|" + endOfEndDay.toISOString())}&about=food%20delivery`
  );
  expect(ref.current.state.searchByEndDate).toEqual(end); // the picker still shows the day the user chose
});

test("search values with &, + or % are sent as one value each", async () => {
  setup();
  await screen.findByRole("button", { name: "clip.mp4" });
  fireEvent.change(screen.getByLabelText("SearchName"), { target: { value: "Q&A 100%" } });
  fireEvent.change(screen.getByLabelText("SearchAbout"), { target: { value: "a+b" } });
  fireEvent.click(screen.getByRole("button", { name: "Search" }));
  await waitFor(() => expect(global.fetch).toHaveBeenCalledTimes(2));
  const query = new URL(lastFetchUrl()).searchParams;
  // URLSearchParams decodes "+" as a space, so check the raw text too.
  expect(query.get("videoNameContains")).toBe("Q&A 100%");
  expect(lastFetchUrl()).toContain("about=a%2Bb");
});

test("a start date alone searches from that date with no upper limit", async () => {
  const { ref } = setup();
  await screen.findByRole("button", { name: "clip.mp4" });
  const start = new Date("2024-02-07T16:00:00Z");
  await act(() => ref.current.handleSearchByDateChange([start, null]));
  fireEvent.click(screen.getByRole("button", { name: "Search" }));
  await waitFor(() => expect(global.fetch).toHaveBeenCalledTimes(2));
  const [from, to] = new URL(lastFetchUrl()).searchParams.get("uploadedBetween").split("|");
  expect(from).toBe(start.toISOString());
  // Uploads after local midnight, or from another time zone, are still found.
  expect(to).toBe("9999-12-31T23:59:59.999Z");
});

test("an end date alone searches everything up to the end of that day", async () => {
  const { ref } = setup();
  await screen.findByRole("button", { name: "clip.mp4" });
  await act(() => ref.current.handleSearchByDateChange([null, new Date(2024, 1, 15)]));
  fireEvent.click(screen.getByRole("button", { name: "Search" }));
  await waitFor(() => expect(global.fetch).toHaveBeenCalledTimes(2));
  const [from, to] = new URL(lastFetchUrl()).searchParams.get("uploadedBetween").split("|");
  expect(from).toBe(new Date(0).toISOString());
  expect(to).toBe(new Date(2024, 1, 15, 23, 59, 59, 999).toISOString());
});

test("the date picker's clear button removes the date range", async () => {
  const { ref } = setup();
  await screen.findByRole("button", { name: "clip.mp4" });
  await act(() => ref.current.handleSearchByDateChange([new Date("2024-02-07T16:00:00Z"), new Date("2024-02-08T16:00:00Z")]));
  fireEvent.click(screen.getByRole("button", { name: "Close" }));
  await waitFor(() => expect(ref.current.state.searchByStartDate).toBeNull());
  expect(ref.current.state.searchByEndDate).toBeNull();
});

test("clicking a page fetches it and moves the active marker", async () => {
  setup({ body: { videos: ["clip.mp4"], pageSize: 1, nextPage: 1 } });
  await screen.findByRole("button", { name: "clip.mp4" });
  global.fetch.mockImplementation(async () => apiResponse({ videos: ["page2.mp4"], pageSize: 1 }));
  fireEvent.click(screen.getByText("2"));
  expect(await screen.findByRole("button", { name: "page2.mp4" })).toBeInTheDocument();
  expect(lastFetchUrl()).toBe("https://api.example/prod/videos?page=1&");
  expect(screen.getByText("2").closest("li")).toHaveClass("active");
  expect(screen.getByText("1").closest("li")).not.toHaveClass("active");

  global.fetch.mockImplementation(async () => apiResponse({ videos: ["clip.mp4"], pageSize: 1, nextPage: 1 }));
  fireEvent.click(screen.getByText("1"));
  expect(await screen.findByRole("button", { name: "clip.mp4" })).toBeInTheDocument();
  expect(screen.getByText("1").closest("li")).toHaveClass("active");
});

// ------------------------------------------------------------------ details

test("opening a video loads summary, entities, timeline and captions once", async () => {
  const { ref, s3Client } = setup();
  await openVideo();
  expect(screen.getByText("courier")).toBeInTheDocument();
  expect(screen.getByText("Friendly")).toBeInTheDocument();
  const keys = s3Client.send.mock.calls
    .map(([c]) => c)
    .filter((c) => c instanceof GetObjectCommand)
    .map((c) => c.input.Key);
  expect(keys).toEqual(["summary/clip.mp4.txt", "entities/clip.mp4.txt", "video_timeline/clip.mp4.txt", "captions/clip.mp4.txt"]);
  expect(ref.current.state.videos[0].videoCaption).toBe("0.0:A door");

  fireEvent.click(screen.getByRole("button", { name: "clip.mp4" }));
  await act(async () => {});
  expect(s3Client.send).toHaveBeenCalledTimes(4);
});

test("a video that is still processing shows placeholders", async () => {
  const { ref } = setup({ objects: {} });
  fireEvent.click(await screen.findByRole("button", { name: "clip.mp4" }));
  await waitFor(() => expect(ref.current.state.videos[0].loaded).toBe(true));
  expect(screen.getAllByText("Summary is not ready yet")[0]).toBeInTheDocument();
  expect(screen.getAllByText("Entity list is not ready yet")[0]).toBeInTheDocument();
});

test("Show video swaps the button for a player with a short-lived presigned URL", async () => {
  setup();
  await screen.findByRole("button", { name: "clip.mp4" });
  fireEvent.click(screen.getAllByRole("button", { name: "Show video" })[0]);
  await waitFor(() => expect(document.getElementById("video-0-canvas")).not.toBeNull());
  expect(document.querySelector("#video-0-canvas source")).toHaveAttribute("src", "https://signed.example/source/clip.mp4?expires=180");
});

// ------------------------------------------------------------------ chat

test("chat streams the answer from the fast model without prefill or sampling parameters", async () => {
  const { ref, bedrockClient } = setup();
  await openVideo();
  await ask(ref, "What happens?");

  expect(screen.getByText("What happens?")).toBeInTheDocument();
  expect(screen.getByText("Hi there")).toBeInTheDocument();
  const [command] = bedrockClient.send.mock.calls[0];
  expect(command).toBeInstanceOf(InvokeModelWithResponseStreamCommand);
  expect(command.input.modelId).toBe("fast-model");
  const body = requestBody(command);
  expect(body.messages).toHaveLength(1);
  expect(body.messages[0].role).toBe("user");
  expect(body.messages[0].content).toContain("<VideoTimeline>\n0.0:Voice:Hello</VideoTimeline>");
  expect(body.messages[0].content).toContain("\nUser: What happens?");
  // With no prefill, the prompt ends by cueing the bot's turn so the model does not continue the "You:" format.
  expect(body.messages[0].content.endsWith("\nUser: What happens?\n\nAnswer the last User message above directly, without a \"You:\" label.\n")).toBe(true);
  expect(body).not.toHaveProperty("temperature");
  expect(ref.current.state.videos[0].chatLength).toBe("What happens?".length + "Hi there".length);
});

test("the model picker switches chat to the balanced model and replays the history", async () => {
  const { ref, bedrockClient } = setup();
  await openVideo();
  await ask(ref, "First?");
  fireEvent.click(document.getElementById("video-0-chat-model-picker"));
  fireEvent.click((await screen.findAllByText("Balanced"))[0]);
  await waitFor(() => expect(ref.current.state.chatModelChoice).toBe("Balanced"));
  await ask(ref, "Second?");
  const [command] = bedrockClient.send.mock.calls.at(-1);
  expect(command.input.modelId).toBe("balanced-model");
  expect(requestBody(command).messages[0].content).toContain("\nUser: First?\nYou: Hi there\nUser: Second?");
});

test("only Enter without Shift sends a chat message", async () => {
  const { ref, bedrockClient } = setup();
  await openVideo();
  const input = document.getElementById("video-0-chat-input");
  input.value = "draft";
  fireEvent.keyDown(input, { keyCode: 65 });
  fireEvent.keyDown(input, { keyCode: 13, shiftKey: true });
  expect(ref.current.state.videos[0].chats).toEqual([]);
  expect(bedrockClient.send).not.toHaveBeenCalled();
});

test("handleChat ignores an empty chat and a chat that ends with the bot", async () => {
  const { ref, bedrockClient } = setup();
  await openVideo();
  await act(() => ref.current.handleChat(0));
  ref.current.state.videos[0].chats.push({ actor: "Bot", text: "hello" });
  await act(() => ref.current.handleChat(0));
  expect(bedrockClient.send).not.toHaveBeenCalled();
});

test("a failed chat call shows an apology and re-enables the input", async () => {
  const { ref } = setup({ bedrock: failWith("AccessDeniedException") });
  await openVideo();
  await ask(ref, "Anything?");
  expect(screen.getByText("Sorry, I could not answer that. Please try again.")).toBeInTheDocument();
  expect(document.getElementById("video-0-chat-input")).toBeEnabled();
  expect(screen.queryByText("Thinking ...")).not.toBeInTheDocument();
  // The apology is shown only: it is not counted as chat or sent back to the model later.
  const video = ref.current.state.videos[0];
  expect(video.chats.find((c) => c.text.startsWith("Sorry")).status).toBe(true);
  // The unanswered question is left out of the history too, so the next prompt has no stale question.
  expect(video.chats.find((c) => c.text === "Anything?").status).toBe(true);
  expect(video.chatLength).toBe(0);
});

test("an answer cut off mid-stream stays on screen but is not sent back to the model", async () => {
  async function* brokenStream() {
    yield { chunk: { bytes: encode({ type: "content_block_delta", index: 1, delta: { type: "text_delta", text: "Half an" } }) } };
    throw new Error("ThrottlingException");
  }
  const { ref, bedrockClient } = setup({ bedrock: async () => ({ body: brokenStream() }) });
  await openVideo();
  await ask(ref, "First?");
  const video = ref.current.state.videos[0];
  expect(screen.getByText("Half an")).toBeInTheDocument();
  expect(screen.getByText("Sorry, I could not answer that. Please try again.")).toBeInTheDocument();
  expect(video.chats.find((c) => c.text === "Half an").status).toBe(true);
  expect(video.chatLength).toBe(0);

  bedrockClient.send.mockImplementation(async () => streamReply("Fine"));
  await ask(ref, "Second?");
  const prompt = requestBody(bedrockClient.send.mock.calls[1][0]).messages[0].content;
  expect(prompt).not.toContain("Half an");
  expect(prompt).not.toContain("First?");
  expect(prompt).toContain("Second?");
});

test("a stream that fails before its first word leaves no empty bot bubble", async () => {
  async function* deadStream() {
    throw new Error("ThrottlingException");
  }
  const { ref } = setup({ bedrock: async () => ({ body: deadStream() }) });
  await openVideo();
  await ask(ref, "First?");
  const video = ref.current.state.videos[0];
  expect(screen.getByText("Sorry, I could not answer that. Please try again.")).toBeInTheDocument();
  expect(video.chats.map((c) => c.text)).toEqual(["First?", "Sorry, I could not answer that. Please try again."]);
  expect(video.chatLength).toBe(0);
});

test("long chats are summarised with the fast model and the summary replaces the history", async () => {
  let calls = 0;
  const { ref, bedrockClient } = setup({
    bedrock: async (command) => {
      calls += 1;
      return command instanceof InvokeModelCommand ? textReply(`summary #${calls}`) : streamReply("Answer");
    },
  });
  await openVideo();
  ref.current.maxCharactersForChat = 10;

  await ask(ref, "Tell me everything");
  await waitFor(() => expect(ref.current.state.videos[0].chatSummary).toBe("summary #2"));
  const [firstSummary] = bedrockClient.send.mock.calls[1];
  expect(firstSummary.input.modelId).toBe("fast-model");
  expect(requestBody(firstSummary).messages[0].content).toContain("<Chat>\n\nUser: Tell me everything\nYou: Answer\n</Chat>");
  expect(requestBody(firstSummary).stop_sequences).toEqual(["\nUser:", "\nYou:"]);

  await ask(ref, "And then?");
  const [question] = bedrockClient.send.mock.calls[2];
  const prompt = requestBody(question).messages[0].content;
  expect(prompt).toContain("<ChatSummary>\nsummary #2\n</ChatSummary>");
  expect(prompt).toContain("<Question>\nAnd then?\n</Question>");
  await waitFor(() => expect(ref.current.state.videos[0].chatSummary).toBe("summary #4"));
  expect(requestBody(bedrockClient.send.mock.calls[3][0]).messages[0].content).toContain("<ChatSummary>\nsummary #2\n</ChatSummary>");
});

test("a failed chat summary is logged and does not break the chat", async () => {
  const { ref } = setup({
    bedrock: async (command) => {
      if (command instanceof InvokeModelCommand) throw new Error("ThrottlingException");
      return streamReply("Answer");
    },
  });
  await openVideo();
  ref.current.maxCharactersForChat = 1;
  await ask(ref, "Q");
  await waitFor(() => expect(console.error).toHaveBeenCalledWith(expect.objectContaining({ message: "ThrottlingException" })));
  expect(screen.getByText("Answer")).toBeInTheDocument();
});

test("long videos are answered part by part and the last part asks for the final answer", async () => {
  let calls = 0;
  const { ref, bedrockClient } = setup({
    bedrock: async () => {
      calls += 1;
      return textReply(`partial ${calls}`);
    },
  });
  await openVideo();
  ref.current.maxCharactersForSingleLLMCall = 10;
  ref.current.maxCharactersForVideoScript = 6;
  ref.current.state.videos[0].videoScript = "AAAAAABBBBBBCC"; // 3 parts
  ref.current.state.videos[0].chats.push({ actor: "You", text: "Hi" }, { actor: "Bot", text: "Hello" });

  await ask(ref, "Is there a dog?");

  const prompts = bedrockClient.send.mock.calls.map(([c]) => requestBody(c).messages[0].content);
  expect(prompts).toHaveLength(3);
  expect(prompts[0]).toContain("Below is the first part of the video timeline.\n<VideoTimeline>\nAAAAAA\n");
  expect(prompts[1]).toContain("Below is the part 2 out of 3 of the video timeline.\n<VideoTimeline>\nBBBBBB\n");
  expect(prompts[1]).toContain("<PreviousPartialAnswer>\npartial 1\n</PreviousPartialAnswer>");
  expect(prompts[2]).toContain("Below is the last part of the video timeline.\n<VideoTimeline>\nCC\n");
  expect(prompts[0]).toContain("WRITE |BREAK|");
  expect(prompts[2]).toContain("provide your final answer directly");
  expect(prompts[2]).not.toContain("WRITE |BREAK|");
  expect(prompts[0]).toContain("<ChatSummary>\n\nUser: Hi\nYou: Hello\nUser: Is there a dog?\n</ChatSummary>");
  expect(prompts[0]).not.toContain("Long video is detected");
  const texts = ref.current.state.videos[0].chats.map((c) => c.text);
  expect(texts).toEqual(["Hi", "Hello", "Is there a dog?", expect.stringContaining("Estimated answer time is 1.3 minutes"), "partial 3"]);
  expect(ref.current.state.videos[0].chats[3].status).toBe(true);
  expect(ref.current.state.videos[0].chatLength).toBe("Is there a dog?".length + "partial 3".length);
});

test("a long video whose timeline fills its parts exactly makes no extra empty call", async () => {
  const { ref, bedrockClient } = setup({ bedrock: async () => textReply("partial") });
  await openVideo();
  ref.current.maxCharactersForSingleLLMCall = 10;
  ref.current.maxCharactersForVideoScript = 6;
  ref.current.state.videos[0].videoScript = "AAAAAABBBBBB"; // exactly 2 parts
  await ask(ref, "Is there a dog?");
  const prompts = bedrockClient.send.mock.calls.map(([c]) => requestBody(c).messages[0].content);
  expect(prompts).toHaveLength(2);
  expect(prompts[1]).toContain("Below is the last part of the video timeline.\n<VideoTimeline>\nBBBBBB\n");
});

test("long-video status messages stay out of the chat history, the next prompt and the chat summary", async () => {
  const { ref, bedrockClient } = setup({
    bedrock: async (command) => (command instanceof InvokeModelCommand ? textReply("short summary") : streamReply("Answer")),
  });
  await openVideo();
  const video = ref.current.state.videos[0];
  const status = { actor: "Bot", text: "Long video is detected. Estimated answer time is 2 minutes or sooner.", status: true };
  video.chats.push({ actor: "You", text: "Hi" }, status, { actor: "Bot", text: "Hello" });
  ref.current.maxCharactersForChat = 1;

  await ask(ref, "Is there a dog?");

  await waitFor(() => expect(video.chatSummary).toBe("short summary"));
  const prompts = bedrockClient.send.mock.calls.map(([c]) => requestBody(c).messages[0].content);
  expect(prompts[0]).toContain("User: Hi\nYou: Hello\nUser: Is there a dog?");
  expect(prompts[1]).toContain("<Chat>\n\nUser: Hi\nYou: Hello\nUser: Is there a dog?\nYou: Answer\n</Chat>");
  prompts.forEach((prompt) => expect(prompt).not.toContain("Long video is detected"));
});

test("a long-video answer skips earlier status messages in the history", async () => {
  const { ref, bedrockClient } = setup({ bedrock: async () => textReply("Yes.|BREAK|") });
  await openVideo();
  ref.current.maxCharactersForSingleLLMCall = 10;
  ref.current.maxCharactersForVideoScript = 6;
  const video = ref.current.state.videos[0];
  video.videoScript = "AAAAAABBBBBBCC";
  video.chats.push({ actor: "You", text: "Hi" }, { actor: "Bot", text: "Long video is detected. Old status.", status: true }, { actor: "Bot", text: "Hello" });

  await ask(ref, "Is there a dog?");

  const prompt = requestBody(bedrockClient.send.mock.calls[0][0]).messages[0].content;
  expect(prompt).toContain("<ChatSummary>\n\nUser: Hi\nYou: Hello\nUser: Is there a dog?\n</ChatSummary>");
  expect(prompt).not.toContain("Old status");
});

test("long videos stop early when the model marks a final answer, and use the chat summary when long", async () => {
  const { ref, bedrockClient } = setup({ bedrock: async () => textReply("Yes, at 3s.|BREAK|") });
  await openVideo();
  ref.current.maxCharactersForSingleLLMCall = 10;
  ref.current.maxCharactersForVideoScript = 6;
  ref.current.maxCharactersForChat = 1;
  const video = ref.current.state.videos[0];
  video.videoScript = "AAAAAABBBBBBCC";
  video.chatSummary = "earlier talk";
  video.chats.push({ actor: "You", text: "old" }, { actor: "Bot", text: "old answer" });
  video.chatLength = 100;
  await act(() => ref.current.handleChatModelPicker("Balanced"));

  await ask(ref, "Is there a dog?");

  const longCalls = bedrockClient.send.mock.calls.filter(([c]) => requestBody(c).messages[0].content.includes("<VideoTimeline>"));
  expect(longCalls).toHaveLength(1);
  expect(longCalls[0][0].input.modelId).toBe("balanced-model");
  const prompt = requestBody(longCalls[0][0]).messages[0].content;
  expect(prompt).toContain("<ChatSummary>\nearlier talk</ChatSummary>");
  expect(prompt).toContain("<Question>\nIs there a dog?\n</Question>");
  expect(prompt).not.toContain("Long video is detected");
  expect(video.chats.map((c) => c.text)).toContain("Yes, at 3s.");
});

// ------------------------------------------------------------------ find part

// The find-part flow waits 5 s for a new player and 3 s before scrolling; shorten every timer to 0 ms.
function fastTimers() {
  const realSetTimeout = window.setTimeout;
  return jest.spyOn(window, "setTimeout").mockImplementation((fn, delay, ...args) => realSetTimeout(fn, 0, ...args));
}

async function findPart(ref, text) {
  const input = document.getElementById("video-0-find-part-input");
  input.value = text;
  const event = { keyCode: 13, shiftKey: false, target: input };
  await act(() => ref.current.handleFindPartInputChange(ref.current.state.videos[0], event));
  return input;
}

test("find part asks the balanced model for JSON, shows the range and seeks the player", async () => {
  const { ref, bedrockClient } = setup({ bedrock: async () => textReply('Sure: {"start": 2.5, "stop": 9}') });
  await openVideo();
  // React applies the "show player" update only when act() finishes, so hand the handler a stand-in player.
  const player = { currentTime: 0, scrollIntoView: jest.fn() };
  const realGetElementById = document.getElementById.bind(document);
  jest.spyOn(document, "getElementById").mockImplementation((id) => (id === "video-0-canvas" ? player : realGetElementById(id)));
  const timers = fastTimers();
  const input = await findPart(ref, "the courier rings the bell");
  const delays = timers.mock.calls.map(([, delay]) => delay);
  timers.mockRestore();
  document.getElementById.mockRestore();

  expect(screen.getByText("Start at second 2.5 and stop at second 9")).toBeInTheDocument();
  expect(delays).toEqual(expect.arrayContaining([5000, 3000])); // waits for the new player, then scrolls
  expect(player.currentTime).toBe(2);
  expect(player.scrollIntoView).toHaveBeenCalled();
  expect(ref.current.state.videos[0].videoShown).toBe(true);
  expect(ref.current.state.videos[0].url).toBe("https://signed.example/source/clip.mp4?expires=180");
  expect(input.value).toBe("");
  const [command] = bedrockClient.send.mock.calls[0];
  expect(command).toBeInstanceOf(InvokeModelCommand);
  expect(command.input.modelId).toBe("balanced-model");
  const body = requestBody(command);
  expect(body.messages).toEqual([{ role: "user", content: expect.stringContaining("<question>the courier rings the bell</question>") }]);
  expect(body).not.toHaveProperty("temperature");
  expect(body.max_tokens).toBeGreaterThanOrEqual(500); // room for the explanation current models write first
  expect(ref.current.state.videos[0].findPartWaiting).toBe(false);
});

test("find part uses the last JSON object when the model explains first", async () => {
  const reply = 'The dragon is described at {26-27 s}, e.g. {"start":0,"stop":1} is wrong.\n\n{"start":24.0,"stop":36.0}';
  const { ref } = setup({ bedrock: async () => textReply(reply) });
  await openVideo();
  const player = { currentTime: 0, scrollIntoView: jest.fn() };
  const realGetElementById = document.getElementById.bind(document);
  jest.spyOn(document, "getElementById").mockImplementation((id) => (id === "video-0-canvas" ? player : realGetElementById(id)));
  const timers = fastTimers();
  await findPart(ref, "a dragon appears");
  timers.mockRestore();
  document.getElementById.mockRestore();
  expect(screen.getByText("Start at second 24 and stop at second 36")).toBeInTheDocument();
  expect(player.currentTime).toBe(24);
});

test("find part reuses an open player", async () => {
  const { ref } = setup({ bedrock: async () => textReply('{"start":1,"stop":2}') });
  await openVideo();
  fireEvent.click(screen.getAllByRole("button", { name: "Show video" })[0]);
  await waitFor(() => expect(document.getElementById("video-0-canvas")).not.toBeNull());
  const timers = fastTimers();
  await findPart(ref, "anything");
  const delays = timers.mock.calls.map(([, delay]) => delay);
  timers.mockRestore();
  expect(delays).toContain(3000);
  expect(delays).not.toContain(5000); // no wait for a player to load
});

test.each([
  ["no JSON in the reply", async () => textReply("I could not find it.")],
  ["the model says 404", async () => textReply('{"error":404}')],
  ["the last object has no start and stop", async () => textReply('{"start": 1, "stop": 2} is wrong. {"note": "not in the video"}')],
  ["start is not a number", async () => textReply('{"start": "soon", "stop": 4}')],
  ["the JSON is malformed", async () => textReply("{start: 1, stop: 2}")],
  ["the call fails", failWith("ValidationException")],
])("find part shows 'Part not found' when %s", async (_, bedrock) => {
  const { ref } = setup({ bedrock });
  await openVideo();
  await findPart(ref, "a unicorn");
  expect(screen.getByText("Part not found")).toBeInTheDocument();
  expect(ref.current.state.videos[0].findPartWaiting).toBe(false);
  expect(document.getElementById("video-0-find-part-input")).toBeEnabled();
});

test("find part ignores keys other than Enter", async () => {
  const { ref, bedrockClient } = setup();
  await openVideo();
  const input = document.getElementById("video-0-find-part-input");
  await act(() => ref.current.handleFindPartInputChange(ref.current.state.videos[0], { keyCode: 13, shiftKey: true, target: input }));
  fireEvent.keyDown(input, { keyCode: 40 });
  expect(bedrockClient.send).not.toHaveBeenCalled();
});

test("the chat and find-part inputs are disabled with a spinner while waiting", async () => {
  const { ref } = setup();
  await openVideo();
  await act(() => ref.current.addChatWaitingSpinner(ref.current.state.videos[0]));
  expect(document.getElementById("video-0-chat-input")).toBeDisabled();
  ref.current.state.videos[0].findPartWaiting = true;
  await act(() => ref.current.removeChatWaitingSpinner(ref.current.state.videos[0]));
  expect(document.getElementById("video-0-chat-input")).toBeEnabled();
  expect(document.getElementById("video-0-find-part-input")).toBeDisabled();
  expect(within(document.body).getAllByText("Thinking ...")).toHaveLength(1);
});
